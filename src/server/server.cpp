#include "server/server.h"

#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <thread>
#include <utility>

#include "server/chat.h"
#include "server/one_thread.h"

namespace llm {
namespace {

using nlohmann::json;

const char* const kJson = "application/json";
// Several times as much as a text that fills the model's whole context.
constexpr std::size_t kLargestBody = 1024 * 1024;
// Used if the client sets no limit. Memory for the whole answer is set aside before it starts.
constexpr std::size_t kDefaultAnswer = 1024;

void Send(httplib::Response& response, const json& body) { response.set_content(body.dump(), kJson); }

json Problem(const std::string& message, bool clients_fault) {
  return {{"error", {{"message", message}, {"type", clients_fault ? "invalid_request_error" : "server_error"}}}};
}

std::int64_t Now() {
  return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

}  // namespace

class Server::Implementation {
 public:
  Implementation(std::string name, const Model& model, const Tokenizer& tokenizer, const Compute& compute)
      : name_(std::move(name)), model_(model), tokenizer_(tokenizer), compute_(compute), format_(tokenizer) {
    if (tokenizer.size() > model.config().vocab_size) {
      throw std::runtime_error("the tokenizer has more tokens than the model");
    }
    http_.set_payload_max_length(kLargestBody);
    http_.set_tcp_nodelay(true);  // Otherwise the system holds back small pieces of text.
    // By default, two servers could share one port, and each would get some of the requests.
    http_.set_socket_options([](socket_t socket) { httplib::set_socket_opt(socket, SOL_SOCKET, SO_REUSEADDR, 1); });
    http_.Post("/v1/chat/completions", Explaining([this](const auto& in, auto& out) { Chat(in, out); }));
    http_.Post("/tokenize", Explaining([this](const auto& in, auto& out) { Tokenize(in, out); }));
    http_.Get("/v1/models", [this](const auto&, auto& out) {
      Send(out, {{"object", "list"}, {"data", {{{"id", name_}, {"object", "model"}, {"owned_by", "llm-server"}}}}});
    });
    http_.Get("/health", [](const auto&, auto& out) { Send(out, {{"status", "ok"}}); });
    // For errors that the HTTP library finds, such as an unknown address.
    http_.set_error_handler([](const auto&, auto& out) {
      if (out.body.empty()) Send(out, Problem(httplib::status_message(out.status), out.status < 500));
    });
  }

  ~Implementation() { Stop(); }

  int Start(const std::string& host, int port) {
    const int bound = port == 0 ? http_.bind_to_any_port(host) : (http_.bind_to_port(host, port) ? port : -1);
    if (bound < 0) throw std::runtime_error("cannot listen on " + host + ":" + std::to_string(port));
    listener_ = std::jthread([this] { http_.listen_after_bind(); });
    http_.wait_until_ready();
    return bound;
  }

  void Stop() {
    stopping_ = true;
    http_.stop();
    if (listener_.joinable()) listener_.join();
  }

 private:
  struct Usage {
    std::size_t prompt, answer;
    json ToJson() const {
      return {{"prompt_tokens", prompt}, {"completion_tokens", answer}, {"total_tokens", prompt + answer}};
    }
  };
  struct Outcome {
    bool complete = false;  // Whether nobody broke it off.
    const char* finish_reason = "length";
    std::size_t tokens = 0;
  };

  // Turns errors in a request into an answer that says what's wrong.
  static httplib::Server::Handler Explaining(httplib::Server::Handler handler) {
    return [handler = std::move(handler)](const httplib::Request& request, httplib::Response& response) {
      try {
        handler(request, response);
      } catch (const std::invalid_argument& problem) {
        response.status = httplib::StatusCode::BadRequest_400;
        Send(response, Problem(problem.what(), true));
      } catch (const std::exception& problem) {
        response.status = httplib::StatusCode::InternalServerError_500;
        Send(response, Problem(problem.what(), false));
      }
    };
  }

  // Generates one answer, once it's this request's turn, and passes on its text piece by piece. Breaks
  // off if the client leaves, the server stops, or `send` returns false.
  Outcome Answer(const httplib::Request& request, std::span<const int> prompt, std::size_t count,
                 const std::function<bool(const std::string&)>& send) {
    const std::lock_guard turn(turn_);
    Outcome outcome;
    TextStream stream(tokenizer_);
    const auto pass_on = [&](const std::string& text) { return text.empty() || send(text); };
    bool wanted = true;
    Generate(model_, prompt, count, compute_, [&](int token, std::span<const float>) {
      ++outcome.tokens;
      if (format_.EndsAnswer(token)) {
        outcome.finish_reason = "stop";
        return false;
      }
      wanted = !stopping_ && !request.is_connection_closed() && pass_on(stream.Add(token));
      return wanted;
    });
    outcome.complete = wanted && pass_on(stream.Finish());
    return outcome;
  }

  void Chat(const httplib::Request& request, httplib::Response& response) {
    const ChatRequest chat = ParseChatRequest(request.body);
    std::vector<int> prompt = encoder_.Run([&] { return format_.Prompt(chat.messages); });
    const std::size_t limit = model_.config().max_tokens, room = limit - std::min(limit, prompt.size());
    const std::size_t count = chat.max_tokens.value_or(std::min(kDefaultAnswer, room));
    if (room == 0 || count > room) {
      throw std::invalid_argument("the model can handle " + std::to_string(limit) + " tokens, but the messages have " +
                                  std::to_string(prompt.size()) + " and max_tokens is " + std::to_string(count));
    }
    const std::string id = "chatcmpl-" + std::to_string(Now()) + "-" + std::to_string(++answers_);
    json base = {{"id", id}, {"created", Now()}, {"model", name_}};

    if (chat.stream) {
      base["object"] = "chat.completion.chunk";
      response.set_chunked_content_provider(
          "text/event-stream", [this, &request, base, prompt = std::move(prompt), count,
                                include_usage = chat.include_usage](std::size_t, httplib::DataSink& sink) {
            return StreamAnswer(request, base, prompt, count, include_usage, sink);
          });
      return;
    }
    std::string text;
    const Outcome outcome = Answer(request, prompt, count, [&](const std::string& piece) {
      text += piece;
      return true;
    });
    if (!outcome.complete) throw std::runtime_error("the server is stopping");
    base["object"] = "chat.completion";
    base["choices"] = {{{"index", 0},
                        {"message", {{"role", "assistant"}, {"content", text}}},
                        {"finish_reason", outcome.finish_reason}}};
    base["usage"] = Usage{prompt.size(), outcome.tokens}.ToJson();
    Send(response, base);
  }

  // Returns false if the client didn't get all of it, which closes the connection.
  bool StreamAnswer(const httplib::Request& request, const json& base, std::span<const int> prompt, std::size_t count,
                    bool include_usage, httplib::DataSink& sink) {
    const auto send = [&](const std::string& data) {
      const std::string event = "data: " + data + "\n\n";
      return sink.write(event.data(), event.size());
    };
    const auto send_choice = [&](const json& delta, const json& finish_reason) {
      json chunk = base;
      chunk["choices"] = {{{"index", 0}, {"delta", delta}, {"finish_reason", finish_reason}}};
      return send(chunk.dump());
    };
    try {
      send_choice({{"role", "assistant"}, {"content", ""}}, nullptr);
      const Outcome outcome = Answer(request, prompt, count, [&](const std::string& piece) {
        return send_choice({{"content", piece}}, nullptr);
      });
      if (!outcome.complete) return false;
      send_choice(json::object(), outcome.finish_reason);
      if (include_usage) {
        json chunk = base;
        chunk["choices"] = json::array();
        chunk["usage"] = Usage{prompt.size(), outcome.tokens}.ToJson();
        send(chunk.dump());
      }
      send("[DONE]");
    } catch (const std::exception& problem) {
      send(Problem(problem.what(), false).dump());  // Too late for an error status.
      return false;
    }
    sink.done();
    return true;
  }

  void Tokenize(const httplib::Request& request, httplib::Response& response) {
    const json body = json::parse(request.body, nullptr, false);
    if (!body.is_object() || !body.contains("content") || !body["content"].is_string()) {
      throw std::invalid_argument("the request must be a JSON object with text called 'content'");
    }
    const auto text = body["content"].get<std::string>();
    Send(response, {{"tokens", encoder_.Run([&] { return tokenizer_.Encode(text); })}});
  }

  const std::string name_;
  const Model& model_;
  const Tokenizer& tokenizer_;
  const Compute compute_;
  const ChatFormat format_;
  // Turning a large text into tokens leaves about 100 MB behind on every thread that did it.
  OneThread encoder_;
  std::mutex turn_;  // Held while an answer is made.
  std::atomic<bool> stopping_ = false;
  std::atomic<std::size_t> answers_ = 0;
  httplib::Server http_;
  std::jthread listener_;
};

Server::Server(std::string name, const Model& model, const Tokenizer& tokenizer, const Compute& compute)
    : implementation_(std::make_unique<Implementation>(std::move(name), model, tokenizer, compute)) {}
Server::~Server() = default;
int Server::Start(const std::string& host, int port) { return implementation_->Start(host, port); }
void Server::Stop() { implementation_->Stop(); }

}  // namespace llm
