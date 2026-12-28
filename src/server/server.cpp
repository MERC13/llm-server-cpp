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
constexpr std::size_t kLargestBody = std::size_t{1} << 20;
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
    http_.Post("/v1/chat/completions",
               Reading([this](const httplib::Request& in, std::string body, httplib::Response& out) {
                 Chat(in, std::move(body), out);
               }));
    http_.Post("/tokenize", Reading([this](const auto&, std::string body, auto& out) {
      const auto encode = [&] { return tokenizer_.Encode(ParseTokenizeRequest(std::exchange(body, {}))); };
      Send(out, {{"tokens", reader_.Run(encode)}});
    }));
    http_.Get("/v1/models", [this](const auto&, auto& out) {
      Send(out, {{"object", "list"}, {"data", {{{"id", name_}, {"object", "model"}, {"owned_by", "llm-server"}}}}});
    });
    http_.Get("/health", [](const auto&, auto& out) { Send(out, {{"status", "ok"}}); });
    // For errors that the HTTP library finds, such as an unknown address.
    http_.set_error_handler([](const auto&, auto& out) {
      if (out.body.empty()) Send(out, Problem(httplib::status_message(out.status), true));
    });
  }

  ~Implementation() { Stop(); }

  int Start(const std::string& host, int port) {
    const std::string address = host + ":" + std::to_string(port);
    const bool listening = port == 0 ? (port = http_.bind_to_any_port(host)) != -1 : http_.bind_to_port(host, port);
    if (!listening) throw std::runtime_error("cannot listen on " + address);
    listener_ = std::jthread([this] { http_.listen_after_bind(); });
    return port;
  }

  void Stop() {
    stopping_ = true;
    http_.stop();
  }

 private:
  struct Usage {
    std::size_t prompt, answer;
    json ToJson() const {
      return {{"prompt_tokens", prompt}, {"completion_tokens", answer}, {"total_tokens", prompt + answer}};
    }
  };
  struct Outcome {
    const char* finish_reason = "length";
    std::size_t tokens = 0;
  };

  using Handler = std::function<void(const httplib::Request&, std::string body, httplib::Response&)>;

  // Reads the body for `handler` and turns errors into an answer that says what's wrong. If the library
  // read the body, it would refuse long ones from clients that don't say they send JSON, such as curl.
  static httplib::Server::HandlerWithContentReader Reading(Handler handler) {
    return [handler = std::move(handler)](const httplib::Request& request, httplib::Response& response,
                                          const httplib::ContentReader& read) {
      try {
        if (request.is_multipart_form_data()) throw std::invalid_argument("the request must be JSON, not a form");
        std::string body;
        const bool complete = read([&](const char* data, std::size_t size) {
          body.append(data, size);
          return true;
        });
        if (complete) handler(request, std::move(body), response);  // If not, the library says why.
      } catch (const std::invalid_argument& problem) {
        response.status = httplib::StatusCode::BadRequest_400;
        Send(response, Problem(problem.what(), true));
      } catch (const std::exception& problem) {
        response.status = httplib::StatusCode::InternalServerError_500;
        Send(response, Problem(problem.what(), false));
      }
    };
  }

  // Generates one answer, once it's this request's turn, and passes on its text piece by piece. Throws
  // if the client leaves, the server stops, or `send` returns false.
  Outcome Answer(const httplib::Request& request, std::span<const int> prompt, std::size_t count,
                 const std::function<bool(const std::string&)>& send) {
    const std::lock_guard turn(turn_);
    Outcome outcome;
    TextStream stream(tokenizer_);
    const auto keep_going = [](bool wanted) {
      if (!wanted) throw std::runtime_error("the answer was broken off");
    };
    const auto pass_on = [&](const std::string& text) { keep_going(text.empty() || send(text)); };
    Compute compute = compute_;
    compute.before_block = [&] { keep_going(!stopping_ && !request.is_connection_closed()); };
    Generate(model_, prompt, count, compute, [&](int token, std::span<const float>) {
      ++outcome.tokens;
      if (format_.EndsAnswer(token)) {
        outcome.finish_reason = "stop";
        return false;
      }
      pass_on(stream.Add(token));
      return true;
    });
    pass_on(stream.Finish());
    return outcome;
  }

  void Chat(const httplib::Request& request, std::string body, httplib::Response& response) {
    ChatRequest chat;
    // Only the tokens stay in memory while the request waits for its turn.
    std::vector<int> prompt = reader_.Run([&] {
      chat = ParseChatRequest(std::exchange(body, {}));
      return format_.Prompt(std::exchange(chat.messages, {}));
    });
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
            const bool complete = StreamAnswer(request, base, prompt, count, include_usage, sink);
            if (complete) sink.done();
            return complete;  // If not, the connection is closed, so the client can tell.
          });
      return;
    }
    std::string text;
    const Outcome outcome = Answer(request, prompt, count, [&](const std::string& piece) {
      text += piece;
      return true;
    });
    base["object"] = "chat.completion";
    base["choices"] = {{{"index", 0},
                        {"message", {{"role", "assistant"}, {"content", text}}},
                        {"finish_reason", outcome.finish_reason}}};
    base["usage"] = Usage{prompt.size(), outcome.tokens}.ToJson();
    Send(response, base);
  }

  // Returns whether the client got all of it.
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
      send_choice(json::object(), outcome.finish_reason);
      if (include_usage) {
        json chunk = base;
        chunk["choices"] = json::array();
        chunk["usage"] = Usage{prompt.size(), outcome.tokens}.ToJson();
        send(chunk.dump());
      }
      send("[DONE]");
      return true;
    } catch (const std::exception& problem) {
      send(Problem(problem.what(), false).dump());  // Too late for an error status.
      return false;
    }
  }

  const std::string name_;
  const Model& model_;
  const Tokenizer& tokenizer_;
  const Compute compute_;
  const ChatFormat format_;
  // Reading a large request and turning it into tokens takes over 100 MB for a moment, and leaves much
  // of it behind on every thread that did it. So one thread does it for all requests.
  OneThread reader_;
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
