#include "server/server.h"

#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>

#include "server/chat.h"
#include "server/one_thread.h"

namespace llm {
namespace {

using nlohmann::json;

const char* const kJson = "application/json";
// In bytes. The longest chat that one request can have is about 55 kB of ordinary text, and about 160 kB if every
// letter is escaped. A text of digits takes 240 times its size in memory while it's turned into tokens.
constexpr std::size_t kLongestText = std::size_t{1} << 17, kLargestBody = std::size_t{1} << 18;
// Used if the client sets no limit. Memory for the whole answer is set aside before it starts.
constexpr std::size_t kDefaultAnswer = 1024;
// Requests that can be received or refused while all the places are taken. Each one takes a thread.
constexpr std::size_t kMoreRequests = 128;

struct Busy : std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct TooLarge : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Holds one of a limited number of places until it's freed or destroyed. Throws Busy if none is left.
class Place {
 public:
  Place(std::atomic<std::size_t>& taken, std::size_t places) : taken_(&taken) {
    if (++taken > places) {
      --taken;
      throw Busy("the server is busy, try again later");
    }
  }
  ~Place() { Free(); }
  Place(const Place&) = delete;
  Place& operator=(const Place&) = delete;

  void Free() {
    if (taken_ != nullptr) --*std::exchange(taken_, nullptr);
  }

 private:
  std::atomic<std::size_t>* taken_;
};

void Send(httplib::Response& response, const json& body) { response.set_content(body.dump(), kJson); }

void CheckText(std::size_t size) {
  if (size > kLongestText) throw TooLarge("the request has more than " + std::to_string(kLongestText) + " bytes of text");
}

json Problem(const std::string& message, bool clients_fault) {
  return {{"error", {{"message", message}, {"type", clients_fault ? "invalid_request_error" : "server_error"}}}};
}

std::int64_t Now() {
  return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

}  // namespace

class Server::Implementation {
 public:
  Implementation(std::string name, const Model& model, const Tokenizer& tokenizer, const Compute& compute,
                 const Limits& limits)
      : name_(std::move(name)),
        tokenizer_(tokenizer),
        format_(tokenizer),
        longest_(std::min(limits.scheduler.each, model.config().max_tokens)),
        places_(limits.scheduler.running + limits.waiting),
        scheduler_(model, compute, limits.scheduler) {
    if (tokenizer.size() > model.config().vocab_size) {
      throw std::runtime_error("the tokenizer has more tokens than the model");
    }
    http_.set_payload_max_length(kLargestBody);
    http_.set_tcp_nodelay(true);  // Otherwise the system holds back small pieces of text.
    // By default, two servers could share one port, and each would get some of the requests.
    http_.set_socket_options([](socket_t socket) { httplib::set_socket_opt(socket, SOL_SOCKET, SO_REUSEADDR, 1); });
    // Without this, a connection takes a thread even while its client asks for nothing.
    http_.set_keep_alive_parking(true);
    http_.new_task_queue = [threads = places_ + kMoreRequests] { return new httplib::ThreadPool(threads); };
    http_.Post("/v1/chat/completions",
               Receiving([this](const httplib::Request& in, std::string body, httplib::Response& out) {
                 Chat(in, std::move(body), out);
               }));
    http_.Post("/tokenize", Receiving([this](const auto&, std::string body, auto& out) {
      const Place place(taken_, places_);
      const auto encode = [&] {
        const std::string text = ParseTokenizeRequest(std::exchange(body, {}));
        CheckText(text.size());
        return json{{"tokens", tokenizer_.Encode(text)}}.dump();
      };
      out.set_content(Read(encode), kJson);
    }));
    http_.Get("/v1/models", [this](const auto&, auto& out) {
      Send(out, {{"object", "list"}, {"data", {{{"id", name_}, {"object", "model"}, {"owned_by", "llm-server"}}}}});
    });
    http_.Get("/health", [](const auto&, auto& out) { Send(out, {{"status", "ok"}}); });
    // For errors that the HTTP library finds, such as an unknown address.
    http_.set_error_handler([](const auto&, auto& out) {
      if (!out.body.empty()) return;
      const bool too_large = out.status == httplib::StatusCode::PayloadTooLarge_413;
      Send(out, Problem(too_large ? "the request has more than " + std::to_string(kLargestBody) + " bytes"
                                  : httplib::status_message(out.status), true));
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
    scheduler_.Stop();
    http_.stop();
    if (listener_.joinable()) listener_.join();  // Until then, the port may still be open.
  }

 private:
  struct Usage {
    std::size_t prompt, answer, known;
    json ToJson() const {
      return {{"prompt_tokens", prompt},
              {"completion_tokens", answer},
              {"total_tokens", prompt + answer},
              {"prompt_tokens_details", {{"cached_tokens", known}}}};
    }
  };
  struct Outcome {
    const char* finish_reason = "length";
    std::size_t tokens = 0;
  };

  using Handler = std::function<void(const httplib::Request&, std::string body, httplib::Response&)>;

  // Reads the body for `handler` and turns errors into an answer that says what's wrong. If the library
  // read the body, it would refuse long ones from clients that don't say they send JSON, such as curl.
  httplib::Server::HandlerWithContentReader Receiving(Handler handler) {
    return [this, handler = std::move(handler)](const httplib::Request& request, httplib::Response& response,
                                                const httplib::ContentReader& read) {
      try {
        if (request.is_multipart_form_data()) throw std::invalid_argument("the request must be JSON, not a form");
        std::string body;
        const bool complete = read([&](const char* data, std::size_t size) {
          body.append(data, size);
          return !stopping_;  // A slow client must not keep the server from stopping.
        });
        if (complete) handler(request, std::move(body), response);  // If not, the library says why.
      } catch (const std::invalid_argument& problem) {
        response.status = httplib::StatusCode::BadRequest_400;
        Send(response, Problem(problem.what(), true));
      } catch (const TooLarge& problem) {
        response.status = httplib::StatusCode::PayloadTooLarge_413;
        Send(response, Problem(problem.what(), true));
      } catch (const Busy& problem) {
        response.status = httplib::StatusCode::ServiceUnavailable_503;
        response.set_header("Retry-After", "1");  // OpenAI's own client library then tries again by itself.
        Send(response, Problem(problem.what(), false));
      } catch (const std::exception& problem) {
        response.status = httplib::StatusCode::InternalServerError_500;
        Send(response, Problem(problem.what(), false));
      }
    };
  }

  // Runs a job that turns a request into tokens, after those that came before it.
  template <typename Job>
  std::invoke_result_t<Job> Read(const Job& job) {
    return reader_.Run([&] {
      if (stopping_) throw std::runtime_error("the server is stopping");
      return job();
    });
  }

  // Passes on the answer's text piece by piece. Throws if the client leaves, the server stops, or `send`
  // returns false. Frees the place before the client can tell that the answer is complete, so that it can
  // come back at once.
  Outcome PassOn(const httplib::Request& request, Answer& answer, Place& place,
                 const std::function<bool(const std::string&)>& send) {
    Outcome outcome;
    TextStream stream(tokenizer_);
    const auto pass_on = [&](const std::string& text) {
      if (!text.empty() && !send(text)) throw std::runtime_error("the client is gone");
    };
    const auto wanted = [&] { return !request.is_connection_closed(); };
    while (const std::optional<int> token = answer.Next(wanted)) {
      ++outcome.tokens;
      if (format_.EndsAnswer(*token)) {
        outcome.finish_reason = "stop";
      } else {
        pass_on(stream.Add(*token));
      }
    }
    place.Free();
    pass_on(stream.Finish());
    return outcome;
  }

  void Chat(const httplib::Request& request, std::string body, httplib::Response& response) {
    // Before the request is even read, because reading many large ones takes a while.
    const auto place = std::make_shared<Place>(taken_, places_);
    ChatRequest chat;
    // Only the tokens stay in memory while the request waits for its turn.
    std::vector<int> tokens = Read([&] {
      chat = ParseChatRequest(std::exchange(body, {}));
      CheckText(std::transform_reduce(chat.messages.begin(), chat.messages.end(), std::size_t{0}, std::plus{},
                                      [](const Message& message) { return message.content.size(); }));
      return format_.Prompt(std::exchange(chat.messages, {}));
    });
    const std::size_t prompt = tokens.size(), room = longest_ - std::min(longest_, prompt);
    // At least one token, so that a prompt that leaves no room is refused.
    const std::size_t count = chat.max_tokens.value_or(std::clamp(room, std::size_t{1}, kDefaultAnswer));
    const auto is_end = [this](int token) { return format_.EndsAnswer(token); };
    const std::shared_ptr<Answer> answer = scheduler_.Start(std::move(tokens), count, is_end);
    const std::string id = "chatcmpl-" + std::to_string(Now()) + "-" + std::to_string(++answers_);
    json base = {{"id", id}, {"created", Now()}, {"model", name_}};

    if (chat.stream) {
      base["object"] = "chat.completion.chunk";
      response.set_chunked_content_provider(
          "text/event-stream", [this, &request, base, prompt, answer, place,
                                include_usage = chat.include_usage](std::size_t, httplib::DataSink& sink) {
            const bool complete = StreamAnswer(request, base, prompt, *answer, *place, include_usage, sink);
            if (complete) sink.done();
            return complete;  // If not, the connection is closed, so the client can tell.
          });
      return;
    }
    std::string text;
    const Outcome outcome = PassOn(request, *answer, *place, [&](const std::string& piece) {
      text += piece;
      return true;
    });
    base["object"] = "chat.completion";
    base["choices"] = {{{"index", 0},
                        {"message", {{"role", "assistant"}, {"content", text}}},
                        {"finish_reason", outcome.finish_reason}}};
    base["usage"] = Usage{prompt, outcome.tokens, answer->known()}.ToJson();
    Send(response, base);
  }

  // Returns whether the client got all of it.
  bool StreamAnswer(const httplib::Request& request, const json& base, std::size_t prompt, Answer& answer,
                    Place& place, bool include_usage, httplib::DataSink& sink) {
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
      const Outcome outcome = PassOn(request, answer, place, [&](const std::string& piece) {
        return send_choice({{"content", piece}}, nullptr);
      });
      send_choice(json::object(), outcome.finish_reason);
      if (include_usage) {
        json chunk = base;
        chunk["choices"] = json::array();
        chunk["usage"] = Usage{prompt, outcome.tokens, answer.known()}.ToJson();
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
  const Tokenizer& tokenizer_;
  const ChatFormat format_;
  // Reading a large request and turning it into tokens takes up to 40 MB for a moment, and leaves much
  // of it behind on every thread that did it. So one thread does it for all requests.
  OneThread reader_;
  const std::size_t longest_;  // The most tokens for a prompt and its answer.
  const std::size_t places_;
  std::atomic<std::size_t> taken_ = 0;
  std::atomic<bool> stopping_ = false;
  Scheduler scheduler_;
  std::atomic<std::size_t> answers_ = 0;
  httplib::Server http_;
  std::jthread listener_;
};

Server::Server(std::string name, const Model& model, const Tokenizer& tokenizer, const Compute& compute,
               const Limits& limits)
    : implementation_(std::make_unique<Implementation>(std::move(name), model, tokenizer, compute, limits)) {}
Server::~Server() = default;
int Server::Start(const std::string& host, int port) { return implementation_->Start(host, port); }
void Server::Stop() { implementation_->Stop(); }

}  // namespace llm
