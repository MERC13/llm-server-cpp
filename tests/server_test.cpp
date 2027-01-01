#include "server/server.h"

#include <dlfcn.h>
#include <gtest/gtest.h>
#include <httplib.h>
#include <malloc.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstring>
#include <ctime>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "deadline.h"
#include "server/program.h"
#include "tiny_model.h"

namespace {

using nlohmann::json;

const char* const kChat = "/v1/chat/completions";
const char* const kJson = "application/json";

// The tiny model with room for much longer answers. Generating all of one would take minutes.
llm::ModelConfig Roomy() {
  llm::ModelConfig config = llm::ParseConfig(ReadFile(kTinyModel / "config.json"));
  config.max_tokens = 10000;
  return config;
}

// The options that were set on any connection, noted by standing in for the system's function below.
std::mutex options_mutex;
std::set<std::tuple<int, int, int>> socket_options;
std::set<std::pair<int, int>> memory_options;  // The same for the C library's.
int connection_queue = 0;  // How many connections the server asked the system to hold until it accepts them.
// What to do once, on the server's thread, when it is about to send the end of an answer.
std::function<void()> before_the_end;

// A connection to the server that never reads.
class Connection {
 public:
  Connection(int port, const std::string& text) {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<std::uint16_t>(port));
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(socket_, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0 || !Send(text)) {
      throw std::runtime_error("cannot connect");
    }
  }
  ~Connection() { close(socket_); }
  Connection(const Connection&) = delete;
  Connection& operator=(const Connection&) = delete;

  // Returns false if the server has closed the connection.
  bool Send(const std::string& text) const {
    return send(socket_, text.data(), text.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(text.size());
  }

  // Waits for the start of the response, such as "HTTP/1.1 200".
  std::string ReceiveStatus() const {
    std::string status(12, ' ');
    const ssize_t size = recv(socket_, status.data(), status.size(), MSG_WAITALL);
    return status.substr(0, static_cast<std::size_t>(std::max<ssize_t>(size, 0)));
  }

 private:
  int socket_ = socket(AF_INET, SOCK_STREAM, 0);
};

// A server for the tiny model and a client that is connected to it.
class ServerTest : public testing::Test {
 protected:
  explicit ServerTest(const llm::ModelConfig& config = llm::ParseConfig(ReadFile(kTinyModel / "config.json")),
                      std::string weights = ReadFile(kTinyModel / "model.safetensors"),
                      const llm::Server::Limits& limits = {})
      : weights_(std::move(weights)),
        model_(config, std::as_bytes(std::span(weights_))),
        server_("tiny", model_, tokenizer_, {.workers = workers_}, limits) {
    client_.set_read_timeout(20);
  }

  json Post(const char* path, const json& body, int status = 200) {
    const httplib::Result result = client_.Post(path, body.dump(), kJson);
    if (!result) throw std::runtime_error("no answer: " + to_string(result.error()));
    EXPECT_EQ(result->status, status) << result->body;
    EXPECT_EQ(result->get_header_value("Content-Type"), kJson);
    return json::parse(result->body);
  }

  // Returns the events of a stream. The last one has to be [DONE].
  std::vector<json> Stream(json body) {
    body["stream"] = true;
    const httplib::Result result = client_.Post(kChat, body.dump(), kJson);
    if (!result) throw std::runtime_error("no answer: " + to_string(result.error()));
    EXPECT_EQ(result->status, 200) << result->body;
    EXPECT_EQ(result->get_header_value("Content-Type"), "text/event-stream");
    std::vector<json> events;
    std::string text = result->body;
    for (std::size_t end = 0; (end = text.find("\n\n")) != std::string::npos; text.erase(0, end + 2)) {
      EXPECT_EQ(text.substr(0, 6), "data: ");
      const std::string data = text.substr(6, end - 6);
      if (data == "[DONE]") {
        EXPECT_EQ(text.size(), end + 2) << "something follows the end";
        return events;
      }
      events.push_back(json::parse(data));
    }
    ADD_FAILURE() << "the stream never says that it's done";
    return events;
  }

  // Asks for a stream and returns all of its text, and whether it ended properly.
  std::pair<std::string, bool> RawStream(json body, const std::function<void()>& on_text = [] {}) {
    body["stream"] = true;
    httplib::Request request;
    request.method = "POST";
    request.path = kChat;
    request.body = body.dump();
    std::string text;
    request.content_receiver = [&](const char* data, std::size_t size, std::size_t, std::size_t) {
      text.append(data, size);
      on_text();
      return true;
    };
    const bool complete = static_cast<bool>(httplib::Client("127.0.0.1", port_).send(request));
    return {text, complete};
  }

  const Deadline deadline_;
  std::string weights_;
  llm::Model model_;
  llm::Tokenizer tokenizer_{ReadFile(kTinyModel / "tokenizer.json")};
  llm::Workers workers_{2};
  llm::Server server_;
  int port_ = server_.Start("127.0.0.1", 0);
  httplib::Client client_{"127.0.0.1", port_};
};

class RoomyServerTest : public ServerTest {
 protected:
  explicit RoomyServerTest(const llm::Server::Limits& limits = {})
      : ServerTest(Roomy(), ReadFile(kTinyModel / "model.safetensors"), limits) {}

  // Asks for an answer that would take minutes and leaves after a few pieces of it.
  void StartAndLeave() {
    httplib::Request request;
    request.method = "POST";
    request.path = kChat;
    request.body = json{{"messages", long_chat_}, {"max_tokens", 8000}, {"stream", true}}.dump();
    int pieces = 0;
    request.content_receiver = [&](const char*, std::size_t, std::size_t, std::size_t) { return ++pieces < 5; };
    httplib::Client client("127.0.0.1", port_);
    client.send(request);
    EXPECT_EQ(pieces, 5);
  }

  json long_chat_ = ExpectedChats().back()["messages"];

  // Connects clients that ask for a long answer, and returns once all of them have their place. A streamed
  // response starts at that moment. Asking the server whether it's full instead would take a place for a
  // moment, and one of these clients could be refused because of that.
  std::vector<std::unique_ptr<Connection>> TakePlaces(std::size_t count) {
    const std::string body = json{{"messages", long_chat_}, {"max_tokens", 8000}, {"stream", true}}.dump();
    const std::string request = "POST /v1/chat/completions HTTP/1.1\r\nHost: a\r\nContent-Length: " +
                                std::to_string(body.size()) + "\r\n\r\n" + body;
    std::vector<std::unique_ptr<Connection>> clients(count);
    for (auto& client : clients) client = std::make_unique<Connection>(port_, request);
    for (const auto& client : clients) EXPECT_EQ(client->ReceiveStatus(), "HTTP/1.1 200");
    return clients;
  }
};

TEST_F(ServerTest, AnswersLikeHuggingFace) {
  int answers = 0;
  const std::int64_t start = std::time(nullptr);
  // The text of all requests so far. What a new one has in common with any of them is in memory, in blocks of 16.
  std::vector<std::vector<int>> texts;
  std::size_t most_known = 0;
  const auto usage_of = [&](const json& expected, std::size_t tokens) {
    const std::vector<int> prompt = expected["prompt"];
    std::size_t known = 0;
    for (const std::vector<int>& text : texts) {
      const auto [ours, theirs] = std::ranges::mismatch(std::span(prompt).first(prompt.size() - 1), text);
      known = std::max(known, static_cast<std::size_t>(theirs - text.begin()) / 16 * 16);
    }
    most_known = std::max(most_known, known);
    texts.push_back(prompt);
    for (const int token : expected["tokens"]) texts.back().push_back(token);
    if (expected["finish_reason"] == "length") texts.back().pop_back();  // The model never read the last one.
    return json{{"prompt_tokens", prompt.size()},
                {"completion_tokens", tokens},
                {"total_tokens", prompt.size() + tokens},
                {"prompt_tokens_details", {{"cached_tokens", known}}}};
  };
  for (const auto& expected : ExpectedChats()) {
    if (!expected.contains("tokens")) continue;
    const bool stops = expected["finish_reason"] == "stop";
    // The token that ends an answer is generated too, but it has no text.
    const std::size_t tokens = expected["tokens"].size() + (stops ? 1 : 0);
    json usage = usage_of(expected, tokens);
    const json answer = Post(kChat, {{"messages", expected["messages"]}});
    EXPECT_EQ(answer["object"], "chat.completion");
    EXPECT_GE(answer["created"], start);
    EXPECT_LE(answer["created"], std::time(nullptr));
    EXPECT_EQ(answer["model"], "tiny");
    EXPECT_EQ(answer["usage"], usage);
    ASSERT_EQ(answer["choices"].size(), 1u);
    EXPECT_EQ(answer["choices"][0]["index"], 0);
    EXPECT_EQ(answer["choices"][0]["message"], (json{{"role", "assistant"}, {"content", expected["text"]}}));
    EXPECT_EQ(answer["choices"][0]["finish_reason"], expected["finish_reason"]);

    usage = usage_of(expected, tokens);
    const auto events = Stream({{"messages", expected["messages"]}, {"stream_options", {{"include_usage", true}}}});
    ASSERT_GE(events.size(), 4u);
    std::string text;
    for (std::size_t n = 0; n < events.size(); ++n) {
      EXPECT_EQ(events[n]["object"], "chat.completion.chunk");
      EXPECT_EQ(events[n]["model"], "tiny");
      EXPECT_EQ(events[n]["id"], events[0]["id"]);
      if (n + 1 == events.size()) {
        EXPECT_EQ(events[n]["choices"], json::array());
        EXPECT_EQ(events[n]["usage"], usage);
        break;
      }
      EXPECT_FALSE(events[n].contains("usage"));
      ASSERT_EQ(events[n]["choices"].size(), 1u);
      const json& choice = events[n]["choices"][0];
      EXPECT_EQ(choice["index"], 0);
      if (n + 2 == events.size()) {
        EXPECT_EQ(choice["finish_reason"], expected["finish_reason"]);
        EXPECT_EQ(choice["delta"], json::object());
        continue;
      }
      EXPECT_EQ(choice["finish_reason"], nullptr);
      if (n == 0) {
        EXPECT_EQ(choice["delta"], (json{{"role", "assistant"}, {"content", ""}}));
      } else {
        EXPECT_NE(choice["delta"]["content"], "");
        text += choice["delta"]["content"].get<std::string>();
      }
    }
    EXPECT_EQ(text, expected["text"].get<std::string>());
    EXPECT_TRUE(answer["id"].get<std::string>().ends_with("-" + std::to_string(++answers))) << answer["id"];
    EXPECT_TRUE(events[0]["id"].get<std::string>().ends_with("-" + std::to_string(++answers))) << events[0]["id"];
  }
  EXPECT_GE(most_known, 32u);
}

TEST_F(ServerTest, StopsAtTheRequestedLength) {
  const json chat = ExpectedChats().back();  // Runs until the space is used up.
  const std::vector<int> tokens = chat["tokens"];
  const json answer = Post(kChat, {{"messages", chat["messages"]}, {"max_tokens", 3}});
  EXPECT_EQ(answer["usage"]["completion_tokens"], 3);
  EXPECT_EQ(answer["choices"][0]["finish_reason"], "length");
  EXPECT_EQ(answer["choices"][0]["message"]["content"], tokenizer_.Decode(std::span(tokens).first(3)));
  EXPECT_EQ(Stream({{"messages", chat["messages"]}, {"max_tokens", 3}}).back()["choices"][0]["finish_reason"],
            "length");

  EXPECT_EQ(Post(kChat, {{"messages", chat["messages"]}, {"max_tokens", tokens.size()}})["choices"][0]["message"]["content"],
            chat["text"]);
  const json error = Post(kChat, {{"messages", chat["messages"]}, {"max_tokens", tokens.size() + 1}}, 400);
  EXPECT_NE(error["error"]["message"].get<std::string>().find("64"), std::string::npos) << error;
}

TEST_F(ServerTest, UsesTheLastTokenThereIsRoomFor) {
  const auto chat = [](std::size_t letters) {
    return json{{"messages", {{{"role", "system"}, {"content", ""}}, {{"role", "user"}, {"content", std::string(letters, 'a')}}}}};
  };
  const std::size_t others = Post(kChat, chat(1))["usage"]["prompt_tokens"].get<std::size_t>() - 1;
  const json usage = Post(kChat, chat(63 - others))["usage"];
  EXPECT_EQ(usage["prompt_tokens"], 63);
  EXPECT_EQ(usage["completion_tokens"], 1);
  EXPECT_EQ(usage["total_tokens"], 64);
  const json error = Post(kChat, chat(64 - others), 400)["error"];
  EXPECT_EQ(error["message"], "the model can handle 64 tokens, but the prompt has 64 and the answer may have 1");
}

TEST_F(ServerTest, ExplainsWhatIsWrong) {
  const json chat = {{"messages", {{{"role", "user"}, {"content", "a"}}}}};  // Too long with the default system message.
  for (const json& error : {Post(kChat, {{"messages", 5}}, 400), Post(kChat, chat, 400), Post("/tokenize", {{"text", "a"}}, 400),
                            Post("/tokenize", {{"content", 5}}, 400), Post("/tokenize", 5, 400), Post("/nothing", {}, 404)}) {
    EXPECT_EQ(error["error"]["type"], "invalid_request_error") << error;
    EXPECT_NE(error["error"]["message"], "") << error;
  }
  json streamed = chat;
  streamed["stream"] = true;  // Also before a stream has started.
  Post(kChat, streamed, 400);
  for (const char* path : {kChat, "/tokenize"}) {
    const httplib::Result result = client_.Post(path, "{not json", kJson);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->status, 400) << path;
  }
}

// Its weights are all about 3e38, which overflows as soon as they are used.
class BrokenModelTest : public ServerTest {
 protected:
  BrokenModelTest() : ServerTest(Config()) {}
  static llm::ModelConfig Config() {
    llm::ModelConfig config = llm::ParseConfig(ReadFile(kTinyModel / "config.json"));
    config.norm_epsilon = std::numeric_limits<float>::quiet_NaN();  // Makes every score NaN.
    return config;
  }
};

TEST_F(BrokenModelTest, SaysThatItIsTheServersFault) {
  const json chat = {{"messages", ExpectedChats().back()["messages"]}};
  const json error = Post(kChat, chat, 500)["error"];
  EXPECT_EQ(error["type"], "server_error");
  EXPECT_NE(error["message"].get<std::string>().find("not finite"), std::string::npos) << error;

  const auto [text, complete] = RawStream(chat);
  EXPECT_NE(text.find(json{{"error", error}}.dump()), std::string::npos) << text;
  EXPECT_EQ(text.find("[DONE]"), std::string::npos);
  EXPECT_FALSE(complete) << "a failed answer looks complete";
}

// Small pieces of text have to leave at once, and a port that was just in use has to be free again. If the queue is
// full, the system ignores new clients. They try again after 1, 3, 7, 15 and more seconds, so it has to be long.
TEST_F(ServerTest, SetsUpItsConnections) {
  Post("/tokenize", {{"content", "a"}});
  const std::lock_guard lock(options_mutex);
  EXPECT_TRUE(socket_options.contains({IPPROTO_TCP, TCP_NODELAY, 1}));
  EXPECT_TRUE(socket_options.contains({SOL_SOCKET, SO_REUSEADDR, 1}));
  EXPECT_EQ(connection_queue, 4096);
  for (const auto& [level, name, value] : socket_options) EXPECT_FALSE(level == SOL_SOCKET && name == SO_REUSEPORT);
}

// Reading a request takes many times its size in memory, so nobody may send more than any real chat needs.
TEST_F(ServerTest, LimitsTheSizeOfRequests) {
  const std::size_t most_text = 131072, most_bytes = 262144;
  const auto refusal = [&](const char* path, const std::string& body) {
    const httplib::Result result = client_.Post(path, body, kJson);
    if (!result) throw std::runtime_error("no answer: " + to_string(result.error()));
    const json answer = json::parse(result->body);
    if (result->status == 200) return std::string("none");
    EXPECT_EQ(answer["error"]["type"], "invalid_request_error");
    return std::to_string(result->status) + " " + answer["error"]["message"].get<std::string>();
  };
  const auto padded = [](const std::string& body, std::size_t size) { return body + std::string(size - body.size(), ' '); };
  const std::string long_text = "413 the request has more than 131072 bytes of text", long_body = "413 the request has more than 262144 bytes";

  const auto text = [](std::size_t size) { return json{{"content", std::string(size, '!')}}.dump(); };
  EXPECT_EQ(refusal("/tokenize", text(most_text)), "none");
  EXPECT_EQ(refusal("/tokenize", text(most_text + 1)), long_text);
  EXPECT_EQ(refusal("/tokenize", padded(text(1), most_bytes)), "none");
  EXPECT_EQ(refusal("/tokenize", padded(text(1), most_bytes + 1)), long_body);

  // The text of all messages counts. Even this much is far too long for the model.
  const auto chat = [](std::size_t size) {
    const json half = {{"role", "user"}, {"content", std::string(size / 2, 'a')}};
    const json rest = {{"role", "assistant"}, {"content", std::string(size - size / 2, 'a')}};
    return json{{"messages", {half, rest}}}.dump();
  };
  EXPECT_NE(refusal(kChat, chat(most_text)).find("400 the model can handle 64 tokens"), std::string::npos) << refusal(kChat, chat(most_text));
  EXPECT_EQ(refusal(kChat, chat(most_text + 1)), long_text);
  EXPECT_EQ(refusal(kChat, padded(json{{"messages", ExpectedChats().back()["messages"]}}.dump(), most_bytes)), "none");
  EXPECT_EQ(refusal(kChat, padded(chat(2), most_bytes + 1)), long_body);
  Post("/tokenize", {{"content", "!"}});  // What was left of the last request isn't taken for a new one.
}
TEST_F(ServerTest, DoesNotNeedToBeToldThatItGetsJson) {
  const std::string body = json{{"content", std::string(20000, 'a')}}.dump();
  const httplib::Result form = client_.Post("/tokenize", body, "application/x-www-form-urlencoded");
  ASSERT_TRUE(form);
  EXPECT_EQ(form->status, 200) << form->body;
  EXPECT_EQ(json::parse(form->body)["tokens"].size(), 20000u);

  const httplib::Result files = client_.Post("/tokenize", body, "multipart/form-data; boundary=x");
  ASSERT_TRUE(files);
  EXPECT_EQ(files->status, 400);
  EXPECT_NE(files->body.find("must be JSON"), std::string::npos) << files->body;
}

TEST_F(ServerTest, HasTheOtherEndpoints) {
  for (const auto& expected : ExpectedTexts()) {
    EXPECT_EQ(Post("/tokenize", {{"content", expected["text"]}})["tokens"], expected["tokens"]);
  }
  const httplib::Result health = client_.Get("/health"), models = client_.Get("/v1/models");
  ASSERT_TRUE(health && models);
  EXPECT_EQ(json::parse(health->body), (json{{"status", "ok"}}));
  const json list = json::parse(models->body);
  EXPECT_EQ(list["object"], "list");
  ASSERT_EQ(list["data"].size(), 1u);
  EXPECT_EQ(list["data"][0]["id"], "tiny");
  EXPECT_EQ(list["data"][0]["object"], "model");
}

TEST_F(ServerTest, ManyClientsGetTheirOwnAnswers) {
  const json chats = ExpectedChats();
  std::atomic<int> right{0};
  {
    std::vector<std::jthread> threads;
    for (std::size_t n = 3; n < 9; ++n) {
      threads.emplace_back([&, n] {
        httplib::Client client("127.0.0.1", port_);
        const auto result = client.Post(kChat, json{{"messages", chats[n]["messages"]}}.dump(), kJson);
        if (result && json::parse(result->body)["choices"][0]["message"]["content"] == chats[n]["text"]) ++right;
      });
    }
  }
  EXPECT_EQ(right, 6);
}

TEST_F(RoomyServerTest, LimitsAnswersWhenTheClientDoesNot) {
  EXPECT_EQ(Post(kChat, {{"messages", long_chat_}})["usage"]["completion_tokens"], 1024);
}

// Has space for 10,000 tokens, but one request can only use some of it.
class LimitedServerTest : public RoomyServerTest {
 protected:
  LimitedServerTest() : RoomyServerTest({.scheduler = {.each = 100}}) {}
};

TEST_F(LimitedServerTest, LimitsWhatOneRequestCanUse) {
  EXPECT_EQ(Post(kChat, {{"messages", long_chat_}})["usage"]["total_tokens"], 100);
  const std::size_t prompt = ExpectedChats().back()["prompt"].size();
  EXPECT_EQ(Post(kChat, {{"messages", long_chat_}, {"max_tokens", 100 - prompt}})["usage"]["total_tokens"], 100);
  const json error = Post(kChat, {{"messages", long_chat_}, {"max_tokens", 101 - prompt}}, 400)["error"];
  EXPECT_EQ(error["message"].get<std::string>().substr(0, 30), "one request can use 100 tokens");
}

TEST_F(RoomyServerTest, SendsTextAsSoonAsItIsKnown) { StartAndLeave(); }

// Has one place to run and one to wait, so an answer that nobody wants any more would soon be in the way.
class SmallServerTest : public RoomyServerTest {
 protected:
  SmallServerTest() : RoomyServerTest({.scheduler = {.running = 1}, .waiting = 1}) {}
};

TEST_F(SmallServerTest, StopsWorkingWhenTheClientLeaves) {
  const json request = {{"messages", long_chat_}, {"max_tokens", 1}};
  for (int n = 0; n < 3; ++n) {
    StartAndLeave();
    EXPECT_EQ(Post(kChat, request)["usage"]["completion_tokens"], 1);
  }
  for (int n = 0; n < 3; ++n) {
    httplib::Client impatient("127.0.0.1", port_);
    impatient.set_read_timeout(std::chrono::milliseconds(200));
    EXPECT_FALSE(impatient.Post(kChat, json{{"messages", long_chat_}, {"max_tokens", 8000}}.dump(), kJson));
    impatient.stop();
    EXPECT_EQ(Post(kChat, request)["usage"]["completion_tokens"], 1);
  }
}

TEST_F(SmallServerTest, SaysRightAwayThatItIsBusy) {
  std::vector<std::jthread> clients;
  std::vector<std::promise<void>> accepted(2);
  for (auto& promise : accepted) {
    clients.emplace_back([this, &promise, first = true]() mutable {
      RawStream({{"messages", long_chat_}, {"max_tokens", 8000}}, [&] {
        if (std::exchange(first, false)) promise.set_value();
      });
    });
    promise.get_future().wait();
  }
  for (const bool stream : {false, true}) {
    const json request = {{"messages", long_chat_}, {"stream", stream}};
    const httplib::Result result = client_.Post(kChat, request.dump(), kJson);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->status, 503);
    EXPECT_EQ(result->get_header_value("Retry-After"), "1");
    const json error = json::parse(result->body)["error"];
    EXPECT_EQ(error["type"], "server_error");
    EXPECT_NE(error["message"].get<std::string>().find("busy"), std::string::npos) << error;
  }
  Post(kChat, 5, 503);  // It doesn't even look at the request.
  Post("/tokenize", {{"content", "a"}}, 503);  // This takes as much memory as reading a chat.
  server_.Stop();
}

TEST_F(SmallServerTest, FreesPlacesOfRequestsThatAreWrong) {
  for (int n = 0; n < 5; ++n) {
    Post(kChat, 5, 400);
    Post(kChat, {{"messages", long_chat_}, {"max_tokens", 99999}}, 400);
  }
}

// Has a single place, so a client that comes back at once finds out whether it was already free.
class SingleServerTest : public ServerTest {
 protected:
  SingleServerTest()
      : ServerTest(llm::ParseConfig(ReadFile(kTinyModel / "config.json")), ReadFile(kTinyModel / "model.safetensors"),
                   {.scheduler = {.running = 1}, .waiting = 0}) {}
};

TEST_F(SingleServerTest, FreesThePlaceBeforeTheAnswerIsComplete) {
  json chat = {{"messages", ExpectedChats().back()["messages"]}, {"max_tokens", 2}};
  for (const bool stream : {false, true}) {
    bool came_back = false;
    {
      const std::lock_guard lock(options_mutex);
      before_the_end = [&, again = chat] {
        httplib::Client client("127.0.0.1", port_);
        const httplib::Result result = client.Post(kChat, again.dump(), kJson);
        came_back = result && result->status == 200;
      };
    }
    chat["stream"] = stream;
    EXPECT_TRUE(client_.Post(kChat, chat.dump(), kJson));
    EXPECT_TRUE(came_back) << (stream ? "streamed" : "whole");
  }
}

TEST(ServerLimits, AreTheOnesWeChose) { EXPECT_EQ(llm::Server::Limits{}.waiting, 64u); }

// Has places for one that runs and two that wait. The last one leaves while the one before it still waits.
class QueueServerTest : public RoomyServerTest {
 protected:
  QueueServerTest() : RoomyServerTest({.scheduler = {.running = 1}, .waiting = 2}) {}
};

TEST_F(QueueServerTest, FreesThePlaceOfAnyClientThatLeaves) {
  std::vector<std::unique_ptr<Connection>> clients = TakePlaces(3);
  Post(kChat, 5, 503);
  clients.pop_back();
  int status = 503;
  while (status == 503) {
    const httplib::Result result = client_.Post(kChat, "5", kJson);
    ASSERT_TRUE(result);
    status = result->status;
  }
  EXPECT_EQ(status, 400);  // For what is wrong with the request.
}

// A client that sends its request slowly takes a thread, and there are 128 more than requests that can be
// accepted. That's a limit, so that clients can't make the server start any number of threads.
TEST_F(SmallServerTest, HasThreadsForMoreThanTheAcceptedRequests) {
  const std::string half = "POST /tokenize HTTP/1.1\r\nHost: a\r\nContent-Length: 9\r\n\r\n";
  std::vector<std::unique_ptr<Connection>> clients(129);
  for (auto& client : clients) client = std::make_unique<Connection>(port_, half);
  const auto healthy = [&](std::chrono::milliseconds patience) {
    httplib::Client client("127.0.0.1", port_);
    client.set_read_timeout(patience);
    return static_cast<bool>(client.Get("/health"));
  };
  EXPECT_TRUE(healthy(std::chrono::seconds(4)));
  clients.push_back(std::make_unique<Connection>(port_, half));
  int answers = 0;  // The last connection may not have its thread yet.
  while (answers < 20 && healthy(std::chrono::milliseconds(300))) ++answers;
  EXPECT_LT(answers, 20);
}

// Would have room for all of these to wait, which is more than the HTTP library has threads for.
class CrowdedServerTest : public RoomyServerTest {
 protected:
  CrowdedServerTest() : RoomyServerTest({.scheduler = {.running = 1}, .waiting = 199}) {}

  // Fails if the server doesn't answer within 2 seconds. It lets connections stay idle for 5.
  void ExpectHealthy() {
    httplib::Client client("127.0.0.1", port_);
    client.set_read_timeout(2);
    EXPECT_TRUE(client.Get("/health"));
  }
};

TEST_F(CrowdedServerTest, StaysReachableWhileManyClientsWait) {
  const auto clients = TakePlaces(200);
  Post(kChat, 5, 503);
  ExpectHealthy();
}

TEST_F(CrowdedServerTest, StaysReachableWithManyIdleConnections) {
  std::vector<std::unique_ptr<Connection>> clients(400);
  for (auto& client : clients) client = std::make_unique<Connection>(port_, "GET /health HTTP/1.1\r\nHost: a\r\n\r\n");
  ExpectHealthy();
}

TEST_F(RoomyServerTest, CanStopInTheMiddleOfAnAnswer) {
  std::promise<void> started;
  std::jthread reader([&, first = true]() mutable {
    const auto [text, complete] = RawStream({{"messages", long_chat_}, {"max_tokens", 8000}}, [&] {
      if (std::exchange(first, false)) started.set_value();
    });
    EXPECT_NE(text.find("broken off"), std::string::npos) << text.substr(text.size() - 300);
    EXPECT_EQ(text.find("[DONE]"), std::string::npos);
    EXPECT_FALSE(complete) << "an answer that was broken off looks complete";
  });
  started.get_future().wait();
  server_.Stop();
  reader.join();
  EXPECT_FALSE(client_.Get("/health"));
}

TEST_F(ServerTest, StopsAlthoughAClientIsStillSending) {
  llm::Workers workers(1);
  std::jthread client;
  {
    llm::Server server("second", model_, tokenizer_, {.workers = workers}, {});
    const auto connection = std::make_shared<Connection>(
        server.Start("127.0.0.1", 0), "POST /tokenize HTTP/1.1\r\nHost: a\r\nContent-Length: 200000\r\n\r\n{");
    client = std::jthread([connection] {
      while (connection->Send("x")) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }  // Waits until the server has stopped. If it doesn't, the deadline ends the test.
}

// The server reads one of these after the other, and each takes a while. The tiny tokenizer has no digits, so the
// answers are short. On a busy computer, the server can be done with all of them before this thread gets to stop
// it. So try again until some were still waiting. A server that never drops any fails every time.
TEST_F(ServerTest, DropsWhatItHasNotReadYetWhenItStops) {
  const std::string body = json{{"content", std::string(40000, '1')}}.dump();
  const std::string request =
      "POST /tokenize HTTP/1.1\r\nHost: a\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
  std::map<std::string, int> found;
  for (int attempt = 0; attempt < 10 && found["HTTP/1.1 500"] == 0; ++attempt) {
    llm::Server server("second", model_, tokenizer_, {.workers = workers_}, {});
    const int port = server.Start("127.0.0.1", 0);
    std::vector<std::unique_ptr<Connection>> clients(12);
    for (auto& client : clients) client = std::make_unique<Connection>(port, request);
    EXPECT_EQ(clients.front()->ReceiveStatus(), "HTTP/1.1 200");
    server.Stop();
    for (std::size_t n = 1; n < clients.size(); ++n) ++found[clients[n]->ReceiveStatus()];
  }
  EXPECT_GT(found["HTTP/1.1 500"], 0) << json(found);
}

TEST_F(ServerTest, RefusesATokenizerWithMoreTokensThanTheModel) {
  json larger = json::parse(ReadFile(kTinyModel / "tokenizer.json"));
  json extra = larger["added_tokens"].back();
  extra["id"] = 41;
  extra["content"] = "<|extra|>";
  larger["added_tokens"].push_back(extra);
  const llm::Tokenizer tokenizer(larger.dump());
  ASSERT_EQ(tokenizer.size(), 42u);
  EXPECT_THROW(llm::Server("tiny", model_, tokenizer, {.workers = workers_}, {}), std::runtime_error);
}

TEST_F(ServerTest, SaysWhenThePortIsTaken) {
  llm::Workers workers(1);
  const auto start = [&](const std::string& host, int port) {
    return llm::Server("second", model_, tokenizer_, {.workers = workers}, {}).Start(host, port);
  };
  EXPECT_THROW(start("127.0.0.1", port_), std::runtime_error);
  EXPECT_THROW(start("not an address", 0), std::runtime_error);
  EXPECT_NE(start("127.0.0.1", 0), port_);
  // Ready beforehand, so that it's there at the moment the port has to be free.
  llm::Server next("next", model_, tokenizer_, {.workers = workers}, {});
  EXPECT_TRUE(client_.Get("/health"));  // It closes the port differently if it hasn't accepted anyone yet.
  server_.Stop();
  EXPECT_EQ(next.Start("127.0.0.1", port_), port_);
}

// Hands over the text once it's flushed.
class Ready : public std::stringbuf {
 public:
  std::future<std::string> text() { return ready_.get_future(); }

 private:
  int sync() override {
    ready_.set_value(str());
    return 0;
  }
  std::promise<std::string> ready_;
};

TEST(ServerProgram, RunsUntilItIsToldToStop) {
  const Deadline deadline;
  const std::string folder = kTinyModel.string() + "/";  // The model's name must not become empty.
  for (const auto& [signal, host, options] : std::vector<std::tuple<int, std::string, std::vector<const char*>>>{
           {SIGINT, "127.0.0.1", {}}, {SIGTERM, "127.0.0.2", {"--host", "127.0.0.2"}}}) {
    std::vector<const char*> command = {"llm-server", folder.c_str(), "--threads", "2", "--port", "0"};
    command.insert(command.end(), options.begin(), options.end());
    Ready ready;
    std::ostream out(&ready);
    std::ostringstream error;
    auto text = ready.text();
    int code = -1;
    std::thread program([&] { code = llm::RunServer(command, out, error); });
    const std::string address = text.get(), start = "listening on http://" + host + ":";
    EXPECT_EQ(address.substr(0, start.size()), start);
    httplib::Client client(host, std::stoi(address.substr(address.rfind(':') + 1)));
    const httplib::Result models = client.Get("/v1/models");
    EXPECT_TRUE(models);
    if (models) EXPECT_EQ(json::parse(models->body)["data"][0]["id"], "tiny");
    pthread_kill(program.native_handle(), signal);
    program.join();
    EXPECT_EQ(code, 0);
    EXPECT_EQ(error.str(), "");
  }
  const std::lock_guard lock(options_mutex);
  // The first one is less than the 196,608 bytes of a block of the real model's cache with 16 bits, so that a block that
  // is freed goes back to the system.
  const std::set<std::pair<int, int>> fixed = {{M_MMAP_THRESHOLD, 131072}, {M_TRIM_THRESHOLD, 262144}, {M_ARENA_MAX, 1}};
  EXPECT_EQ(memory_options, fixed);
}

TEST(ServerProgram, CanBeToldNotToShare) {
  const Deadline deadline;
  const std::string folder = kTinyModel.string();
  const std::string chat = json{{"messages", ExpectedChats().back()["messages"]}, {"max_tokens", 1}}.dump();
  for (const std::string sharing : {"", "on", "off"}) {
    std::vector<const char*> command = {"llm-server", folder.c_str(), "--threads", "1", "--port", "0"};
    if (!sharing.empty()) command.insert(command.end(), {"--sharing", sharing.c_str()});
    Ready ready;
    std::ostream out(&ready);
    std::ostringstream error;
    auto text = ready.text();
    std::thread program([&] { llm::RunServer(command, out, error); });
    const std::string address = text.get();
    httplib::Client client("127.0.0.1", std::stoi(address.substr(address.rfind(':') + 1)));
    client.Post(kChat, chat, kJson);
    const httplib::Result second = client.Post(kChat, chat, kJson);
    EXPECT_TRUE(second);
    if (second) {
      const json known = json::parse(second->body)["usage"]["prompt_tokens_details"]["cached_tokens"];
      EXPECT_EQ(known > 0, sharing != "off") << sharing << ": " << known;
    }
    pthread_kill(program.native_handle(), SIGINT);
    program.join();
  }
}

TEST(ServerProgram, RoundsTheWeightsTo8BitsUnlessToldOtherwise) {
  const Deadline deadline;
  const std::string folder = kTinyModel.string();
  const json eight = ExpectedEightBitAnswers()["chat"], four = ExpectedFourBitAnswers()["chat"];
  ASSERT_NE(eight["text"], eight["text_32"]);
  ASSERT_NE(four["text"], four["text_32"]);
  ASSERT_NE(four["text"], four["text_8"]);
  for (const auto& [bits, expected, text_name] : std::vector<std::tuple<std::string, json, std::string>>{
           {"", eight, "text"}, {"8", eight, "text"}, {"32", eight, "text_32"}, {"4", four, "text"}}) {
    const std::string chat = json{{"messages", expected["messages"]}}.dump();
    std::vector<const char*> command = {"llm-server", folder.c_str(), "--threads", "1", "--port", "0"};
    if (!bits.empty()) command.insert(command.end(), {"--bits", bits.c_str()});
    Ready ready;
    std::ostream out(&ready);
    std::ostringstream error;
    auto text = ready.text();
    std::thread program([&] { llm::RunServer(command, out, error); });
    const std::string address = text.get();
    const httplib::Result answer = httplib::Client("127.0.0.1", std::stoi(address.substr(address.rfind(':') + 1))).Post(kChat, chat, kJson);
    EXPECT_TRUE(answer);
    if (answer) {
      EXPECT_EQ(json::parse(answer->body)["choices"][0]["message"]["content"], expected[text_name]) << bits;
    }
    pthread_kill(program.native_handle(), SIGINT);
    program.join();
  }
}

// The request that never ends would keep the server from stopping for 5 seconds.
TEST(ServerProgram, EndsAtOnceWhenItIsToldTwice) {
  const auto tell_twice = [] {
    const Deadline deadline;
    const std::string folder = kTinyModel.string();
    const std::vector<const char*> command = {"llm-server", folder.c_str(), "--threads", "1", "--port", "0"};
    Ready ready;
    std::ostream out(&ready);
    std::ostringstream error;
    auto text = ready.text();
    std::thread program([&] { llm::RunServer(command, out, error); });
    const std::string address = text.get();
    const int port = std::stoi(address.substr(address.rfind(':') + 1));
    const Connection unfinished(port, "POST /tokenize HTTP/1.1\r\n");
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    const auto tell = [&](int signal) { pthread_kill(program.native_handle(), signal); };
    tell(SIGTERM);
    while (httplib::Client("127.0.0.1", port).Get("/health")) continue;
    tell(SIGTERM);
    std::this_thread::sleep_for(std::chrono::seconds(2));
    _exit(0);
  };
  EXPECT_EXIT(tell_twice(), testing::KilledBySignal(SIGTERM), "");
}

TEST(ServerProgram, UsesPort8080UnlessToldOtherwise) {
  const Deadline deadline;
  const std::string folder = kTinyModel.string();
  std::ostringstream out, error;
  EXPECT_EQ(llm::RunServer(std::vector<const char*>{"llm-server", folder.c_str(), "--threads", "1"}, out, error), 1);
  EXPECT_EQ(error.str(), "error: cannot listen on 127.0.0.1:8080\n");
}

TEST(ServerProgram, ExplainsWrongArguments) {
  const std::string folder = kTinyModel.string();
  const std::vector<std::pair<std::vector<const char*>, std::string>> cases = {
      {{folder.c_str(), "--port"}, "--port needs a value"},
      {{folder.c_str(), "--port", "65536"}, "65536"},
      {{folder.c_str(), "--port", "x"}, "x"},
      {{folder.c_str(), "--threads", "0"}, "0 is not between 1 and 256"},
      {{folder.c_str(), "--stats", "1"}, "there is no option called '--stats'"},
      {{folder.c_str(), "--host", ""}, "--host needs a value"},
      {{folder.c_str(), "--sharing", "yes"}, "--sharing is either on or off, not yes"},
      {{folder.c_str(), "--host", "not an address"}, "cannot listen on not an address:8080"},
      {{"/nowhere"}, "/nowhere"},
  };
  for (const auto& [arguments, expected] : cases) {
    std::vector<const char*> command = {"llm-server"};
    command.insert(command.end(), arguments.begin(), arguments.end());
    std::ostringstream out, error;
    EXPECT_EQ(llm::RunServer(command, out, error), 1) << arguments.back();
    EXPECT_EQ(error.str().substr(0, 7), "error: ") << error.str();
    EXPECT_NE(error.str().find(expected), std::string::npos) << error.str() << " should mention " << expected;
    EXPECT_EQ(out.str(), "");
  }
  std::ostringstream out, error;
  EXPECT_EQ(llm::RunServer(std::vector<const char*>{"llm-server"}, out, error), 2);
  EXPECT_EQ(error.str().substr(0, 6), "usage:");
}

}  // namespace

// Port 8080 always looks taken, so that no test depends on what else is running.
extern "C" int bind(int socket, const sockaddr* address, socklen_t size) noexcept {
  sockaddr_in internet{};
  if (address->sa_family == AF_INET && size >= sizeof(internet)) {
    std::memcpy(&internet, address, sizeof(internet));
    if (ntohs(internet.sin_port) == 8080) {
      errno = EADDRINUSE;
      return -1;
    }
  }
  return static_cast<int>(syscall(SYS_bind, socket, address, size));
}

extern "C" int listen(int socket, int queue) noexcept {
  {
    const std::lock_guard lock(options_mutex);
    connection_queue = queue;
  }
  return static_cast<int>(syscall(SYS_listen, socket, queue));
}

extern "C" int setsockopt(int socket, int level, int name, const void* value, socklen_t size) noexcept {
  if (size == sizeof(int)) {
    const std::lock_guard lock(options_mutex);
    socket_options.insert({level, name, *static_cast<const int*>(value)});
  }
  return static_cast<int>(syscall(SYS_setsockopt, socket, level, name, value, size));
}

extern "C" ssize_t send(int socket, const void* data, size_t size, int flags) {
  if (std::string_view(static_cast<const char*>(data), size).find("\"finish_reason\":\"") != std::string_view::npos) {
    std::function<void()> act;
    {
      const std::lock_guard lock(options_mutex);
      act = std::exchange(before_the_end, nullptr);
    }
    if (act) act();
  }
  // Not a direct system call, because ThreadSanitizer has its own version. It learns from it that what one
  // thread did before sending happened before what another does after receiving.
  static const auto next = reinterpret_cast<ssize_t (*)(int, const void*, size_t, int)>(dlsym(RTLD_NEXT, "send"));
  return next(socket, data, size, flags);
}

// Closing a port takes longer on a busy computer. Here it always does.
extern "C" int shutdown(int socket, int how) noexcept {
  int listening = 0;
  socklen_t size = sizeof(listening);
  getsockopt(socket, SOL_SOCKET, SO_ACCEPTCONN, &listening, &size);
  if (listening != 0) std::this_thread::sleep_for(std::chrono::milliseconds(20));
  static const auto next = reinterpret_cast<int (*)(int, int)>(dlsym(RTLD_NEXT, "shutdown"));
  return next(socket, how);
}

extern "C" int mallopt(int name, int value) noexcept {
  const std::lock_guard lock(options_mutex);
  memory_options.insert({name, value});
  return 1;
}
