#include "server/server.h"

#include <gtest/gtest.h>
#include <httplib.h>
#include <pthread.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <future>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "server/program.h"
#include "tiny_model.h"

namespace {

using nlohmann::json;

const char* const kChat = "/v1/chat/completions";
const char* const kJson = "application/json";

// The tiny model with room for much longer answers. Generating all of one would take hours.
llm::ModelConfig Roomy() {
  llm::ModelConfig config = llm::ParseConfig(ReadFile(kTinyModel / "config.json"));
  config.max_tokens = 100000;
  return config;
}

// A server for the tiny model and a client that is connected to it.
class ServerTest : public testing::Test {
 protected:
  explicit ServerTest(const llm::ModelConfig& config = llm::ParseConfig(ReadFile(kTinyModel / "config.json")))
      : model_(config, std::as_bytes(std::span(weights_))) {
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

  std::string weights_ = ReadFile(kTinyModel / "model.safetensors");
  llm::Model model_;
  llm::Tokenizer tokenizer_{ReadFile(kTinyModel / "tokenizer.json")};
  llm::Workers workers_{2};
  llm::Server server_{"tiny", model_, tokenizer_, {.workers = workers_}};
  int port_ = server_.Start("127.0.0.1", 0);
  httplib::Client client_{"127.0.0.1", port_};
};

class RoomyServerTest : public ServerTest {
 protected:
  RoomyServerTest() : ServerTest(Roomy()) {}

  // Asks for an answer that would take hours and leaves after a few pieces of it.
  void StartAndLeave() {
    httplib::Request request;
    request.method = "POST";
    request.path = kChat;
    request.body = json{{"messages", long_chat_}, {"max_tokens", 90000}, {"stream", true}}.dump();
    int pieces = 0;
    request.content_receiver = [&](const char*, std::size_t, std::size_t, std::size_t) { return ++pieces < 5; };
    httplib::Client client("127.0.0.1", port_);
    client.send(request);
    EXPECT_EQ(pieces, 5);
  }

  json long_chat_ = ExpectedChats().back()["messages"];
};

TEST_F(ServerTest, AnswersLikeHuggingFace) {
  for (const auto& expected : ExpectedChats()) {
    if (!expected.contains("tokens")) continue;
    const bool stops = expected["finish_reason"] == "stop";
    // The token that ends an answer is generated too, but it has no text.
    const std::size_t tokens = expected["tokens"].size() + (stops ? 1 : 0);
    const json usage = {{"prompt_tokens", expected["prompt"].size()},
                        {"completion_tokens", tokens},
                        {"total_tokens", expected["prompt"].size() + tokens}};

    const json answer = Post(kChat, {{"messages", expected["messages"]}});
    EXPECT_EQ(answer["object"], "chat.completion");
    EXPECT_EQ(answer["model"], "tiny");
    EXPECT_EQ(answer["usage"], usage);
    ASSERT_EQ(answer["choices"].size(), 1u);
    EXPECT_EQ(answer["choices"][0]["index"], 0);
    EXPECT_EQ(answer["choices"][0]["message"], (json{{"role", "assistant"}, {"content", expected["text"]}}));
    EXPECT_EQ(answer["choices"][0]["finish_reason"], expected["finish_reason"]);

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
    EXPECT_NE(events[0]["id"], answer["id"]);
  }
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
}

TEST_F(ServerTest, LimitsTheSizeOfRequests) {
  const std::size_t limit = 4 * 1024 * 1024, rest = json{{"content", ""}}.dump().size();
  EXPECT_EQ(Post("/tokenize", {{"content", std::string(limit - rest, '!')}})["tokens"], json::array());
  EXPECT_EQ(Post("/tokenize", {{"content", std::string(limit - rest + 1, '!')}}, 413)["error"]["type"],
            "invalid_request_error");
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

TEST_F(RoomyServerTest, SendsTextAsSoonAsItIsKnown) { StartAndLeave(); }

TEST_F(RoomyServerTest, StopsWorkingWhenTheClientLeaves) {
  StartAndLeave();
  // Only one answer is made at a time, so this one has to wait for the abandoned one to end.
  EXPECT_EQ(Post(kChat, {{"messages", long_chat_}, {"max_tokens", 1}})["usage"]["completion_tokens"], 1);

  httplib::Client impatient("127.0.0.1", port_);
  impatient.set_read_timeout(std::chrono::milliseconds(200));
  EXPECT_FALSE(impatient.Post(kChat, json{{"messages", long_chat_}, {"max_tokens", 90000}}.dump(), kJson));
  impatient.stop();
  EXPECT_EQ(Post(kChat, {{"messages", long_chat_}, {"max_tokens", 1}})["usage"]["completion_tokens"], 1);
}

TEST_F(RoomyServerTest, CanStopInTheMiddleOfAnAnswer) {
  std::promise<void> started;
  std::jthread reader([&] {
    httplib::Request request;
    request.method = "POST";
    request.path = kChat;
    request.body = json{{"messages", long_chat_}, {"max_tokens", 90000}, {"stream", true}}.dump();
    std::string text;
    bool first = true;
    request.content_receiver = [&](const char* data, std::size_t size, std::size_t, std::size_t) {
      if (std::exchange(first, false)) started.set_value();
      text.append(data, size);
      return true;
    };
    httplib::Client client("127.0.0.1", port_);
    client.send(request);
    EXPECT_EQ(text.find("[DONE]"), std::string::npos) << "an answer that was broken off looks complete";
    EXPECT_EQ(text.find("finish_reason\":\""), std::string::npos);
  });
  started.get_future().wait();
  server_.Stop();
  reader.join();
  EXPECT_FALSE(client_.Get("/health"));
}

TEST_F(ServerTest, RefusesATokenizerWithMoreTokensThanTheModel) {
  json larger = json::parse(ReadFile(kTinyModel / "tokenizer.json"));
  json extra = larger["added_tokens"].back();
  extra["id"] = 41;
  extra["content"] = "<|extra|>";
  larger["added_tokens"].push_back(extra);
  const llm::Tokenizer tokenizer(larger.dump());
  ASSERT_EQ(tokenizer.size(), 42u);
  EXPECT_THROW(llm::Server("tiny", model_, tokenizer, {.workers = workers_}), std::runtime_error);
}

TEST_F(ServerTest, SaysWhenThePortIsTaken) {
  llm::Workers workers(1);
  const auto start = [&](const std::string& host, int port) {
    return llm::Server("second", model_, tokenizer_, {.workers = workers}).Start(host, port);
  };
  EXPECT_THROW(start("127.0.0.1", port_), std::runtime_error);
  EXPECT_THROW(start("not an address", 0), std::runtime_error);
  EXPECT_NE(start("127.0.0.1", 0), port_);
  server_.Stop();
  EXPECT_EQ(start("127.0.0.1", port_), port_);  // Free again.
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
  for (const int signal : {SIGINT, SIGTERM}) {
    Ready ready;
    std::ostream out(&ready);
    std::ostringstream error;
    auto text = ready.text();
    int code = -1;
    std::thread program([&] {
      const std::string folder = kTinyModel.string();
      code = llm::RunServer(std::vector<const char*>{"llm-server", folder.c_str(), "--threads", "2", "--port", "0"}, out, error);
    });
    ASSERT_EQ(text.wait_for(std::chrono::seconds(20)), std::future_status::ready);
    const std::string address = text.get(), start = "listening on http://127.0.0.1:";
    ASSERT_EQ(address.substr(0, start.size()), start);
    httplib::Client client("127.0.0.1", std::stoi(address.substr(start.size())));
    const httplib::Result models = client.Get("/v1/models");
    ASSERT_TRUE(models);
    EXPECT_EQ(json::parse(models->body)["data"][0]["id"], "tiny");
    pthread_kill(program.native_handle(), signal);
    program.join();
    EXPECT_EQ(code, 0);
    EXPECT_EQ(error.str(), "");
  }
}

TEST(ServerProgram, ExplainsWrongArguments) {
  const std::string folder = kTinyModel.string();
  for (const std::vector<const char*>& arguments : std::vector<std::vector<const char*>>{
           {folder.c_str(), "--port"}, {folder.c_str(), "--port", "65536"}, {folder.c_str(), "--port", "x"},
           {folder.c_str(), "--threads", "0"}, {folder.c_str(), "--stats", "1"}, {folder.c_str(), "--host", ""},
           {folder.c_str(), "--host", "not an address"}, {"/nowhere"}}) {
    std::vector<const char*> command = {"llm-server"};
    command.insert(command.end(), arguments.begin(), arguments.end());
    std::ostringstream out, error;
    EXPECT_EQ(llm::RunServer(command, out, error), 1) << arguments.back();
    EXPECT_EQ(error.str().substr(0, 7), "error: ") << error.str();
    EXPECT_EQ(out.str(), "");
  }
  std::ostringstream out, error;
  EXPECT_EQ(llm::RunServer(std::vector<const char*>{"llm-server"}, out, error), 2);
  EXPECT_EQ(error.str().substr(0, 6), "usage:");
}

}  // namespace
