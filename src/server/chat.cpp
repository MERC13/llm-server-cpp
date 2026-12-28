#include "server/chat.h"

#include <algorithm>
#include <array>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>

namespace llm {
namespace {

using nlohmann::json;

// Options that would change the answer, with the only value that gives what this server does anyway.
// Any other value is an error, because ignoring it would give the client something it didn't ask for.
const std::array<std::pair<const char*, json>, 10> kUnsupported = {{
    {"temperature", 0},  // Always takes the likeliest token.
    {"n", 1},
    {"stop", json::array()},
    {"tools", json::array()},
    {"functions", json::array()},
    {"logprobs", false},
    {"response_format", {{"type", "text"}}},
    {"presence_penalty", 0},
    {"frequency_penalty", 0},
    {"logit_bias", json::object()},
}};

// Returns the value called `name`, or null if there is none.
json Get(const json& object, const char* name) { return object.value(name, json()); }

bool GetFlag(const json& object, const char* name) {
  const json value = Get(object, name);
  if (value.is_null()) return false;
  if (!value.is_boolean()) throw std::invalid_argument(std::string(name) + " must be true or false");
  return value.get<bool>();
}

std::optional<std::size_t> GetCount(const json& object, const char* name) {
  const json value = Get(object, name);
  if (value.is_null()) return std::nullopt;
  if (!value.is_number_unsigned() || value == 0) {
    throw std::invalid_argument(std::string(name) + " must be a whole number above 0");
  }
  return value.get<std::size_t>();
}

std::string ReadContent(const json& content) {
  if (content.is_string()) return content;
  if (!content.is_array()) throw std::invalid_argument("the content of messages must be text or a list of text parts");
  std::string text;
  for (const json& part : content) {
    if (!part.is_object() || Get(part, "type") != "text" || !Get(part, "text").is_string()) {
      throw std::invalid_argument("messages can only have parts of the type 'text'");
    }
    text += part["text"].get<std::string>();
  }
  return text;
}

Message ReadMessage(const json& message) {
  if (!message.is_object()) throw std::invalid_argument("messages must be objects with a role and content");
  const json role = Get(message, "role");
  if (role != "system" && role != "user" && role != "assistant") {
    throw std::invalid_argument("the role of messages must be system, user or assistant");
  }
  return {role, ReadContent(Get(message, "content"))};
}

}  // namespace

ChatRequest ParseChatRequest(std::string_view body) {
  const json request = json::parse(body, nullptr, false);
  if (!request.is_object()) throw std::invalid_argument("the request must be a JSON object");
  for (const auto& [name, only] : kUnsupported) {
    const json value = Get(request, name);
    if (!value.is_null() && value != only) {
      throw std::invalid_argument("this server only supports " + only.dump() + " for " + name);
    }
  }

  ChatRequest chat;
  const json messages = Get(request, "messages");
  if (!messages.is_array() || messages.empty()) throw std::invalid_argument("messages must be a list with at least one");
  std::ranges::transform(messages, std::back_inserter(chat.messages), ReadMessage);
  chat.max_tokens = GetCount(request, "max_tokens");
  // The newer name for the same thing.
  if (const auto newer = GetCount(request, "max_completion_tokens")) chat.max_tokens = newer;
  chat.stream = GetFlag(request, "stream");
  if (const json options = Get(request, "stream_options"); !options.is_null()) {
    if (!options.is_object()) throw std::invalid_argument("stream_options must be an object");
    try {
      chat.include_usage = GetFlag(options, "include_usage");
    } catch (const std::invalid_argument& problem) {
      throw std::invalid_argument(std::string("in stream_options, ") + problem.what());
    }
  }
  return chat;
}

ChatFormat::ChatFormat(const Tokenizer& tokenizer)
    : tokenizer_(tokenizer),
      start_(tokenizer.Special("<|im_start|>")),
      end_(tokenizer.Special("<|im_end|>")),
      end_of_text_(tokenizer.Special("<|endoftext|>")) {}

std::vector<int> ChatFormat::Prompt(std::span<const Message> messages) const {
  std::vector<int> prompt;
  const auto add = [&](const std::string& text) {
    const std::vector<int> tokens = tokenizer_.Encode(text);
    prompt.insert(prompt.end(), tokens.begin(), tokens.end());
  };
  const auto add_message = [&](const Message& message) {
    prompt.push_back(start_);
    add(message.role + "\n" + message.content);
    prompt.push_back(end_);
    add("\n");
  };
  // The model was trained to see this one if there is no other.
  if (messages.empty() || messages.front().role != "system") {
    add_message({"system", "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."});
  }
  std::ranges::for_each(messages, add_message);
  prompt.push_back(start_);
  add("assistant\n");
  return prompt;
}

}  // namespace llm
