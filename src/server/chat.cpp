#include "server/chat.h"

#include <algorithm>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <utility>

namespace llm {
namespace {

using nlohmann::json;

// Real requests need far fewer levels. Copying a value with very many would overflow the stack.
constexpr std::size_t kMostLevels = 100;

// Options that make no difference, because this server always takes the likeliest token.
const std::set<std::string> kHarmless = {
    "model",         "seed",  "top_p",    "top_k",        "min_p",
    "user",          "store", "metadata", "service_tier", "parallel_tool_calls",
    "safety_identifier", "prompt_cache_key"};

// Options that would change the answer, with the values that ask for what this server does anyway.
const std::map<std::string, std::vector<json>> kNeutral = {
    {"temperature", {json(0)}},
    {"n", {json(1)}},
    {"stop", {json::array()}},
    {"tools", {json::array()}},
    {"functions", {json::array()}},
    {"tool_choice", {json("auto"), json("none")}},  // The same without tools.
    {"logprobs", {json(false)}},
    {"top_logprobs", {json(0)}},
    {"response_format", {json{{"type", "text"}}}},
    {"modalities", {json::array({"text"})}},
    {"presence_penalty", {json(0)}},
    {"frequency_penalty", {json(0)}},
    {"repetition_penalty", {json(1)}},
    {"logit_bias", {json::object()}},
    {"min_tokens", {json(0)}},
    {"ignore_eos", {json(false)}},
};

const std::set<std::string> kSupported = {"messages", "max_tokens", "max_completion_tokens", "stream",
                                          "stream_options"};

// Only counts right if the body is JSON. The parser finds out if it isn't, and copes with any depth.
void CheckNesting(std::string_view body) {
  std::size_t level = 0;
  bool in_text = false;
  for (std::size_t i = 0; i < body.size(); ++i) {
    const char c = body[i];
    if (c == '\\') {
      ++i;  // Skips what comes after it, which could be a quote. JSON only has these in text.
    } else if (c == '"') {
      in_text = !in_text;
    } else if (!in_text && (c == '[' || c == '{')) {
      if (++level > kMostLevels) throw std::invalid_argument("the request is nested too deeply");
    } else if (!in_text && (c == ']' || c == '}')) {
      --level;
    }
  }
}

json ReadJson(std::string_view body) {
  CheckNesting(body);
  json request = json::parse(body, nullptr, false);
  if (!request.is_object()) throw std::invalid_argument("the request must be a JSON object");
  return request;
}

// Ignoring an option that would change the answer would give the client something it didn't ask for,
// so any option that isn't known to be harmless is an error.
void CheckOptions(const json& request) {
  for (const auto& [name, value] : request.items()) {
    if (value.is_null() || kSupported.contains(name) || kHarmless.contains(name)) continue;
    const auto neutral = kNeutral.find(name);
    if (neutral == kNeutral.end()) throw std::invalid_argument("this server does not support " + name);
    if (std::ranges::find(neutral->second, value) == neutral->second.end()) {
      throw std::invalid_argument("this server only supports " + neutral->second.front().dump() + " for " + name);
    }
  }
}

// Throws if the object has a part that isn't one of `names`, unless it's null or an empty list.
void AllowOnly(const std::set<std::string>& names, const json& object, const std::string& what) {
  for (const auto& [name, value] : object.items()) {
    if (!names.contains(name) && !value.empty()) {
      throw std::invalid_argument(std::string("this server does not support ").append(what + " with ").append(name));
    }
  }
}

// Returns the value called `name`, or null if there is none.
const json& Get(const json& object, const char* name) {
  static const json null;
  const auto found = object.find(name);
  return found == object.end() ? null : *found;
}

bool GetFlag(const json& object, const char* name) {
  const json& value = Get(object, name);
  if (value.is_null()) return false;
  if (!value.is_boolean()) throw std::invalid_argument(std::string(name) + " must be true or false");
  return value.get<bool>();
}

std::optional<std::size_t> GetCount(const json& object, const char* name) {
  const json& value = Get(object, name);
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
    if (Get(part, "type") != "text" || !Get(part, "text").is_string()) {
      throw std::invalid_argument("messages can only have parts of the type 'text'");
    }
    AllowOnly({"type", "text"}, part, "text parts");
    text += part["text"].get<std::string>();
  }
  return text;
}

Message ReadMessage(const json& message) {
  if (!message.is_object()) throw std::invalid_argument("messages must be objects with a role and content");
  const json& role = Get(message, "role");
  if (role != "system" && role != "user" && role != "assistant") {
    throw std::invalid_argument("the role of messages must be system, user or assistant");
  }
  // Qwen's chat format has no place for names, so Hugging Face leaves them out too.
  AllowOnly({"role", "content", "name"}, message, "messages");
  return {role, ReadContent(Get(message, "content"))};
}

}  // namespace

ChatRequest ParseChatRequest(std::string_view body) {
  const json request = ReadJson(body);
  CheckOptions(request);

  ChatRequest chat;
  const json& messages = Get(request, "messages");
  if (!messages.is_array() || messages.empty()) throw std::invalid_argument("messages must be a list with at least one");
  std::ranges::transform(messages, std::back_inserter(chat.messages), ReadMessage);
  chat.max_tokens = GetCount(request, "max_tokens");
  // The newer name for the same thing.
  if (const auto newer = GetCount(request, "max_completion_tokens")) chat.max_tokens = newer;
  chat.stream = GetFlag(request, "stream");
  if (const json& options = Get(request, "stream_options"); !options.is_null()) {
    if (!options.is_object()) throw std::invalid_argument("stream_options must be an object");
    AllowOnly({"include_usage", "include_obfuscation"}, options, "stream_options");
    try {
      chat.include_usage = GetFlag(options, "include_usage");
    } catch (const std::invalid_argument& problem) {
      throw std::invalid_argument(std::string("in stream_options, ") + problem.what());
    }
  }
  return chat;
}

std::string ParseTokenizeRequest(std::string_view body) {
  const json request = ReadJson(body);
  AllowOnly({"content"}, request, "requests");
  const json& content = Get(request, "content");
  if (!content.is_string()) throw std::invalid_argument("the request must have text called 'content'");
  return content;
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
