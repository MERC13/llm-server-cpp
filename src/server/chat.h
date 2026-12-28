#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "server/tokenizer.h"

namespace llm {

struct Message {
  std::string role, content;
};

struct ChatRequest {
  std::vector<Message> messages;
  std::optional<std::size_t> max_tokens;
  bool stream{};
  bool include_usage{};  // Whether a stream ends with the token counts.
};

// Reads the body of a request in OpenAI's format. Throws std::invalid_argument, with a message for the
// client, if it's malformed or asks for something that would change the answer and isn't supported.
ChatRequest ParseChatRequest(std::string_view body);

// Reads {"content": text} and returns the text. Throws std::invalid_argument if it's anything else.
std::string ParseTokenizeRequest(std::string_view body);

// Qwen2.5's chat format, which marks where each message starts and ends with special tokens.
class ChatFormat {
 public:
  explicit ChatFormat(const Tokenizer& tokenizer);
  // Returns the conversation, followed by the start of the model's answer.
  std::vector<int> Prompt(std::span<const Message> messages) const;
  bool EndsAnswer(int token) const { return token == end_ || token == end_of_text_; }

 private:
  const Tokenizer& tokenizer_;
  int start_, end_, end_of_text_;
};

}  // namespace llm
