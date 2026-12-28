#pragma once

#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

struct LlmTokenizer;  // Belongs to the Rust library in tokenizer/.

namespace llm {

// Turns text into the model's tokens and back, with Hugging Face's own library. Any number of threads
// can use it at the same time.
class Tokenizer {
 public:
  // Takes the contents of a tokenizer.json. Throws std::runtime_error if they are unusable.
  explicit Tokenizer(std::string_view json);

  // Throws std::invalid_argument if the text is not UTF-8. Something like "<|im_end|>" in the text is
  // encoded as ordinary characters, never as the special token.
  std::vector<int> Encode(std::string_view text) const;
  // Leaves out special tokens. Broken characters become U+FFFD.
  std::string Decode(std::span<const int> tokens) const;

  int Special(std::string_view token) const;  // Throws std::runtime_error if there is no such token.
  std::size_t size() const;                   // The highest token plus one.

 private:
  struct Free {
    void operator()(LlmTokenizer* tokenizer) const;
  };
  std::unique_ptr<LlmTokenizer, Free> tokenizer_;
};

// Decodes an answer token by token. A character can consist of several tokens, so text that ends in a
// broken character waits for more. All the pieces together are what Decode would return.
class TextStream {
 public:
  explicit TextStream(const Tokenizer& tokenizer) : tokenizer_(tokenizer) {}
  std::string Add(int token);
  std::string Finish();  // Returns whatever was still waiting.

 private:
  const Tokenizer& tokenizer_;
  std::vector<int> waiting_;
};

}  // namespace llm
