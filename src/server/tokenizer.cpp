#include "server/tokenizer.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

// The functions in tokenizer/src/lib.rs. They hand over results and error messages by calling `receive`.
extern "C" {
using Receive = void (*)(void* context, const void* data, std::size_t bytes);
LlmTokenizer* llm_tokenizer_load(const char* json, std::size_t size, Receive receive, void* context);
void llm_tokenizer_free(LlmTokenizer* tokenizer);
bool llm_tokenizer_encode(const LlmTokenizer* tokenizer, const char* text, std::size_t size, Receive receive,
                          void* context);
bool llm_tokenizer_decode(const LlmTokenizer* tokenizer, const std::uint32_t* ids, std::size_t count, Receive receive,
                          void* context);
std::int64_t llm_tokenizer_id(const LlmTokenizer* tokenizer, const char* token, std::size_t size);
std::int64_t llm_tokenizer_size(const LlmTokenizer* tokenizer);
}

namespace llm {
namespace {

// Copies what it's given into the std::string that `context` points to.
void Store(void* context, const void* data, std::size_t bytes) noexcept {
  static_cast<std::string*>(context)->assign(static_cast<const char*>(data), bytes);
}

// Calls one of the functions above and returns what it hands over, or throws if that's an error message.
template <typename Function, typename Input>
std::string Call(Function function, const LlmTokenizer* tokenizer, const Input* input, std::size_t size) {
  std::string result;
  if (!function(tokenizer, input, size, Store, &result)) {
    throw std::invalid_argument("the tokenizer cannot handle this: " + result);
  }
  return result;
}

}  // namespace

void Tokenizer::Free::operator()(LlmTokenizer* tokenizer) const { llm_tokenizer_free(tokenizer); }

Tokenizer::Tokenizer(std::string_view json) {
  std::string problem;
  tokenizer_.reset(llm_tokenizer_load(json.data(), json.size(), Store, &problem));
  if (!tokenizer_) throw std::runtime_error("cannot use the tokenizer file: " + problem);
}

std::vector<int> Tokenizer::Encode(std::string_view text) const {
  const std::string result = Call(llm_tokenizer_encode, tokenizer_.get(), text.data(), text.size());
  // Token numbers are far below the point where the two types differ.
  std::vector<int> tokens(result.size() / sizeof(int));
  std::ranges::copy(std::as_bytes(std::span(result)), std::as_writable_bytes(std::span(tokens)).begin());
  return tokens;
}

std::string Tokenizer::Decode(std::span<const int> tokens) const {
  const std::vector<std::uint32_t> ids(tokens.begin(), tokens.end());
  return Call(llm_tokenizer_decode, tokenizer_.get(), ids.data(), ids.size());
}

int Tokenizer::Special(std::string_view token) const {
  const std::int64_t id = llm_tokenizer_id(tokenizer_.get(), token.data(), token.size());
  if (id < 0) throw std::runtime_error("the tokenizer has no token " + std::string(token));
  return static_cast<int>(id);
}

std::size_t Tokenizer::size() const { return static_cast<std::size_t>(llm_tokenizer_size(tokenizer_.get())); }

std::string TextStream::Add(int token) {
  waiting_.push_back(token);
  std::string text = tokenizer_.Decode(waiting_);
  if (text.ends_with("\uFFFD")) return "";  // The rest of the character may still come.
  waiting_.clear();
  return text;
}

std::string TextStream::Finish() {
  std::string text = tokenizer_.Decode(waiting_);
  waiting_.clear();
  return text;
}

}  // namespace llm
