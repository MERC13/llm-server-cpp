// Feeds damaged requests to the code that reads them. Any crash or memory error is a bug, and so is a
// request that gets an extra message into the prompt.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>

#include "server/chat.h"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  static const llm::Tokenizer tokenizer = [] {
    std::ifstream file(LLM_TEST_DATA "/tiny/tokenizer.json", std::ios::binary);
    return llm::Tokenizer(std::string{std::istreambuf_iterator<char>(file), {}});
  }();
  static const llm::ChatFormat format(tokenizer);
  static const int start = tokenizer.Special("<|im_start|>");
  try {
    const auto request = llm::ParseChatRequest({reinterpret_cast<const char*>(data), size});
    const auto prompt = format.Prompt(request.messages);
    // One for each message, one for the answer, and one if the default system message was added.
    const bool added = request.messages.front().role != "system";
    if (std::ranges::count(prompt, start) != std::ssize(request.messages) + 1 + (added ? 1 : 0)) std::abort();
  } catch (const std::invalid_argument&) {
    // A clear error is the right answer for a damaged request.
  }
  return 0;
}
