// Feeds damaged weight files and configs to the loader. Any crash or memory error is a bug.

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "model/model.h"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  static const llm::ModelConfig config = [] {
    llm::ModelConfig tiny;
    tiny.vocab_size = 41;
    tiny.hidden_size = 24;
    tiny.intermediate_size = 40;
    tiny.layers = 2;
    tiny.heads = 6;
    tiny.kv_heads = 2;
    tiny.head_size = 4;
    tiny.norm_epsilon = 0.05f;
    tiny.rope_theta = 100.0;
    tiny.max_tokens = 64;
    return tiny;
  }();
  try {
    const llm::Model model(config, std::as_bytes(std::span(data, size)));
    static llm::Workers workers(1);
    llm::Generate(model, std::vector<int>{1}, 1, {.workers = workers}, [](int, std::span<const float>) { return true; });
  } catch (const std::runtime_error&) {
    // A clear error is the right answer for a damaged file.
  }
  try {
    llm::ParseConfig(std::string_view(reinterpret_cast<const char*>(data), size));
  } catch (const std::runtime_error&) {
  }
  return 0;
}
