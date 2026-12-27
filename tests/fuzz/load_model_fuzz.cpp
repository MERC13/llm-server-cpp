// Feeds damaged weight files to the model loader. Any crash or memory error is a bug.

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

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
    return tiny;
  }();
  try {
    const llm::Model model(config, std::as_bytes(std::span(data, size)));
    llm::KvCache cache(config, 1);
    model.Forward(1, cache);
  } catch (const std::runtime_error&) {
    // A clear error is the right answer for a damaged file.
  }
  return 0;
}
