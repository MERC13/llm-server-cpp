// Feeds damaged weight files and configs to the loader. Any crash or memory error is a bug.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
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
    const auto file = std::as_bytes(std::span(data, size));
    const auto done_with = [&](std::span<const std::byte> part) {
      if (std::to_address(part.begin()) < std::to_address(file.begin()) ||
          std::to_address(part.end()) > std::to_address(file.end())) {
        std::abort();  // The real program would give back memory that isn't part of the file.
      }
    };
    static llm::Workers workers(1);
    // The last byte of the weights picks the format, so the fuzzer can reach all of them.
    constexpr std::array kFormats = {llm::WeightBits::k32, llm::WeightBits::k8, llm::WeightBits::k4};
    const llm::WeightBits bits = kFormats[size == 0 ? 0 : data[size - 1] % kFormats.size()];
    const llm::Model model(config, file, bits, done_with);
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
