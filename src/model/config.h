#pragma once

#include <cstddef>
#include <string_view>

namespace llm {

struct ModelConfig {
  std::size_t vocab_size;
  std::size_t hidden_size;
  std::size_t intermediate_size;
  std::size_t layers;
  std::size_t heads;
  std::size_t kv_heads;
  std::size_t head_size;
  float norm_epsilon;
  double rope_theta;
  std::size_t max_tokens;  // The longest sequence the model was made for.

  // Values each layer caches for one token: this many for its keys, and as many for its values.
  std::size_t kv_size() const { return kv_heads * head_size; }
};

// Reads the text of a Qwen2 config.json. Throws std::runtime_error if something is missing, makes
// no sense or isn't known here, because ignoring a setting could silently change the answers.
ModelConfig ParseConfig(std::string_view text);

}  // namespace llm
