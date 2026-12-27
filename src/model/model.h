#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

#include "model/config.h"
#include "model/kv_cache.h"

namespace llm {

// A Qwen2 model with its weights as 32-bit floats. Nothing changes after loading, so any number of
// threads can use one model at the same time, each with its own cache.
class Model {
 public:
  // Loads config.json and model.safetensors. Throws std::runtime_error if either is unusable.
  static Model Load(const std::filesystem::path& folder);

  Model(const ModelConfig& config, std::span<const std::byte> weight_file);

  const ModelConfig& config() const { return config_; }

  // Adds one token to the sequence in `cache`. Returns a score for every token that could be next.
  std::vector<float> Forward(int token, KvCache& cache) const;

 private:
  struct Layer {
    std::span<const float> attention_norm, q, q_bias, k, k_bias, v, v_bias, attention_out;
    std::span<const float> mlp_norm, gate, up, mlp_out;
  };
  struct Rotation {
    std::vector<float> cos, sin;
  };

  Rotation RotationAt(std::size_t position) const;
  void Attention(std::size_t layer, std::size_t position, const Rotation& rotation, std::span<const float> x,
                 std::span<float> out, KvCache& cache) const;
  void Mlp(const Layer& layer, std::span<const float> x, std::span<float> out) const;

  ModelConfig config_;
  // Owns every weight. All the spans here point into it, so a Model can be moved but not copied.
  std::unique_ptr<float[]> weights_;
  std::span<const float> embeddings_, final_norm_;
  std::vector<Layer> layers_;
};

struct Generation {
  std::vector<int> tokens;
  std::vector<float> logits;  // The scores each token was picked from, one row per token.
};

// Continues the prompt by `count` tokens, always taking the one with the highest score.
Generation Generate(const Model& model, std::span<const int> prompt, std::size_t count);

}  // namespace llm
