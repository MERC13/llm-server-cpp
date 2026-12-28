#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <span>
#include <vector>

#include "kernels/kernels.h"
#include "kernels/workers.h"
#include "model/config.h"
#include "model/kv_cache.h"

namespace llm {

constexpr std::size_t kDefaultBlock = 48;

// How to run the math. None of this changes the answer, except that the kernels round differently.
struct Compute {
  Workers& workers;
  Kernel kernel = BestKernel();
  // How many tokens of a prompt go through the model together. Every token needs every weight, so a
  // block shares the slow trip to memory. Larger blocks stop fitting in the processor's caches.
  std::size_t block = kDefaultBlock;
  // Called before each block. It can throw to break off long work.
  std::function<void()> before_block = [] {};
};

// A Qwen2 model with its weights as 32-bit floats. Nothing changes after loading, so any number of
// threads can use one model at the same time, each with its own cache and workers.
class Model {
 public:
  // Loads config.json and model.safetensors. Throws std::runtime_error if either is unusable.
  static Model Load(const std::filesystem::path& folder);

  // Calls `done_with` for each part of the file once it's no longer needed.
  Model(const ModelConfig& config, std::span<const std::byte> weight_file,
        const std::function<void(std::span<const std::byte>)>& done_with = {});
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  const ModelConfig& config() const { return config_; }

  // Adds tokens to the sequence in `cache`. Returns a score for every token that could be next.
  std::vector<float> Forward(std::span<const int> tokens, KvCache& cache, const Compute& compute) const;

 private:
  struct Layer {
    std::span<const float> attention_norm, q, q_bias, k, k_bias, v, v_bias, attention_out;
    std::span<const float> mlp_norm, gate, up, mlp_out;
  };
  struct Rotation {
    std::vector<float> cos, sin;
  };
  // Space for one block's intermediate results, kept because allocating it for every layer is slow.
  struct Scratch {
    std::vector<float> normed, change, queries, mixed, gate, up;
  };

  // These work on a block of tokens. The last two read scratch.normed and write scratch.change, which
  // have hidden_size values for each token.
  std::vector<float> RunLayers(std::span<const int> tokens, std::size_t position, KvCache& cache,
                               const Compute& compute, Scratch& scratch) const;
  void Attention(std::size_t layer, std::size_t position, std::span<const Rotation> rotations,
                 KvCache& cache, const Compute& compute, Scratch& scratch) const;
  void Mlp(const Layer& layer, const Compute& compute, Scratch& scratch) const;
  Rotation RotationAt(std::size_t position) const;

  ModelConfig config_;
  // Owns every weight, one list per tensor. All the spans here point into these lists, so a copy's
  // spans would point into the original.
  std::vector<std::vector<float>> weights_;
  std::span<const float> embeddings_, final_norm_;
  std::vector<Layer> layers_;
};

// Continues the prompt by up to `count` tokens, always taking the one with the highest score. Calls
// `on_token` for each as soon as it's known, with the scores it was picked from, and ends early if that
// returns false.
void Generate(const Model& model, std::span<const int> prompt, std::size_t count, const Compute& compute,
              const std::function<bool(int token, std::span<const float> scores)>& on_token);

}  // namespace llm
