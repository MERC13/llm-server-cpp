#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <variant>
#include <vector>

#include "kernels/kernels.h"
#include "kernels/rounded.h"
#include "kernels/workers.h"
#include "model/config.h"
#include "model/kv_cache.h"

namespace llm {

constexpr std::size_t kDefaultBlock = 96;

// How to run the math. None of this changes the answer.
struct Compute {
  Workers& workers;
  Kernel kernel = BestKernel();
  // How many tokens of a prompt go through the model together. Every token needs every weight, so a
  // block shares the slow trip to memory. Larger blocks stop fitting in the processor's caches.
  std::size_t block = kDefaultBlock;
};

// How the matrices are stored, which is almost all of the weights. The rest always has 32 bits. With 8 bits, the
// answers are slightly different, but every token reads 3.5 times less memory. With 4, it's 5 times less, and the
// answers are clearly worse, although the table of words keeps 8 bits.
enum class WeightBits : std::uint8_t { k32, k8, k4 };

// The next few tokens of one sequence.
struct Piece {
  std::span<const int> tokens;
  KvCache* cache;  // Belongs to the sequence.
  bool wants_scores;  // Computing them takes a quarter of the weights, so skip it if there's more to read.
};

// A Qwen2 model. Nothing changes after loading, so any number of threads can use one model at the same time,
// each with its own cache and workers.
class Model {
 public:
  // Loads config.json and model.safetensors. Throws std::runtime_error if either is unusable.
  static Model Load(const std::filesystem::path& folder, WeightBits bits = WeightBits::k32);

  // Calls `done_with` for each part of the file once it's no longer needed.
  Model(const ModelConfig& config, std::span<const std::byte> weight_file, WeightBits bits = WeightBits::k32,
        const std::function<void(std::span<const std::byte>)>& done_with = {});
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  const ModelConfig& config() const { return config_; }

  // Returns a cache for a sequence of up to `capacity` tokens. It has 16 bits if the weights are rounded, because that
  // changes the answers much more. Otherwise it has 32, so that they stay as exact as they can be.
  KvCache NewCache(std::size_t capacity) const {
    return {config_, capacity, std::holds_alternative<Floats>(embeddings_) ? CacheBits::k32 : CacheBits::k16};
  }

  // Throws std::invalid_argument unless there are tokens and the vocabulary has all of them.
  void CheckTokens(std::span<const int> tokens) const;

  // Adds tokens to the sequence in `cache`, block by block. Returns a score for every token that could
  // be next.
  std::vector<float> Forward(std::span<const int> tokens, KvCache& cache, const Compute& compute) const;
  // Adds tokens to several sequences in one pass, so they share the trip to memory. None affects another
  // one's scores. Fills `scores` with those of the pieces that want them, one piece after another. Using
  // the same list again saves time, because new memory for 16 pieces takes about 5% of a pass.
  void Forward(std::span<const Piece> pieces, const Compute& compute, std::vector<float>& scores) const;

 private:
  using Matrix = std::variant<Floats, EightBitMatrix, FourBitMatrix>;
  struct Layer {
    Floats attention_norm;
    Matrix q;
    Floats q_bias;
    Matrix k;
    Floats k_bias;
    Matrix v;
    Floats v_bias;
    Matrix attention_out;
    Floats mlp_norm;
    Matrix gate, up, mlp_out;
  };
  struct Rotation {
    std::vector<float> cos, sin;
  };
  // Where a token of a block belongs.
  struct Place {
    KvCache* cache;
    std::size_t position;
    Rotation rotation;
  };
  // Space for one block's intermediate results, kept because allocating it for every layer is slow.
  struct Scratch {
    Floats normed, change, queries, keys, values, mixed, gate, up;
    EightBitInputs rounded;
  };
  // One list of `columns` values after another.
  struct FloatInputs {
    std::span<const float> values;
    std::size_t columns;
  };
  // What to multiply with matrices, in the same format as those.
  using Inputs = std::variant<FloatInputs, const EightBitInputs*>;

  void Embed(int token, std::span<float> out) const;
  // Rounds the values if the matrices need that. The result is good until the next call.
  Inputs Prepare(const Compute& compute, std::span<const float> values, std::size_t columns, EightBitInputs& rounded) const;
  // Multiplies on all threads.
  static void Multiply(const Compute& compute, const Matrix& matrix, const Inputs& inputs, std::span<float> outputs);
  // Runs all layers on a block of tokens, given as their embeddings in `x`, which it changes in place.
  void RunLayers(std::span<float> x, std::span<const Place> places, const Compute& compute) const;
  // These read scratch.normed and write scratch.change, which have hidden_size values for each token.
  void Attention(std::size_t layer, std::span<const Place> places, const Compute& compute, Scratch& scratch) const;
  void Mlp(const Layer& layer, const Compute& compute, Scratch& scratch) const;
  Rotation RotationAt(std::size_t position) const;

  ModelConfig config_;
  Matrix embeddings_;
  Floats final_norm_;
  std::vector<Layer> layers_;
};

// Throws std::invalid_argument unless the model can add `count` tokens to a prompt of this length.
void CheckLength(const ModelConfig& config, std::size_t prompt, std::size_t count);

// Returns the token with the highest score. Throws std::runtime_error if any score isn't a finite number.
int Likeliest(std::span<const float> scores);

// Continues the prompt by up to `count` tokens, always taking the one with the highest score. Calls
// `on_token` for each as soon as it's known, with the scores it was picked from, and ends early if that
// returns false.
void Generate(const Model& model, std::span<const int> prompt, std::size_t count, const Compute& compute,
              const std::function<bool(int token, std::span<const float> scores)>& on_token);

// Returns the natural logarithm of the probability that the model gives each token of each text, except for the
// first ones. All texts go through the model side by side, one token of each at a time, so all need memory at once.
std::vector<std::vector<double>> LogLikelihoods(const Model& model, const std::vector<std::vector<int>>& texts, const Compute& compute);

}  // namespace llm
