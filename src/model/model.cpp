#include "model/model.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>

#include "model/mapped_file.h"
#include "model/safetensors.h"

namespace llm {
namespace {

void Add(std::span<const float> x, std::span<float> total) {
  for (std::size_t i = 0; i < x.size(); ++i) total[i] += x[i];
}

// Adds `x` to each row of `rows`.
void AddToEach(std::span<const float> x, std::span<float> rows) {
  for (; !rows.empty(); rows = rows.subspan(x.size())) Add(x, rows.first(x.size()));
}

void MultiplyOnAllThreads(const Compute& compute, const Product& product) {
  compute.workers.ForEach(product.matrix.size() / product.columns, [&](std::size_t first, std::size_t last) {
    Multiply(compute.kernel, product, first, last);
  });
}

// Catches damage that leaves the file's structure intact, such as a download that was never finished
// and is zeros from some point on. It can't catch changes that leave plausible numbers.
void CheckValues(const std::string& name, std::span<const float> weights) {
  if (!std::ranges::all_of(weights, [](float x) { return std::isfinite(x); })) {
    throw std::runtime_error(name + " has values that are not finite numbers");
  }
  if (std::ranges::all_of(weights, [](float x) { return x == 0.0f; })) {
    throw std::runtime_error(name + " is all zeros");
  }
}

}  // namespace

Model Model::Load(const std::filesystem::path& folder) {
  const MappedFile config(folder / "config.json");
  const MappedFile weights(folder / "model.safetensors");
  const std::string_view text(reinterpret_cast<const char*>(config.bytes().data()), config.bytes().size());
  // Without this, the whole file would be in memory next to the floats made from it.
  return {ParseConfig(text), weights.bytes(), [&](std::span<const std::byte> part) { weights.Forget(part); }};
}

Model::Model(const ModelConfig& config, std::span<const std::byte> weight_file,
             const std::function<void(std::span<const std::byte>)>& done_with)
    : config_(config) {
  const std::map<std::string, FileTensor> tensors = ParseSafetensors(weight_file);
  const auto take = [&](const std::string& name, const std::vector<std::size_t>& shape) {
    const auto found = tensors.find(name);
    if (found == tensors.end()) throw std::runtime_error("the weight file has no " + name);
    const FileTensor& tensor = found->second;
    if (tensor.shape != shape) throw std::runtime_error(name + " does not have the shape config.json needs");
    std::vector<float>& weights = weights_.emplace_back(tensor.bytes.size() / 2);
    WidenBf16(tensor.bytes, weights);
    CheckValues(name, weights);
    if (done_with) done_with(tensor.bytes);
    return std::span<const float>(weights);
  };

  const std::size_t hidden = config.hidden_size, kv = config.kv_size(), mlp = config.intermediate_size;
  embeddings_ = take("model.embed_tokens.weight", {config.vocab_size, hidden});
  final_norm_ = take("model.norm.weight", {hidden});
  for (std::size_t n = 0; n < config.layers; ++n) {
    const std::string layer = "model.layers." + std::to_string(n) + ".";
    layers_.push_back({
        .attention_norm = take(layer + "input_layernorm.weight", {hidden}),
        .q = take(layer + "self_attn.q_proj.weight", {hidden, hidden}),
        .q_bias = take(layer + "self_attn.q_proj.bias", {hidden}),
        .k = take(layer + "self_attn.k_proj.weight", {kv, hidden}),
        .k_bias = take(layer + "self_attn.k_proj.bias", {kv}),
        .v = take(layer + "self_attn.v_proj.weight", {kv, hidden}),
        .v_bias = take(layer + "self_attn.v_proj.bias", {kv}),
        .attention_out = take(layer + "self_attn.o_proj.weight", {hidden, hidden}),
        .mlp_norm = take(layer + "post_attention_layernorm.weight", {hidden}),
        .gate = take(layer + "mlp.gate_proj.weight", {mlp, hidden}),
        .up = take(layer + "mlp.up_proj.weight", {mlp, hidden}),
        .mlp_out = take(layer + "mlp.down_proj.weight", {hidden, mlp}),
    });
  }
  if (weights_.size() != tensors.size()) throw std::runtime_error("the weight file has tensors this model does not use");
}

std::vector<float> Model::Forward(std::span<const int> tokens, KvCache& cache, const Compute& compute) const {
  if (tokens.empty()) throw std::invalid_argument("there are no tokens to add");
  if (compute.block == 0) throw std::invalid_argument("a block needs at least one token, not 0");
  for (const int token : tokens) {
    if (token < 0 || static_cast<std::size_t>(token) >= config_.vocab_size) {
      throw std::invalid_argument("token " + std::to_string(token) + " is not in the vocabulary");
    }
  }
  std::size_t position = cache.Append(tokens.size());
  std::vector<float> x;
  Scratch scratch;
  while (!tokens.empty()) {
    compute.before_block();
    const std::span<const int> block = tokens.first(std::min(compute.block, tokens.size()));
    x = RunLayers(block, position, cache, compute, scratch);
    position += block.size();
    tokens = tokens.subspan(block.size());
  }

  // Only the last token's scores are needed.
  std::vector<float> normed(config_.hidden_size), logits(config_.vocab_size);
  RmsNorm(final_norm_, config_.norm_epsilon, std::span(x).last(config_.hidden_size), normed);
  // This model reuses its embeddings as the output layer.
  MultiplyOnAllThreads(
      compute, {.matrix = embeddings_, .inputs = normed, .outputs = logits, .columns = config_.hidden_size});
  return logits;
}

std::vector<float> Model::RunLayers(std::span<const int> tokens, std::size_t position, KvCache& cache,
                                    const Compute& compute, Scratch& scratch) const {
  const std::size_t hidden = config_.hidden_size;
  std::vector<Rotation> rotations;
  std::vector<float> x;
  for (const int token : tokens) {
    rotations.push_back(RotationAt(position + rotations.size()));
    const auto embedding = embeddings_.subspan(static_cast<std::size_t>(token) * hidden, hidden);
    x.insert(x.end(), embedding.begin(), embedding.end());
  }
  scratch.normed.resize(x.size());
  scratch.change.resize(x.size());
  const auto norm = [&](std::span<const float> weight) {
    for (std::size_t i = 0; i < x.size(); i += hidden) {
      RmsNorm(weight, config_.norm_epsilon, std::span(x).subspan(i, hidden),
              std::span(scratch.normed).subspan(i, hidden));
    }
  };

  for (std::size_t n = 0; n < layers_.size(); ++n) {
    norm(layers_[n].attention_norm);
    Attention(n, position, rotations, cache, compute, scratch);
    Add(scratch.change, x);
    norm(layers_[n].mlp_norm);
    Mlp(layers_[n], compute, scratch);
    Add(scratch.change, x);
  }
  return x;
}

// Rotary position embedding: each pair of values in a query or key is rotated by an angle that
// grows with its position, so their dot product depends on how far apart two tokens are.
Model::Rotation Model::RotationAt(std::size_t position) const {
  const std::size_t pairs = config_.head_size / 2;
  Rotation rotation{std::vector<float>(pairs), std::vector<float>(pairs)};
  for (std::size_t i = 0; i < pairs; ++i) {
    const double fraction = static_cast<double>(i) / static_cast<double>(pairs);
    const double angle = static_cast<double>(position) / std::pow(config_.rope_theta, fraction);
    rotation.cos[i] = static_cast<float>(std::cos(angle));
    rotation.sin[i] = static_cast<float>(std::sin(angle));
  }
  return rotation;
}

void Model::Attention(std::size_t layer, std::size_t position, std::span<const Rotation> rotations,
                      KvCache& cache, const Compute& compute, Scratch& scratch) const {
  const Layer& weights = layers_[layer];
  const std::size_t hidden = config_.hidden_size, size = config_.head_size, tokens = rotations.size();
  const auto project = [&](std::span<const float> matrix, std::span<const float> bias, std::span<float> y) {
    MultiplyOnAllThreads(compute, {.matrix = matrix, .inputs = scratch.normed, .outputs = y, .columns = hidden});
    AddToEach(bias, y);
  };
  const auto rotate = [&](std::span<float> heads) {
    const std::size_t per_token = heads.size() / tokens, pairs = size / 2;
    for (std::size_t start = 0; start < heads.size(); start += size) {
      const Rotation& rotation = rotations[start / per_token];
      float* head = &heads[start];
      for (std::size_t i = 0; i < pairs; ++i) {
        const float a = head[i], b = head[i + pairs];
        head[i] = a * rotation.cos[i] - b * rotation.sin[i];
        head[i + pairs] = b * rotation.cos[i] + a * rotation.sin[i];
      }
    }
  };

  std::vector<float>& queries = scratch.queries;
  queries.resize(tokens * hidden);
  project(weights.q, weights.q_bias, queries);
  project(weights.k, weights.k_bias, cache.Keys(layer, position, tokens));
  project(weights.v, weights.v_bias, cache.Values(layer, position, tokens));
  rotate(queries);
  rotate(cache.Keys(layer, position, tokens));

  // Several query heads share each key and value head.
  const std::size_t sharing = config_.heads / config_.kv_heads, kv_size = config_.kv_size();
  const float scale = 1.0f / std::sqrt(static_cast<float>(size));
  const std::span<const float> keys = cache.Keys(layer, 0, position + tokens);
  const std::span<const float> values = cache.Values(layer, 0, position + tokens);
  std::vector<float>& mixed = scratch.mixed;
  mixed.assign(tokens * hidden, 0.0f);
  compute.workers.ForEach(tokens * config_.heads, [&](std::size_t first, std::size_t last) {
    std::vector<float> scores;
    for (std::size_t item = first; item < last; ++item) {
      const std::size_t token = item / config_.heads, kv_start = item % config_.heads / sharing * size;
      // A token sees itself and the tokens before it, but not the later ones in its block.
      scores.resize(position + token + 1);
      const std::span<const float> query = std::span(queries).subspan(item * size, size);
      Multiply(compute.kernel,
               {.matrix = keys.subspan(kv_start), .inputs = query, .outputs = scores, .columns = size, .row_step = kv_size},
               0, scores.size());
      for (float& score : scores) score *= scale;
      Softmax(scores);
      for (std::size_t p = 0; p < scores.size(); ++p) {
        const float* value = &values[p * kv_size + kv_start];
        for (std::size_t i = 0; i < size; ++i) mixed[item * size + i] += scores[p] * value[i];
      }
    }
  });
  MultiplyOnAllThreads(compute,
                       {.matrix = weights.attention_out, .inputs = mixed, .outputs = scratch.change, .columns = hidden});
}

void Model::Mlp(const Layer& layer, const Compute& compute, Scratch& scratch) const {
  const std::size_t hidden = config_.hidden_size, size = config_.intermediate_size;
  const std::span<const float> x = scratch.normed;
  std::vector<float>&gate = scratch.gate, &up = scratch.up;
  gate.resize(x.size() / hidden * size);
  up.resize(gate.size());
  MultiplyOnAllThreads(compute, {.matrix = layer.gate, .inputs = x, .outputs = gate, .columns = hidden});
  MultiplyOnAllThreads(compute, {.matrix = layer.up, .inputs = x, .outputs = up, .columns = hidden});
  // The SiLU function, x / (1 + e^-x), decides how much of each value passes.
  compute.workers.ForEach(up.size(), [&](std::size_t first, std::size_t last) {
    for (std::size_t i = first; i < last; ++i) up[i] *= gate[i] / (1.0f + std::exp(-gate[i]));
  });
  MultiplyOnAllThreads(compute, {.matrix = layer.mlp_out, .inputs = up, .outputs = scratch.change, .columns = size});
}

void Generate(const Model& model, std::span<const int> prompt, std::size_t count, const Compute& compute,
              const std::function<bool(int token, std::span<const float> scores)>& on_token) {
  const std::size_t limit = model.config().max_tokens;
  if (count == 0) throw std::invalid_argument("0 tokens to generate leaves nothing to do");
  if (count > limit - std::min(prompt.size(), limit)) {
    throw std::invalid_argument("the prompt and answer together can have at most " + std::to_string(limit) + " tokens");
  }
  KvCache cache(model.config(), prompt.size() + count);
  int token{};
  std::span<const int> next = prompt;
  for (std::size_t n = 0; n < count; ++n) {
    const std::vector<float> scores = model.Forward(next, cache, compute);
    const auto best = std::max_element(scores.begin(), scores.end());
    if (!std::isfinite(*best)) throw std::runtime_error("the model's scores are not finite numbers");
    token = static_cast<int>(best - scores.begin());
    if (!on_token(token, scores)) return;
    next = std::span(&token, 1);
  }
}

}  // namespace llm
