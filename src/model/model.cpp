#include "model/model.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>

#include "kernels/kernels.h"
#include "model/mapped_file.h"
#include "model/safetensors.h"

namespace llm {
namespace {

void Add(std::span<const float> x, std::span<float> total) {
  for (std::size_t i = 0; i < x.size(); ++i) total[i] += x[i];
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
  return {ParseConfig(text), weights.bytes()};
}

Model::Model(const ModelConfig& config, std::span<const std::byte> weight_file) : config_(config) {
  const std::map<std::string, FileTensor> tensors = ParseSafetensors(weight_file);
  const auto take = [&](const std::string& name, const std::vector<std::size_t>& shape) {
    const auto found = tensors.find(name);
    if (found == tensors.end()) throw std::runtime_error("the weight file has no " + name);
    const FileTensor& tensor = found->second;
    if (tensor.shape != shape) throw std::runtime_error(name + " does not have the shape config.json needs");
    std::vector<float>& weights = weights_.emplace_back(tensor.bytes.size() / 2);
    WidenBf16(tensor.bytes, weights);
    CheckValues(name, weights);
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

std::vector<float> Model::Forward(int token, KvCache& cache) const {
  if (token < 0 || static_cast<std::size_t>(token) >= config_.vocab_size) {
    throw std::invalid_argument("token " + std::to_string(token) + " is not in the vocabulary");
  }
  const std::size_t position = cache.Append();
  const Rotation rotation = RotationAt(position);
  const std::size_t hidden = config_.hidden_size;
  const auto embedding = embeddings_.subspan(static_cast<std::size_t>(token) * hidden, hidden);
  std::vector<float> x(embedding.begin(), embedding.end());
  std::vector<float> normed(hidden), change(hidden);

  for (std::size_t n = 0; n < layers_.size(); ++n) {
    RmsNorm(layers_[n].attention_norm, config_.norm_epsilon, x, normed);
    Attention(n, position, rotation, normed, change, cache);
    Add(change, x);
    RmsNorm(layers_[n].mlp_norm, config_.norm_epsilon, x, normed);
    Mlp(layers_[n], normed, change);
    Add(change, x);
  }

  RmsNorm(final_norm_, config_.norm_epsilon, x, normed);
  std::vector<float> logits(config_.vocab_size);
  MatVec(embeddings_, normed, logits);  // This model reuses its embeddings as the output layer.
  return logits;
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

void Model::Attention(std::size_t layer, std::size_t position, const Rotation& rotation, std::span<const float> x,
                      std::span<float> out, KvCache& cache) const {
  const Layer& weights = layers_[layer];
  const std::size_t size = config_.head_size, pairs = size / 2;
  const auto project = [&](std::span<const float> matrix, std::span<const float> bias, std::span<float> y) {
    MatVec(matrix, x, y);
    Add(bias, y);
  };
  const auto rotate = [&](std::span<float> heads) {
    for (float* head = heads.data(); head != heads.data() + heads.size(); head += size) {
      for (std::size_t i = 0; i < pairs; ++i) {
        const float a = head[i], b = head[i + pairs];
        head[i] = a * rotation.cos[i] - b * rotation.sin[i];
        head[i + pairs] = b * rotation.cos[i] + a * rotation.sin[i];
      }
    }
  };

  std::vector<float> queries(config_.hidden_size);
  project(weights.q, weights.q_bias, queries);
  project(weights.k, weights.k_bias, cache.Key(layer, position));
  project(weights.v, weights.v_bias, cache.Value(layer, position));
  rotate(queries);
  rotate(cache.Key(layer, position));

  // Several query heads share each key and value head.
  const std::size_t sharing = config_.heads / config_.kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(size));
  std::vector<float> mixed(config_.hidden_size), scores(position + 1);
  for (std::size_t head = 0; head < config_.heads; ++head) {
    const std::size_t kv_start = head / sharing * size;
    for (std::size_t p = 0; p <= position; ++p) {
      scores[p] = Dot(&queries[head * size], &cache.Key(layer, p)[kv_start], size) * scale;
    }
    Softmax(scores);
    for (std::size_t p = 0; p <= position; ++p) {
      const std::span<const float> value = cache.Value(layer, p).subspan(kv_start, size);
      for (std::size_t i = 0; i < size; ++i) mixed[head * size + i] += scores[p] * value[i];
    }
  }
  MatVec(weights.attention_out, mixed, out);
}

void Model::Mlp(const Layer& layer, std::span<const float> x, std::span<float> out) const {
  std::vector<float> gate(config_.intermediate_size), up(config_.intermediate_size);
  MatVec(layer.gate, x, gate);
  MatVec(layer.up, x, up);
  // The SiLU function, x / (1 + e^-x), decides how much of each value passes.
  for (std::size_t i = 0; i < up.size(); ++i) up[i] *= gate[i] / (1.0f + std::exp(-gate[i]));
  MatVec(layer.mlp_out, up, out);
}

std::vector<int> Generate(const Model& model, std::span<const int> prompt, std::size_t count,
                          std::ostream* scores) {
  const std::size_t limit = model.config().max_tokens;
  if (prompt.empty()) throw std::invalid_argument("the prompt is empty");
  if (prompt.size() > limit || count > limit - prompt.size()) {
    throw std::invalid_argument("the prompt and answer together can have at most " + std::to_string(limit) + " tokens");
  }
  KvCache cache(model.config());
  std::vector<float> logits;
  for (const int token : prompt) logits = model.Forward(token, cache);

  std::vector<int> tokens;
  while (tokens.size() < count) {
    if (!tokens.empty()) logits = model.Forward(tokens.back(), cache);
    const auto best = std::max_element(logits.begin(), logits.end());
    if (!std::isfinite(*best)) throw std::runtime_error("the model's scores are not finite numbers");
    tokens.push_back(static_cast<int>(best - logits.begin()));
    if (scores != nullptr) {
      const auto bytes = std::as_bytes(std::span(logits));
      scores->write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
  }
  return tokens;
}

}  // namespace llm
