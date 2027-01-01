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

constexpr auto kNotFinite = "the model's scores are not finite numbers";
constexpr auto kLargestWeight = static_cast<float>(1u << 20u);  // In the real model, it's 214.

void Add(std::span<const float> x, std::span<float> total) {
  for (std::size_t i = 0; i < x.size(); ++i) total[i] += x[i];
}

// Adds `x` to each row of `rows`.
void AddToEach(std::span<const float> x, std::span<float> rows) {
  for (; !rows.empty(); rows = rows.subspan(x.size())) Add(x, rows.first(x.size()));
}

// Calls `use` with the number and the weights of each row. Only one row at a time exists as floats, because the
// largest tensor would take 544 MB.
// Catches damage that leaves the file's structure intact, such as a download that was never finished
// and is zeros from some point on, or a wrong bit in an exponent. It can't catch changes that leave plausible numbers.
void ReadRows(const std::string& name, const FileTensor& tensor, const std::function<void(std::size_t, std::span<const float>)>& use) {
  Floats row(tensor.shape.back());
  const std::size_t size = 2 * row.size();
  bool all_zeros = true;
  for (std::size_t n = 0; n < tensor.bytes.size() / size; ++n) {
    WidenBf16(tensor.bytes.subspan(n * size, size), row);
    const float largest = LargestMagnitude(row);
    if (!std::isfinite(largest)) throw std::runtime_error(name + " has values that are not finite numbers");
    if (largest > kLargestWeight) throw std::runtime_error(name + " has values that are too large for a real model");
    if (largest != 0.0f) all_zeros = false;
    use(n, row);
  }
  if (all_zeros) throw std::runtime_error(name + " is all zeros");
}

}  // namespace

Model Model::Load(const std::filesystem::path& folder, WeightBits bits) {
  const MappedFile config(folder / "config.json");
  const MappedFile weights(folder / "model.safetensors");
  const std::string_view text(reinterpret_cast<const char*>(config.bytes().data()), config.bytes().size());
  // Without this, the whole file would be in memory next to the floats made from it.
  return {ParseConfig(text), weights.bytes(), bits, [&](std::span<const std::byte> part) { weights.Forget(part); }};
}

Model::Model(const ModelConfig& config, std::span<const std::byte> weight_file, WeightBits bits,
             const std::function<void(std::span<const std::byte>)>& done_with)
    : config_(config) {
  std::map<std::string, FileTensor> tensors = ParseSafetensors(weight_file);
  // Also compares the sizes from config.json with the file, before any memory is set aside for them.
  const auto take = [&](const std::string& name, const std::vector<std::size_t>& shape) {
    const auto found = tensors.find(name);
    if (found == tensors.end()) throw std::runtime_error("the weight file has no " + name);
    if (found->second.shape != shape) throw std::runtime_error(name + " does not have the shape config.json needs");
    return tensors.extract(found).mapped();
  };
  const auto read = [&](const std::string& name, const FileTensor& tensor, const auto& use) {
    ReadRows(name, tensor, use);
    if (done_with) done_with(tensor.bytes);
  };
  const auto floats = [&](const std::string& name, const std::vector<std::size_t>& shape) {
    const FileTensor tensor = take(name, shape);
    Floats weights(tensor.bytes.size() / 2);
    read(name, tensor, [&](std::size_t n, std::span<const float> row) {
      std::ranges::copy(row, std::span(weights).subspan(n * row.size()).begin());
    });
    return weights;
  };
  const auto matrix = [&](WeightBits format, const std::string& name, const std::vector<std::size_t>& shape) -> Matrix {
    if (format == WeightBits::k32) return floats(name, shape);
    const FileTensor tensor = take(name, shape);
    const auto fill = [&](auto weights) -> Matrix {
      read(name, tensor, [&](std::size_t n, std::span<const float> row) { weights.SetRow(n, row); });
      return weights;
    };
    if (format == WeightBits::k8) return fill(EightBitMatrix(shape[0], shape[1]));
    return fill(FourBitMatrix(shape[0], shape[1]));
  };

  const std::size_t hidden = config.hidden_size, kv = config.kv_size(), mlp = config.intermediate_size;
  // This table also scores the words at the end, where rounding to 4 bits costs much more than in a layer.
  embeddings_ = matrix(bits == WeightBits::k4 ? WeightBits::k8 : bits, "model.embed_tokens.weight", {config.vocab_size, hidden});
  final_norm_ = floats("model.norm.weight", {hidden});
  for (std::size_t n = 0; n < config.layers; ++n) {
    const std::string layer = "model.layers." + std::to_string(n) + ".";
    layers_.push_back({
        .attention_norm = floats(layer + "input_layernorm.weight", {hidden}),
        .q = matrix(bits, layer + "self_attn.q_proj.weight", {hidden, hidden}),
        .q_bias = floats(layer + "self_attn.q_proj.bias", {hidden}),
        .k = matrix(bits, layer + "self_attn.k_proj.weight", {kv, hidden}),
        .k_bias = floats(layer + "self_attn.k_proj.bias", {kv}),
        .v = matrix(bits, layer + "self_attn.v_proj.weight", {kv, hidden}),
        .v_bias = floats(layer + "self_attn.v_proj.bias", {kv}),
        .attention_out = matrix(bits, layer + "self_attn.o_proj.weight", {hidden, hidden}),
        .mlp_norm = floats(layer + "post_attention_layernorm.weight", {hidden}),
        .gate = matrix(bits, layer + "mlp.gate_proj.weight", {mlp, hidden}),
        .up = matrix(bits, layer + "mlp.up_proj.weight", {mlp, hidden}),
        .mlp_out = matrix(bits, layer + "mlp.down_proj.weight", {hidden, mlp}),
    });
  }
  if (!tensors.empty()) throw std::runtime_error("the weight file has tensors this model does not use");
}

void Model::CheckTokens(std::span<const int> tokens) const {
  if (tokens.empty()) throw std::invalid_argument("there are no tokens to add");
  for (const int token : tokens) {
    if (static_cast<std::size_t>(token) >= config_.vocab_size) {  // Negative ones turn into huge ones.
      throw std::invalid_argument("token " + std::to_string(token) + " is not in the vocabulary");
    }
  }
}

void Model::Embed(int token, std::span<float> out) const {
  const auto row = static_cast<std::size_t>(token);
  if (const auto* rounded = std::get_if<EightBitMatrix>(&embeddings_)) return rounded->GetRow(row, out);
  std::ranges::copy(std::span(std::get<Floats>(embeddings_)).subspan(row * out.size(), out.size()), out.begin());
}

Model::Inputs Model::Prepare(const Compute& compute, std::span<const float> values, std::size_t columns, EightBitInputs& rounded) const {
  if (std::holds_alternative<Floats>(embeddings_)) return FloatInputs{.values = values, .columns = columns};
  rounded.Set(values, columns, compute.workers);
  return &rounded;
}

void Model::Multiply(const Compute& compute, const Matrix& matrix, const Inputs& inputs, std::span<float> outputs) {
  const auto multiply = [&](const auto& rounded) {
    compute.workers.ForEach(rounded.strips(), [&](std::size_t first, std::size_t last) {
      llm::Multiply(compute.kernel, rounded, *std::get<const EightBitInputs*>(inputs), outputs, first, last);
    });
  };
  if (const auto* eight = std::get_if<EightBitMatrix>(&matrix)) return multiply(*eight);
  if (const auto* four = std::get_if<FourBitMatrix>(&matrix)) return multiply(*four);
  const auto& [values, columns] = std::get<FloatInputs>(inputs);
  const Product product{.matrix = std::get<Floats>(matrix), .inputs = values, .outputs = outputs, .columns = columns};
  compute.workers.ForEach(product.matrix.size() / product.columns, [&](std::size_t first, std::size_t last) {
    llm::Multiply(compute.kernel, product, first, last);
  });
}

std::vector<float> Model::Forward(std::span<const int> tokens, KvCache& cache, const Compute& compute) const {
  if (compute.block == 0) throw std::invalid_argument("a block needs at least one token, not 0");
  CheckTokens(tokens);  // All of them, before any are added.
  std::vector<float> scores;
  for (;;) {
    const std::size_t count = std::min(compute.block, tokens.size());
    const Piece piece{.tokens = tokens.first(count), .cache = &cache, .wants_scores = count == tokens.size()};
    Forward(std::span(&piece, 1), compute, scores);
    if (piece.wants_scores) return scores;
    tokens = tokens.subspan(count);
  }
}

void Model::Forward(std::span<const Piece> pieces, const Compute& compute, std::vector<float>& scores) const {
  for (const Piece& piece : pieces) CheckTokens(piece.tokens);
  const std::size_t hidden = config_.hidden_size;
  std::vector<Place> places;
  Floats x;
  for (const Piece& piece : pieces) {
    std::size_t position = piece.cache->Append(piece.tokens.size());
    for (const int token : piece.tokens) {
      places.push_back({.cache = piece.cache, .position = position, .rotation = RotationAt(position)});
      ++position;
      x.resize(x.size() + hidden);
      Embed(token, std::span(x).last(hidden));
    }
  }
  RunLayers(x, places, compute);

  // The scores depend only on the last token of each piece.
  Floats last;
  std::size_t end = 0;
  for (const Piece& piece : pieces) {
    end += piece.tokens.size() * hidden;
    if (!piece.wants_scores) continue;
    last.resize(last.size() + hidden);
    RmsNorm(final_norm_, config_.norm_epsilon, std::span(x).subspan(end - hidden, hidden), std::span(last).last(hidden));
  }
  scores.resize(last.size() / hidden * config_.vocab_size);
  if (last.empty()) return;
  // This model reuses its embeddings as the output layer.
  EightBitInputs rounded;
  Multiply(compute, embeddings_, Prepare(compute, last, hidden, rounded), scores);
}

void Model::RunLayers(std::span<float> x, std::span<const Place> places, const Compute& compute) const {
  const std::size_t hidden = config_.hidden_size;
  Scratch scratch;
  scratch.normed.resize(x.size());
  scratch.change.resize(x.size());
  const auto norm = [&](std::span<const float> weight) {
    for (std::size_t i = 0; i < x.size(); i += hidden) {
      RmsNorm(weight, config_.norm_epsilon, x.subspan(i, hidden), std::span(scratch.normed).subspan(i, hidden));
    }
  };

  for (std::size_t n = 0; n < layers_.size(); ++n) {
    norm(layers_[n].attention_norm);
    Attention(n, places, compute, scratch);
    Add(scratch.change, x);
    norm(layers_[n].mlp_norm);
    Mlp(layers_[n], compute, scratch);
    Add(scratch.change, x);
  }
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

void Model::Attention(std::size_t layer, std::span<const Place> places, const Compute& compute, Scratch& scratch) const {
  const Layer& weights = layers_[layer];
  const std::size_t hidden = config_.hidden_size, size = config_.head_size, tokens = places.size();
  const Inputs normed = Prepare(compute, scratch.normed, hidden, scratch.rounded);
  const auto project = [&](const Matrix& matrix, std::span<const float> bias, Floats& y) {
    y.resize(tokens * bias.size());
    Multiply(compute, matrix, normed, y);
    AddToEach(bias, y);
  };
  const auto rotate = [&](std::span<float> heads) {
    const std::size_t per_token = heads.size() / tokens, pairs = size / 2;
    for (std::size_t start = 0; start < heads.size(); start += size) {
      const Rotation& rotation = places[start / per_token].rotation;
      float* head = &heads[start];
      for (std::size_t i = 0; i < pairs; ++i) {
        const float a = head[i], b = head[i + pairs];
        head[i] = a * rotation.cos[i] - b * rotation.sin[i];
        head[i + pairs] = b * rotation.cos[i] + a * rotation.sin[i];
      }
    }
  };

  project(weights.q, weights.q_bias, scratch.queries);
  project(weights.k, weights.k_bias, scratch.keys);
  project(weights.v, weights.v_bias, scratch.values);
  rotate(scratch.queries);
  rotate(scratch.keys);
  for (std::size_t n = 0; n < tokens * config_.kv_heads; ++n) {
    const Place& place = places[n / config_.kv_heads];
    const std::size_t head = n % config_.kv_heads;
    place.cache->SetKeys(layer, head, place.position, std::span(scratch.keys).subspan(n * size, size));
    place.cache->SetValues(layer, head, place.position, std::span(scratch.values).subspan(n * size, size));
  }

  // Several query heads share each key and value head, so they use each block of them together.
  const std::size_t sharing = config_.heads / config_.kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(size));
  Floats& mixed = scratch.mixed;
  mixed.assign(tokens * hidden, 0.0f);
  compute.workers.ForEach(tokens * config_.heads, [&](std::size_t first, std::size_t last) {
    // Every thread keeps these lists. The server's threads share one place to get memory from, so asking for some in
    // every layer makes them wait for each other, which took up to 17% of the time of a short answer.
    thread_local std::vector<float> scores;
    thread_local Floats space;
    space.resize(KvBlock::kTokens * size);
    for (std::size_t item = first; item < last;) {
      const std::size_t together = std::min(last - item, sharing - item % sharing);
      const Place& place = places[item / config_.heads];
      const std::size_t head = item % config_.heads / sharing;
      // A token sees itself and the tokens before it, but not the later ones that go through with it.
      const std::size_t length = place.position + 1;
      scores.resize(together * length);
      const std::span<const float> queries = std::span(scratch.queries).subspan(item * size, together * size);
      for (std::size_t start = 0; start < length; start += KvBlock::kTokens) {
        const std::size_t count = std::min(KvBlock::kTokens, length - start);
        llm::Multiply(compute.kernel,
                      {.matrix = place.cache->Keys(layer, head, start, count, space),
                       .inputs = queries,
                       .outputs = std::span(scores).subspan(start),
                       .columns = size,
                       .output_step = length},
                      0, count);
      }
      for (float& score : scores) score *= scale;
      for (std::size_t n = 0; n < together; ++n) Softmax(std::span(scores).subspan(n * length, length));
      for (std::size_t start = 0; start < length; start += KvBlock::kTokens) {
        const std::size_t count = std::min(KvBlock::kTokens, length - start);
        const float* value = place.cache->Values(layer, head, start, count, space).data();
        for (std::size_t p = start; p < start + count; ++p, value += size) {
          for (std::size_t n = 0; n < together; ++n) {
            float* out = &mixed[(item + n) * size];
            const float score = scores[n * length + p];
            for (std::size_t i = 0; i < size; ++i) out[i] += score * value[i];
          }
        }
      }
      item += together;
    }
  });
  Multiply(compute, weights.attention_out, Prepare(compute, mixed, hidden, scratch.rounded), scratch.change);
}

void Model::Mlp(const Layer& layer, const Compute& compute, Scratch& scratch) const {
  const std::size_t hidden = config_.hidden_size, size = config_.intermediate_size;
  const Inputs normed = Prepare(compute, scratch.normed, hidden, scratch.rounded);
  Floats &gate = scratch.gate, &up = scratch.up;
  gate.resize(scratch.normed.size() / hidden * size);
  up.resize(gate.size());
  Multiply(compute, layer.gate, normed, gate);
  Multiply(compute, layer.up, normed, up);
  // The SiLU function, x / (1 + e^-x), decides how much of each value passes.
  compute.workers.ForEach(up.size(), [&](std::size_t first, std::size_t last) {
    for (std::size_t i = first; i < last; ++i) up[i] *= gate[i] / (1.0f + std::exp(-gate[i]));
  });
  Multiply(compute, layer.mlp_out, Prepare(compute, up, size, scratch.rounded), scratch.change);
}

void CheckLength(const ModelConfig& config, std::size_t prompt, std::size_t count) {
  const std::size_t limit = config.max_tokens;
  if (prompt == 0) throw std::invalid_argument("there is no prompt to continue");
  if (count == 0) throw std::invalid_argument("0 tokens to generate leaves nothing to do");
  if (count > limit - std::min(prompt, limit)) {
    throw std::invalid_argument("the model can handle " + std::to_string(limit) + " tokens, but the prompt has " +
                                std::to_string(prompt) + " and the answer may have " + std::to_string(count));
  }
}

std::vector<std::vector<double>> LogLikelihoods(const Model& model, const std::vector<std::vector<int>>& texts, const Compute& compute) {
  std::vector<KvCache> caches;
  for (const std::vector<int>& text : texts) {
    model.CheckTokens(text);
    caches.push_back(model.NewCache(text.size()));
  }
  std::vector<std::vector<double>> likelihoods(texts.size());
  std::vector<float> scores;
  for (std::size_t position = 1;; ++position) {
    std::vector<std::size_t> unfinished;
    std::vector<Piece> pieces;
    for (std::size_t n = 0; n < texts.size(); ++n) {
      if (position >= texts[n].size()) continue;
      unfinished.push_back(n);
      pieces.push_back({.tokens = std::span(texts[n]).subspan(position - 1, 1), .cache = &caches[n], .wants_scores = true});
    }
    if (pieces.empty()) break;
    model.Forward(pieces, compute, scores);
    const std::size_t size = model.config().vocab_size;
    compute.workers.ForEach(unfinished.size(), [&](std::size_t first, std::size_t last) {
      for (std::size_t i = first; i < last; ++i) {
        const std::span<const float> all = std::span(scores).subspan(i * size, size);
        const double chosen = all[static_cast<std::size_t>(texts[unfinished[i]][position])];
        double total = 0.0;
        for (const float score : all) total += std::exp(score - chosen);
        likelihoods[unfinished[i]].push_back(-std::log(total));
      }
    });
  }
  for (const std::vector<double>& text : likelihoods) {
    if (!std::ranges::all_of(text, [](double x) { return std::isfinite(x); })) throw std::runtime_error(kNotFinite);
  }
  return likelihoods;
}

int Likeliest(std::span<const float> scores) {
  if (!std::isfinite(LargestMagnitude(scores))) throw std::runtime_error(kNotFinite);
  return static_cast<int>(std::ranges::max_element(scores) - scores.begin());
}

void Generate(const Model& model, std::span<const int> prompt, std::size_t count, const Compute& compute,
              const std::function<bool(int token, std::span<const float> scores)>& on_token) {
  CheckLength(model.config(), prompt.size(), count);
  KvCache cache = model.NewCache(prompt.size() + count);
  int token{};
  std::span<const int> next = prompt;
  for (std::size_t n = 0; n < count; ++n) {
    const std::vector<float> scores = model.Forward(next, cache, compute);
    token = Likeliest(scores);
    if (!on_token(token, scores)) return;
    next = std::span(&token, 1);
  }
}

}  // namespace llm
