#include "model/config.h"

#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>

namespace llm {
namespace {

using nlohmann::json;

[[noreturn]] void Fail(const std::string& problem) {
  throw std::runtime_error("cannot use config.json: " + problem);
}

std::size_t ReadSize(const json& config, const char* key) {
  const json& value = config.at(key);
  if (!value.is_number_unsigned() || value == 0) Fail(std::string(key) + " must be a positive whole number");
  return value.get<std::size_t>();
}

void Require(const json& config, const char* key, const json& supported) {
  if (config.at(key) != supported) Fail(std::string(key) + " must be " + supported.dump());
}

// Settings that don't affect the answers of the model this code runs.
const std::set<std::string> kIgnored = {
    "architectures", "attention_dropout", "bos_token_id", "eos_token_id", "initializer_range",
    "max_window_layers", "sliding_window", "torch_dtype", "transformers_version", "use_cache",
};
const std::set<std::string> kUsed = {
    "hidden_act", "hidden_size", "intermediate_size", "max_position_embeddings", "model_type",
    "num_attention_heads", "num_hidden_layers", "num_key_value_heads", "rms_norm_eps", "rope_theta",
    "tie_word_embeddings", "use_sliding_window", "vocab_size",
};

ModelConfig Read(const json& config) {
  for (const auto& [key, value] : config.items()) {
    if (!kUsed.contains(key) && !kIgnored.contains(key)) Fail("the setting " + key + " is not supported");
  }
  Require(config, "model_type", "qwen2");
  Require(config, "hidden_act", "silu");
  Require(config, "use_sliding_window", false);
  Require(config, "tie_word_embeddings", true);

  ModelConfig result{};
  result.vocab_size = ReadSize(config, "vocab_size");
  result.hidden_size = ReadSize(config, "hidden_size");
  result.intermediate_size = ReadSize(config, "intermediate_size");
  result.layers = ReadSize(config, "num_hidden_layers");
  result.heads = ReadSize(config, "num_attention_heads");
  result.kv_heads = ReadSize(config, "num_key_value_heads");
  result.head_size = result.hidden_size / result.heads;
  result.norm_epsilon = config.at("rms_norm_eps").get<float>();
  result.rope_theta = config.at("rope_theta").get<double>();
  result.max_tokens = ReadSize(config, "max_position_embeddings");

  if (result.hidden_size % result.heads != 0) Fail("hidden_size must be a multiple of the heads");
  if (result.heads % result.kv_heads != 0) Fail("the heads must be a multiple of the KV heads");
  if (result.head_size % 2 != 0) Fail("each head needs an even size");
  if (!(result.norm_epsilon > 0.0f && result.norm_epsilon < 1.0f)) Fail("rms_norm_eps must be between 0 and 1");
  if (!(result.rope_theta > 1.0)) Fail("rope_theta must be greater than 1");
  return result;
}

}  // namespace

ModelConfig ParseConfig(std::string_view text) {
  try {
    return Read(json::parse(text));
  } catch (const json::exception& error) {
    Fail(error.what());
  }
}

}  // namespace llm
