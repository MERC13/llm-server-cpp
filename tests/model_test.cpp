#include "model/model.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "tiny_model.h"

namespace {

using nlohmann::json;

static_assert(!std::is_copy_constructible_v<llm::Model>,
              "A copy's tensors would point into the original's memory");

std::string ConfigError(const json& config) {
  try {
    llm::ParseConfig(config.dump());
  } catch (const std::runtime_error& error) {
    return error.what();
  }
  return "";
}

json TinyConfig() { return json::parse(ReadFile(kTinyModel / "config.json")); }

TEST(Config, ReadsTheRealFormat) {
  const llm::ModelConfig config = llm::ParseConfig(TinyConfig().dump());

  EXPECT_EQ(config.vocab_size, 41u);
  EXPECT_EQ(config.hidden_size, 24u);
  EXPECT_EQ(config.intermediate_size, 40u);
  EXPECT_EQ(config.layers, 2u);
  EXPECT_EQ(config.heads, 6u);
  EXPECT_EQ(config.kv_heads, 2u);
  EXPECT_EQ(config.head_size, 4u);
  EXPECT_FLOAT_EQ(config.norm_epsilon, 0.05f);
  EXPECT_EQ(config.rope_theta, 100.0);
}

TEST(Config, RejectsWhatTheModelCodeDoesNotSupport) {
  const std::vector<std::pair<std::string, json>> cases = {
      {"model_type", "llama"},      {"hidden_act", "gelu"},
      {"use_sliding_window", true}, {"tie_word_embeddings", false},
      {"rope_scaling", json{{"rope_type", "yarn"}}},
      {"vocab_size", 0},            {"hidden_size", -24},
      {"num_hidden_layers", 0},     {"num_attention_heads", 0},
      {"num_attention_heads", 10},  {"num_key_value_heads", 4},
      {"num_attention_heads", 24},  {"intermediate_size", "40"},
      {"rms_norm_eps", "small"},    {"rope_theta", nullptr},
  };
  for (const auto& [key, value] : cases) {
    json config = TinyConfig();
    config[key] = value;
    EXPECT_NE(ConfigError(config).find("config.json"), std::string::npos) << key << " = " << value;
  }
  const json complete = TinyConfig();
  for (const auto& [key, value] : complete.items()) {
    json config = complete;
    config.erase(key);
    const bool optional = key == "architectures" || key == "max_position_embeddings";
    EXPECT_EQ(ConfigError(config).empty(), optional) << "without " << key;
  }
  EXPECT_THROW(llm::ParseConfig("{"), std::runtime_error);
  EXPECT_THROW(llm::ParseConfig("[]"), std::runtime_error);
}

// The same target as for the real model: at most twice the error of Hugging Face's own 32-bit run.
TEST(Model, MatchesHuggingFace) {
  const llm::Model model = llm::Model::Load(kTinyModel);
  const json expected = ExpectedAnswers();
  llm::KvCache cache(model.config(), expected["tokens"].size());

  double worst = 0.0;
  for (std::size_t n = 0; n < expected["tokens"].size(); ++n) {
    const std::vector<float> logits = model.Forward(expected["tokens"][n], cache);
    ASSERT_EQ(logits.size(), expected["logits"][n].size());
    for (std::size_t i = 0; i < logits.size(); ++i) {
      worst = std::max(worst, std::abs(logits[i] - expected["logits"][n][i].get<double>()));
    }
  }
  EXPECT_LE(worst, 2.0 * expected["error_32bit"].get<double>());
}

TEST(Model, GeneratesTheSameTokensAsHuggingFace) {
  const llm::Model model = llm::Model::Load(kTinyModel);
  const json expected = ExpectedAnswers();
  const std::vector<int> prompt = expected["prompt"];

  const llm::Generation result = llm::Generate(model, prompt, expected["greedy"].size());

  EXPECT_EQ(result.tokens, expected["greedy"].get<std::vector<int>>());
  ASSERT_EQ(result.logits.size(), result.tokens.size() * 41);
  // The logits kept for the first step are the ones after the prompt.
  EXPECT_NEAR(result.logits[7], expected["logits"][4][7].get<double>(), 1e-5);
}

TEST(Model, RejectsBadInput) {
  const llm::Model model = llm::Model::Load(kTinyModel);
  llm::KvCache cache(model.config(), 1);

  EXPECT_THROW(model.Forward(-1, cache), std::invalid_argument);
  EXPECT_THROW(model.Forward(41, cache), std::invalid_argument);
  EXPECT_NO_THROW(model.Forward(40, cache));
  EXPECT_THROW(model.Forward(0, cache), std::length_error) << "the cache has room for one token";
  EXPECT_THROW(llm::Generate(model, {}, 1), std::invalid_argument);
  EXPECT_TRUE(llm::Generate(model, std::vector<int>{3}, 0).tokens.empty());
}

// Rewrites the tiny model's header and returns the error from loading it, or "".
std::string LoadError(const std::function<void(json&)>& damage) {
  std::string file = ReadFile(kTinyModel / "model.safetensors");
  std::uint64_t size = 0;
  std::memcpy(&size, file.data(), sizeof(size));
  json header = json::parse(file.substr(8, size));
  damage(header);
  const std::string rebuilt = WeightFile(header.dump(), 0) + file.substr(8 + size);
  try {
    llm::Model(llm::ParseConfig(TinyConfig().dump()), std::as_bytes(std::span(rebuilt)));
  } catch (const std::runtime_error& error) {
    return error.what();
  }
  return "";
}

TEST(Model, RejectsWeightsThatDoNotFitTheConfig) {
  EXPECT_EQ(LoadError([](json&) {}), "");
  EXPECT_NE(LoadError([](json& header) {
              header["model.layers.1.mlp.up_proj.weight"]["shape"] = {24, 40};
            }).find("model.layers.1.mlp.up_proj.weight"),
            std::string::npos);
  EXPECT_NE(LoadError([](json& header) {
              header["model.norm.wait"] = header["model.norm.weight"];
              header.erase("model.norm.weight");
            }).find("model.norm.weight"),
            std::string::npos);
  // One more tensor than the model uses, such as a separate output layer.
  EXPECT_NE(LoadError([](json& header) {
              header["lm_head.weight"] = {{"dtype", "BF16"}, {"shape", {0}}, {"data_offsets", {0, 0}}};
            }).find("does not use"),
            std::string::npos);
}

}  // namespace
