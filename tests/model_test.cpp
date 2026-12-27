#include "model/model.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <span>
#include <sstream>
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
  EXPECT_EQ(config.max_tokens, 64u);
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
      {"rms_norm_eps", 0.0},        {"rms_norm_eps", 1.0},
      {"rope_theta", 1.0},          {"max_position_embeddings", 0},
      {"rope_parameters", json{{"rope_type", "linear"}, {"factor", 2.0}}},
      {"a_setting_from_the_future", 1},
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
    const bool optional = key == "architectures";
    EXPECT_EQ(ConfigError(config).empty(), optional) << "without " << key;
  }
  json real = complete;  // Settings of the real model that don't affect its answers.
  real.update({{"attention_dropout", 0.0}, {"bos_token_id", 1}, {"eos_token_id", 2}, {"initializer_range", 0.02},
               {"max_window_layers", 21}, {"sliding_window", 32768}, {"torch_dtype", "bfloat16"},
               {"transformers_version", "4.43.1"}, {"use_cache", true}});
  EXPECT_EQ(ConfigError(real), "");
  json low_theta = complete;
  low_theta["rope_theta"] = 1.5;
  EXPECT_EQ(ConfigError(low_theta), "");
  EXPECT_THROW(llm::ParseConfig("{"), std::runtime_error);
  EXPECT_THROW(llm::ParseConfig("[]"), std::runtime_error);
}

// The same target as for the real model: at most twice the error of Hugging Face's own 32-bit run.
TEST(Model, MatchesHuggingFace) {
  const llm::Model model = llm::Model::Load(kTinyModel);
  const json expected = ExpectedAnswers();
  llm::KvCache cache(model.config());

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
  const std::vector<int> prompt = expected["prompt"], greedy = expected["greedy"];
  std::ostringstream scores;

  EXPECT_EQ(llm::Generate(model, prompt, greedy.size(), &scores), greedy);

  std::vector<float> logits(greedy.size() * 41);
  ASSERT_EQ(scores.str().size(), logits.size() * sizeof(float));
  std::memcpy(logits.data(), scores.str().data(), scores.str().size());
  // The first token is picked from the scores after the whole prompt.
  EXPECT_NEAR(logits[7], expected["logits"][prompt.size() - 1][7].get<double>(), 1e-5);
}

TEST(Model, RejectsBadInput) {
  const llm::Model model = llm::Model::Load(kTinyModel);
  llm::KvCache cache(model.config());

  EXPECT_THROW(model.Forward(-1, cache), std::invalid_argument);
  EXPECT_THROW(model.Forward(41, cache), std::invalid_argument);
  EXPECT_NO_THROW(model.Forward(40, cache));
  EXPECT_NO_THROW(model.Forward(0, cache));
  EXPECT_THROW(llm::Generate(model, {}, 1), std::invalid_argument);
  EXPECT_TRUE(llm::Generate(model, std::vector<int>{3}, 0).empty());
}

TEST(Model, StopsAtTheLongestSequenceItAllows) {
  const llm::Model model = llm::Model::Load(kTinyModel);
  const std::vector<int> prompt(60, 1);
  EXPECT_EQ(llm::Generate(model, prompt, 4).size(), 4u);
  EXPECT_THROW(llm::Generate(model, prompt, 5), std::invalid_argument);
  EXPECT_NO_THROW(llm::Generate(model, std::vector<int>(64, 1), 0));
  EXPECT_THROW(llm::Generate(model, std::vector<int>(65, 1), 0), std::invalid_argument);
  // Large enough that adding the prompt or multiplying by a size would wrap around.
  EXPECT_THROW(llm::Generate(model, prompt, 1152921504606846975u), std::invalid_argument);
  EXPECT_THROW(llm::Generate(model, prompt, static_cast<std::size_t>(-1)), std::invalid_argument);

  llm::KvCache cache(model.config());
  for (int n = 0; n < 64; ++n) cache.Append();
  EXPECT_THROW(cache.Append(), std::length_error);
}

// Changes the tiny model's header or its data, then returns the error from loading and using it, or "".
std::string LoadError(const std::function<void(json&)>& damage,
                      const std::function<void(std::span<char>)>& damage_data = [](std::span<char>) {}) {
  std::string file = ReadFile(kTinyModel / "model.safetensors");
  std::uint64_t size = 0;
  std::memcpy(&size, file.data(), sizeof(size));
  json header = json::parse(file.substr(8, size));
  damage(header);
  std::string data = file.substr(8 + size);
  damage_data(data);
  const std::string rebuilt = WeightFile(header.dump(), 0) + data;
  try {
    const llm::Model model(llm::ParseConfig(TinyConfig().dump()), std::as_bytes(std::span(rebuilt)));
    llm::Generate(model, std::vector<int>{1}, 1);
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

// Damage that leaves the file's structure intact must not turn into a silent wrong answer.
TEST(Model, RejectsUnusableWeights) {
  const auto keep_header = [](json&) {};
  const auto fill = [](std::size_t start, const std::string& pair) {
    return [start, pair](std::span<char> data) {
      for (std::size_t i = start; i < data.size(); ++i) data[i] = pair[i % 2];
    };
  };
  EXPECT_NE(LoadError(keep_header, fill(1000, std::string(2, '\0'))).find("is all zeros"), std::string::npos);
  const auto one_nan = [](std::span<char> data) {
    data[2000] = '\xc0';
    data[2001] = '\x7f';
  };
  EXPECT_NE(LoadError(keep_header, one_nan).find("has values that are not finite"), std::string::npos);
  // Every weight is about 3e38, which is finite but overflows as soon as it's used.
  EXPECT_NE(LoadError(keep_header, fill(0, "\x7f\x7f")).find("scores are not finite"), std::string::npos);
}

}  // namespace
