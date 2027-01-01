#include "model/model.h"

#include <gtest/gtest.h>

#include <dlfcn.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <variant>
#include <vector>

#include "tiny_model.h"

namespace {

using nlohmann::json;

static_assert(!std::is_copy_constructible_v<llm::Model>,
              "A copy's tensors would point into the original's memory");

constexpr auto kFormats = {llm::WeightBits::k32, llm::WeightBits::k8, llm::WeightBits::k4};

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
      {"vocab_size", -1},           {"num_hidden_layers", 2.5},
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
  llm::Workers workers(2);
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    llm::KvCache cache(model.config(), 64);
    double worst = 0.0;
    for (std::size_t n = 0; n < expected["tokens"].size(); ++n) {
      const std::vector<int> token = {expected["tokens"][n]};
      const std::vector<float> logits = model.Forward(token, cache, {.workers = workers, .kernel = kernel});
      ASSERT_EQ(logits.size(), expected["logits"][n].size());
      for (std::size_t i = 0; i < logits.size(); ++i) {
        worst = std::max(worst, std::abs(logits[i] - expected["logits"][n][i].get<double>()));
      }
    }
    EXPECT_LE(worst, 2.0 * expected["error_32bit"].get<double>()) << name;
  }
}

// The reference for rounded weights is Hugging Face's model with its multiplications replaced by a separate
// version of the format in Python, and with a cache of BF16 numbers. Everything is rounded to the same numbers, so the
// target can stay the same.
void ExpectTheAnswersOf(llm::WeightBits bits, const json& expected) {
  const llm::Model model = llm::Model::Load(kTinyModel, bits);
  const json questions = ExpectedAnswers();
  llm::Workers workers(2);
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    const llm::Compute compute{.workers = workers, .kernel = kernel};
    llm::KvCache cache = model.NewCache(64);
    double worst = 0.0, change = 0.0;
    for (std::size_t n = 0; n < questions["tokens"].size(); ++n) {
      const std::vector<float> logits = model.Forward(std::vector<int>{questions["tokens"][n]}, cache, compute);
      ASSERT_EQ(logits.size(), expected["logits"][n].size());
      for (std::size_t i = 0; i < logits.size(); ++i) {
        worst = std::max(worst, std::abs(logits[i] - expected["logits"][n][i].get<double>()));
        change = std::max(change, std::abs(logits[i] - questions["logits"][n][i].get<double>()));
      }
    }
    EXPECT_LE(worst, 2.0 * questions["error_32bit"].get<double>()) << name;
    EXPECT_GT(change, 0.01) << name << " used the 32-bit weights";
    std::vector<int> greedy;
    llm::Generate(model, std::vector<int>(questions["prompt"]), expected["greedy"].size(), compute, [&](int token, auto) {
      greedy.push_back(token);
      return true;
    });
    EXPECT_EQ(greedy, std::vector<int>(expected["greedy"])) << name;
  }
}

TEST(Model, MatchesTheReferenceWithEightBitWeights) { ExpectTheAnswersOf(llm::WeightBits::k8, ExpectedEightBitAnswers()); }
TEST(Model, MatchesTheReferenceWithFourBitWeights) { ExpectTheAnswersOf(llm::WeightBits::k4, ExpectedFourBitAnswers()); }

struct Answer {
  std::vector<int> tokens;
  std::vector<float> scores;
  bool operator==(const Answer&) const = default;
};

Answer Generate(const llm::Model& model, const std::vector<int>& prompt, std::size_t count,
                const llm::Compute& compute) {
  Answer answer;
  llm::Generate(model, prompt, count, compute, [&](int token, std::span<const float> scores) {
    answer.tokens.push_back(token);
    answer.scores.insert(answer.scores.end(), scores.begin(), scores.end());
    return true;
  });
  return answer;
}

Answer Generate(const llm::Model& model, const std::vector<int>& prompt, std::size_t count) {
  llm::Workers workers(1);
  return Generate(model, prompt, count, {.workers = workers});
}

TEST(Model, GeneratesTheSameTokensAsHuggingFace) {
  const llm::Model model = llm::Model::Load(kTinyModel);
  const json expected = ExpectedAnswers();
  const std::vector<int> prompt = expected["prompt"], greedy = expected["greedy"];

  const Answer answer = Generate(model, prompt, greedy.size());

  EXPECT_EQ(answer.tokens, greedy);
  ASSERT_EQ(answer.scores.size(), greedy.size() * 41);
  // The first token is picked from the scores after the whole prompt.
  EXPECT_NEAR(answer.scores[7], expected["logits"][prompt.size() - 1][7].get<double>(), 1e-5);
}

// From Hugging Face's scores: how likely the model finds each token of its text after the first.
std::vector<double> ExpectedLikelihoods(const json& questions, const json& logits) {
  std::vector<double> likelihoods;
  for (std::size_t n = 0; n + 1 < questions["tokens"].size(); ++n) {
    double total = 0.0;
    for (const double score : logits[n]) total += std::exp(score);
    likelihoods.push_back(logits[n][questions["tokens"][n + 1].get<std::size_t>()].get<double>() - std::log(total));
  }
  return likelihoods;
}

TEST(Model, FindsTheSameTokensLikelyAsHuggingFace) {
  const json questions = ExpectedAnswers();
  const std::vector<int> text = questions["tokens"];
  llm::Workers workers(2);
  for (const auto& [bits, answers] : {std::pair(llm::WeightBits::k32, questions), {llm::WeightBits::k8, ExpectedEightBitAnswers()},
                                      {llm::WeightBits::k4, ExpectedFourBitAnswers()}}) {
    const llm::Model model = llm::Model::Load(kTinyModel, bits);
    const std::vector<double> expected = ExpectedLikelihoods(questions, answers["logits"]);
    const std::vector<std::vector<double>> found = llm::LogLikelihoods(model, {text}, {.workers = workers});
    ASSERT_EQ(found.size(), 1u);
    ASSERT_EQ(found[0].size(), expected.size());
    for (std::size_t n = 0; n < expected.size(); ++n) EXPECT_NEAR(found[0][n], expected[n], 1e-5) << n;
  }
}

// Texts go through the model side by side, and none may affect another one's result.
TEST(Model, FindsATextAsLikelyNextToOthersAsAlone) {
  const llm::Model model = llm::Model::Load(kTinyModel, llm::WeightBits::k8);
  const std::vector<std::vector<int>> texts = {{5, 9, 2, 30}, {1}, {40, 0, 12, 7, 7, 3, 21}, {8, 8}, {6, 5, 4, 3, 2}};
  llm::Workers workers(3);
  std::vector<std::vector<double>> alone;
  for (const std::vector<int>& text : texts) {
    alone.push_back(llm::LogLikelihoods(model, {text}, {.workers = workers})[0]);
    EXPECT_EQ(alone.back().size(), text.size() - 1);
  }
  EXPECT_EQ(llm::LogLikelihoods(model, texts, {.workers = workers}), alone);
  const auto fails_for = [&](const std::vector<int>& text) {
    EXPECT_THROW(llm::LogLikelihoods(model, {{1, 2}, text}, {.workers = workers}), std::invalid_argument);
  };
  fails_for({});
  fails_for({1, 41});  // The last token never goes through the model, so nothing else would check it.
  fails_for({1, -1});
  EXPECT_EQ(llm::LogLikelihoods(model, {std::vector<int>(64, 1)}, {.workers = workers})[0].size(), 63u);
  EXPECT_THROW(llm::LogLikelihoods(model, {std::vector<int>(65, 1)}, {.workers = workers}), std::length_error);
}

TEST(Model, StopsGeneratingWhenToldTo) {
  const llm::Model model = llm::Model::Load(kTinyModel);
  llm::Workers workers(1);
  int calls = 0;
  llm::Generate(model, std::vector<int>{1, 2, 3}, 20, {.workers = workers},
                [&](int, std::span<const float>) { return ++calls < 4; });
  EXPECT_EQ(calls, 4);
}

// One token at a time on one thread with the plain kernel is the reference. Everything else must match it bit
// for bit.
TEST(Model, BlocksAndThreadsDoNotChangeTheAnswer) {
  std::vector<int> prompt(50);
  for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int>(i * 7 % 41);
  for (const llm::WeightBits bits : kFormats) {
    const llm::Model model = llm::Model::Load(kTinyModel, bits);
    llm::Workers one(1);
    const Answer reference = Generate(model, prompt, 3, {.workers = one, .kernel = llm::Kernel::kScalar, .block = 1});
    for (const auto& [name, kernel] : llm::SupportedKernels()) {
      for (const std::size_t threads : {1, 3}) {
        llm::Workers workers(threads);
        for (const std::size_t block : {1, 2, 7, 49, 50, 51, 1000}) {
          EXPECT_EQ(Generate(model, prompt, 3, {.workers = workers, .kernel = kernel, .block = block}), reference)
              << name << ", " << threads << " threads, blocks of " << block;
        }
      }
    }
  }
}

// Only rounded weights go with a rounded cache. The one for 32 bits stays comparable with Hugging Face.
TEST(Model, ChoosesTheCacheThatFitsItsWeights) {
  for (const llm::WeightBits bits : kFormats) {
    llm::KvCache cache = llm::Model::Load(kTinyModel, bits).NewCache(64);
    cache.Append(1);
    EXPECT_EQ(std::holds_alternative<llm::Bf16s>(cache.blocks()[0]->numbers), bits != llm::WeightBits::k32);
    EXPECT_THROW(cache.Append(64), std::length_error);
  }
}

std::atomic<bool> counting = false;
std::atomic<pthread_t> caller;
std::atomic<std::size_t> requests = 0;

// The server's threads share one place to get memory from, so whoever asks for some makes the others wait. Only the
// thread that calls the model may do that. The others keep their lists from one pass to the next.
TEST(Model, ItsThreadsAskForNoMemoryOnceTheyAreWarm) {
  using OnRequest = void (*)(const volatile void*, std::size_t);
  using OnReturn = void (*)(const volatile void*);
  const auto install = reinterpret_cast<int (*)(OnRequest, OnReturn)>(dlsym(RTLD_DEFAULT, "__sanitizer_install_malloc_and_free_hooks"));
  ASSERT_NE(install, nullptr) << "only the builds with a sanitizer can count requests for memory";
  const OnRequest count = [](const volatile void* /*memory*/, std::size_t /*size*/) {
    if (counting && pthread_self() != caller) ++requests;
  };
  ASSERT_NE(install(count, [](const volatile void* /*memory*/) {}), 0);
  caller = pthread_self();
  counting = true;
  std::jthread([] { EXPECT_NE(std::make_unique<int>(1), nullptr); }).join();
  EXPECT_GE(requests, 1u) << "the counter doesn't work";
  counting = false;

  const std::vector<int> prompt(40, 7);
  for (const llm::WeightBits bits : kFormats) {
    const llm::Model model = llm::Model::Load(kTinyModel, bits);
    for (const auto& [name, kernel] : llm::SupportedKernels()) {
      llm::Workers workers(4);
      const llm::Compute compute{.workers = workers, .kernel = kernel};
      for (const bool warm : {false, true}) {
        llm::KvCache cache = model.NewCache(prompt.size() + 1);
        requests = 0;
        counting = warm;
        model.Forward(prompt, cache, compute);
        model.Forward(std::vector<int>{3}, cache, compute);
        counting = false;
      }
      EXPECT_EQ(requests, 0u) << name << ", " << static_cast<int>(bits);
    }
  }
}

// Sequences of different lengths that go through the model together must get the scores, bit for bit,
// that each would get alone.
void ExpectNoEffectOnEachOther(llm::WeightBits bits) {
  const llm::Model model = llm::Model::Load(kTinyModel, bits);
  const std::vector<std::vector<int>> starts = {{5, 9, 2, 30, 7, 7}, {1}, {40, 0, 12}}, rest = {{3}, {8, 21, 4, 4}, {6, 6}};
  llm::Workers workers(3);
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    const llm::Compute compute{.workers = workers, .kernel = kernel};
    std::vector<float> alone;
    std::vector<llm::KvCache> caches;
    for (std::size_t n = 0; n < starts.size(); ++n) {
      llm::KvCache cache = model.NewCache(10);
      model.Forward(starts[n], cache, compute);
      const std::vector<float> scores = model.Forward(rest[n], cache, compute);
      if (n != 1) alone.insert(alone.end(), scores.begin(), scores.end());
      caches.push_back(model.NewCache(10));
    }
    std::vector<llm::Piece> first, second;
    for (std::size_t n = 0; n < starts.size(); ++n) {
      first.push_back({.tokens = starts[n], .cache = &caches[n], .wants_scores = false});
      second.push_back({.tokens = rest[n], .cache = &caches[n], .wants_scores = n != 1});
    }
    std::vector<float> scores(5);
    model.Forward(first, compute, scores);
    EXPECT_TRUE(scores.empty());
    model.Forward(second, compute, scores);
    EXPECT_EQ(scores, alone) << name;  // Only for the pieces that want them.
  }
}
TEST(Model, SequencesInOnePassDoNotAffectEachOther) {
  for (const llm::WeightBits bits : kFormats) ExpectNoEffectOnEachOther(bits);
}

// ThreadSanitizer checks this one: the model is shared, and each thread has its own cache and workers.
TEST(Model, CanBeSharedByThreads) {
  const llm::Model model = llm::Model::Load(kTinyModel);
  const Answer expected = Generate(model, {1, 2, 3}, 20);
  std::vector<Answer> answers(4);
  {
    std::vector<std::jthread> threads;
    threads.reserve(answers.size());
    for (Answer& answer : answers) {
      threads.emplace_back([&model, &answer] { answer = Generate(model, {1, 2, 3}, 20); });
    }
  }
  for (const Answer& answer : answers) EXPECT_EQ(answer, expected);
}

TEST(Model, RejectsBadInput) {
  const llm::Model model = llm::Model::Load(kTinyModel);
  llm::KvCache cache(model.config(), 64);
  llm::Workers workers(1);
  const auto forward = [&](const std::vector<int>& tokens) { model.Forward(tokens, cache, {.workers = workers}); };

  EXPECT_THROW(forward({}), std::invalid_argument);
  EXPECT_THROW(forward({-1}), std::invalid_argument);
  EXPECT_THROW(forward({1, 2, 41}), std::invalid_argument);
  // A rejected block must leave nothing behind, so the whole length is still free.
  EXPECT_THROW(model.Forward(std::vector<int>{1, 2, 3, 41}, cache, {.workers = workers, .block = 2}), std::invalid_argument);
  EXPECT_NO_THROW(forward(std::vector<int>(62, 1)));
  EXPECT_NO_THROW(forward({0, 40}));
  EXPECT_THROW(forward({1}), std::length_error);

  EXPECT_THROW(Generate(model, {}, 1), std::invalid_argument);
  EXPECT_THROW(Generate(model, {1}, 1, {.workers = workers, .block = 0}), std::invalid_argument);
  EXPECT_THROW(Generate(model, {3}, 0), std::invalid_argument);
}

TEST(Model, StopsAtTheLongestSequenceItAllows) {
  const llm::Model model = llm::Model::Load(kTinyModel);
  const std::vector<int> prompt(60, 1);
  EXPECT_EQ(Generate(model, prompt, 4).tokens.size(), 4u);
  EXPECT_THROW(Generate(model, prompt, 5), std::invalid_argument);
  EXPECT_NO_THROW(Generate(model, std::vector<int>(63, 1), 1));
  EXPECT_THROW(Generate(model, std::vector<int>(64, 1), 1), std::invalid_argument);
  EXPECT_THROW(Generate(model, std::vector<int>(65, 1), 1), std::invalid_argument);
  // Large enough that adding the prompt or multiplying by a size would wrap around.
  EXPECT_THROW(Generate(model, prompt, 1152921504606846975u), std::invalid_argument);
  EXPECT_THROW(Generate(model, prompt, static_cast<std::size_t>(-1)), std::invalid_argument);

  llm::KvCache cache(model.config(), 64);
  EXPECT_EQ(cache.Append(60), 0u);
  EXPECT_THROW(cache.Append(5), std::length_error);
  EXPECT_THROW(cache.Append(static_cast<std::size_t>(-1)), std::length_error);
  EXPECT_EQ(cache.Append(4), 60u);
  EXPECT_THROW(cache.Append(1), std::length_error);
  EXPECT_THROW(llm::KvCache(model.config(), 65), std::length_error);
}

// Changes the tiny model's header or its data, then returns the error from loading and using it, or "". All
// formats have to give the same one.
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
  std::set<std::string> errors;
  for (const llm::WeightBits bits : kFormats) {
    try {
      const llm::Model model(llm::ParseConfig(TinyConfig().dump()), std::as_bytes(std::span(rebuilt)), bits);
      llm::Workers workers(1);
      std::string error;
      try {
        llm::LogLikelihoods(model, {{1, 2}}, {.workers = workers});
      } catch (const std::runtime_error& problem) {
        error = problem.what();
      }
      errors.insert(error);  // Both ways of using the model have to notice.
      Generate(model, {1}, 1);
      errors.insert("");
    } catch (const std::runtime_error& error) {
      errors.insert(error.what());
    }
  }
  return errors.size() == 1 ? *errors.begin() : "the formats disagree";
}

TEST(Model, SaysWhichPartsOfTheFileItIsDoneWith) {
  const std::string weights = ReadFile(kTinyModel / "model.safetensors");
  const auto file = std::as_bytes(std::span(weights));
  std::set<std::size_t> starts;
  std::size_t total = 0;
  const llm::Model model(llm::ParseConfig(ReadFile(kTinyModel / "config.json")), file, llm::WeightBits::k8, [&](auto part) {
    starts.insert(static_cast<std::size_t>(part.data() - file.data()));
    total += part.size();
  });
  const std::size_t header = 8 + static_cast<unsigned char>(weights[0]) + 256u * static_cast<unsigned char>(weights[1]);
  EXPECT_EQ(starts.size(), 26u);
  EXPECT_EQ(*starts.begin(), header);
  EXPECT_EQ(total, file.size() - header);
}

// Counts how much memory the program gives back, by standing in for the system's function.
std::atomic<std::size_t> given_back = 0;

TEST(Model, GivesBackTheMemoryOfTheFileWhileLoading) {
  given_back = 0;
  llm::Model::Load(kTinyModel);
  EXPECT_GE(given_back, 20000u);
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

// The sizes in a damaged config.json can be larger than any memory.
TEST(Model, ComparesSizesWithTheFileBeforeUsingThem) {
  const std::string weights = ReadFile(kTinyModel / "model.safetensors");
  json config = TinyConfig();
  config["vocab_size"] = std::size_t{1} << 50;
  for (const llm::WeightBits bits : kFormats) {
    try {
      const llm::Model model(llm::ParseConfig(config.dump()), std::as_bytes(std::span(weights)), bits);
      ADD_FAILURE() << "accepted it";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string(error.what()).find("model.embed_tokens.weight does not have the shape"), std::string::npos) << error.what();
    }
  }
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
  EXPECT_NE(LoadError(keep_header, fill(0, "\x7f\x7f")).find("too large"), std::string::npos);
}

// If the highest bit of a small weight's exponent is wrong, the weight is about 10^38 times too large. In the word
// table, that only affects one token: with 8 bits its score was NaN, so it could never be chosen, and nothing else
// looked wrong.
TEST(Model, NoticesAWrongBitThatMakesAWeightHuge) {
  for (std::size_t place = 1; place < 20'000; place += 502) {
    const auto flip = [&](std::span<char> data) {
      ASSERT_LT(place, data.size());
      data[place] = static_cast<char>(data[place] ^ 0x40);
    };
    EXPECT_NE(LoadError([](json&) {}, flip).find("has values that are"), std::string::npos) << place;
  }
  // The largest real weight is 214. Everything up to 2^20 is accepted, and nothing above.
  const auto set = [](std::uint16_t bits) {
    return [bits](std::span<char> data) { std::memcpy(&data[2000], &bits, sizeof(bits)); };
  };
  EXPECT_EQ(LoadError([](json&) {}, set(0x4980)), "");
  EXPECT_NE(LoadError([](json&) {}, set(0x4981)).find("too large"), std::string::npos);
  EXPECT_NE(LoadError([](json&) {}, set(0xC981)).find("too large"), std::string::npos);
}

// No weights that load are known to cause this, so a setting that ParseConfig would refuse has to.
TEST(Model, NeverUsesUnusableScores) {
  llm::ModelConfig config = llm::ParseConfig(TinyConfig().dump());
  config.norm_epsilon = std::numeric_limits<float>::quiet_NaN();
  const std::string weights = ReadFile(kTinyModel / "model.safetensors");
  llm::Workers workers(1);
  for (const llm::WeightBits bits : kFormats) {
    const llm::Model model(config, std::as_bytes(std::span(weights)), bits);
    EXPECT_THROW(Generate(model, {1}, 1), std::runtime_error);
    EXPECT_THROW(llm::LogLikelihoods(model, {{1, 2}}, {.workers = workers}), std::runtime_error);
  }
}

// NaN is neither larger nor smaller than any number, so looking for the largest score can miss it.
TEST(Model, NoticesAnUnusableScoreAnywhere) {
  EXPECT_EQ(llm::Likeliest(std::vector<float>{-3.0f, -1.0f, -2.0f}), 1);
  EXPECT_EQ(llm::Likeliest(std::vector<float>{0.0f, 5.0f, 5.0f}), 1);  // The first of equal ones, like Hugging Face.
  const float infinity = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  for (const float bad : {nan, -nan, infinity, -infinity}) {
    for (std::size_t place = 0; place < 40; ++place) {
      std::vector<float> scores(40, 1.0f);
      scores[20] = 2.0f;
      scores[place] = bad;
      EXPECT_THROW(llm::Likeliest(scores), std::runtime_error) << bad << " at " << place;
    }
  }
}

}  // namespace

extern "C" int madvise(void* address, std::size_t size, int advice) noexcept {
  if (advice == MADV_DONTNEED) given_back += size;
  return static_cast<int>(syscall(SYS_madvise, address, size, advice));
}
