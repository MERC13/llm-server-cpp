#include "cli.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include "tiny_model.h"

namespace {

struct Result {
  int code;
  std::string out;
  std::string error;
};

Result Run(const std::vector<std::string>& arguments, const std::string& input) {
  std::istringstream in(input);
  std::ostringstream out, error;
  const int code = llm::RunCli(arguments, in, out, error);
  return {code, out.str(), error.str()};
}

std::string Join(const std::vector<int>& tokens) {
  std::string text;
  for (const int token : tokens) text += (text.empty() ? "" : " ") + std::to_string(token);
  return text;
}

// Each prompt runs on its own thread with one shared model, so this also looks for data races.
TEST(Cli, AnswersEachPromptInOrder) {
  const auto expected = ExpectedAnswers();
  const std::string prompt = Join(expected["prompt"]), answer = Join(expected["greedy"]);
  const std::string other = Join(expected["tokens"]);

  const Result alone = Run({kTinyModel.string(), "32"}, other + "\n");
  const Result together = Run({kTinyModel.string(), "32"}, prompt + "\n" + other + "\n" + prompt + "\n");

  EXPECT_EQ(together.error, "");
  EXPECT_EQ(together.code, 0);
  EXPECT_EQ(together.out, answer + "\n" + alone.out + answer + "\n");
}

TEST(Cli, WritesLogits) {
  const auto path = std::filesystem::path(testing::TempDir()) / "cli_logits.bin";

  const Result result = Run({kTinyModel.string(), "3", path.string()}, "1 2\n5\n");

  EXPECT_EQ(result.code, 0) << result.error;
  EXPECT_EQ(std::filesystem::file_size(path), 2 * 3 * 41 * sizeof(float));
  std::filesystem::remove(path);
}

TEST(Cli, ExplainsMistakes) {
  const std::string model = kTinyModel.string();
  EXPECT_NE(Run({}, "").error.find("usage"), std::string::npos);
  EXPECT_EQ(Run({}, "").code, 2);
  EXPECT_EQ(Run({model, "1", "a", "b"}, "1").code, 2);
  EXPECT_NE(Run({"/nowhere", "1"}, "1").error.find("/nowhere"), std::string::npos);
  EXPECT_EQ(Run({"/nowhere", "1"}, "1").code, 1);
  EXPECT_NE(Run({model, "many"}, "1").error.find("many"), std::string::npos);
  EXPECT_NE(Run({model, "-1"}, "1").error.find("-1"), std::string::npos);
  EXPECT_NE(Run({model, "1"}, "1 two").error.find("1 two"), std::string::npos);
  EXPECT_NE(Run({model, "1"}, "99").error.find("99"), std::string::npos);
  EXPECT_NE(Run({model, "1", "/nowhere/logits"}, "1").error.find("/nowhere/logits"), std::string::npos);
}

}  // namespace
