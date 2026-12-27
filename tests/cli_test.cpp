#include "cli.h"

#include <gtest/gtest.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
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

Result RunProgram(const std::vector<std::string>& arguments, const std::string& input) {
  std::istringstream in(input);
  std::ostringstream out, error;
  std::vector<const char*> argv = {"llm"};
  for (const std::string& argument : arguments) argv.push_back(argument.c_str());
  const int code = llm::RunCli(argv, in, out, error);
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

  const Result alone = RunProgram({kTinyModel.string(), "32"}, other + "\n");
  const Result together = RunProgram({kTinyModel.string(), "32"}, prompt + "\n" + other + "\n" + prompt + "\n");

  EXPECT_EQ(together.error, "");
  EXPECT_EQ(together.code, 0);
  EXPECT_EQ(together.out, answer + "\n" + alone.out + answer + "\n");
}

// The process number keeps test runs that happen at the same time apart.
std::string TempPrefix(const std::string& name) {
  return (std::filesystem::path(testing::TempDir()) / (std::to_string(getpid()) + "_" + name + ".")).string();
}

TEST(Cli, WritesScoresForEachPrompt) {
  const std::string prefix = TempPrefix("scores");

  const Result result = RunProgram({kTinyModel.string(), "3", prefix}, "1 2\n5\n");

  EXPECT_EQ(result.code, 0) << result.error;
  for (const char* number : {"0", "1"}) {
    EXPECT_EQ(std::filesystem::file_size(prefix + number), sizeof(float) * 3 * 41);
    std::filesystem::remove(prefix + number);
  }
}

// /dev/full accepts a file being opened and then fails every write, like a full disk.
TEST(Cli, NoticesAFullDisk) {
  const std::string prefix = TempPrefix("full");
  std::filesystem::create_symlink("/dev/full", prefix + "0");
  EXPECT_NE(RunProgram({kTinyModel.string(), "1", prefix}, "1").error.find("cannot write"), std::string::npos);
  std::filesystem::remove(prefix + "0");

  std::istringstream in("1");
  std::ofstream full("/dev/full");
  std::ostringstream error;
  const std::string model = kTinyModel.string();
  EXPECT_EQ(llm::RunCli(std::vector<const char*>{"llm", model.c_str(), "1"}, in, full, error), 1);
  EXPECT_NE(error.str().find("cannot write"), std::string::npos);
}

TEST(Cli, ExplainsMistakes) {
  const std::string model = kTinyModel.string();
  EXPECT_NE(RunProgram({}, "").error.find("usage"), std::string::npos);
  EXPECT_EQ(RunProgram({}, "").code, 2);
  EXPECT_EQ(RunProgram({model, "1", "a", "b"}, "1").code, 2);
  EXPECT_NE(RunProgram({"/nowhere", "1"}, "1").error.find("/nowhere"), std::string::npos);
  EXPECT_EQ(RunProgram({"/nowhere", "1"}, "1").code, 1);
  EXPECT_NE(RunProgram({model, "many"}, "1").error.find("many"), std::string::npos);
  EXPECT_NE(RunProgram({model, "-1"}, "1").error.find("-1"), std::string::npos);
  EXPECT_NE(RunProgram({model, "3x"}, "1").error.find("3x"), std::string::npos);
  EXPECT_NE(RunProgram({model, "1"}, "1 two").error.find("two"), std::string::npos);
  EXPECT_NE(RunProgram({model, "1"}, "1 -").error.find("'-'"), std::string::npos);
  EXPECT_NE(RunProgram({model, "1"}, "1 99999999999").error.find("99999999999"), std::string::npos);
  EXPECT_NE(RunProgram({model, "1"}, "99").error.find("99"), std::string::npos);
  EXPECT_NE(RunProgram({model, "1", "/nowhere/logits"}, "1").error.find("/nowhere/logits"), std::string::npos);
}

}  // namespace
