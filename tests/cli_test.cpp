#include "cli.h"

#include <gtest/gtest.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "kernels/kernels.h"
#include "model/model.h"
#include "tiny_model.h"

namespace {

struct Result {
  int code;
  std::string out;
  std::string error;
};

// Adds "--threads 2" to a full command, because more would only slow this tiny model down, and "--bits 32",
// because most expected answers come from the original weights.
Result RunProgram(std::vector<std::string> arguments, const std::string& input) {
  if (arguments.size() >= 2) arguments.insert(arguments.begin() + 2, {"--threads", "2", "--bits", "32"});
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

TEST(Cli, OptionsDoNotChangeTheAnswer) {
  const auto expected = ExpectedAnswers();
  const std::string model = kTinyModel.string(), prompt = Join(expected["prompt"]);
  const std::string answer = Join(expected["greedy"]) + "\n";
  for (const std::vector<std::string>& options : std::vector<std::vector<std::string>>{
           {"--threads", "1"}, {"--threads", "3"}, {"--block", "1"}, {"--block", "3"}}) {
    std::vector<std::string> arguments = {model, "32"};
    arguments.insert(arguments.end(), options.begin(), options.end());
    const Result result = RunProgram(arguments, prompt);
    EXPECT_EQ(result.out, answer) << options[0] << " " << options[1] << ": " << result.error;
  }
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    EXPECT_EQ(RunProgram({model, "32", "--kernel", name}, prompt).out, answer) << name;
  }
}

TEST(Cli, RoundsTheWeightsTo8BitsUnlessToldOtherwise) {
  const std::string model = kTinyModel.string();
  const std::string exact = Join(ExpectedAnswers()["greedy"]) + "\n", rounded = Join(ExpectedEightBitAnswers()["greedy"]) + "\n";
  ASSERT_NE(exact, rounded);
  for (const auto& [options, expected] : std::vector<std::pair<std::vector<const char*>, std::string>>{
           {{}, rounded}, {{"--bits", "8"}, rounded}, {{"--bits", "32"}, exact}}) {
    std::vector<const char*> command = {"llm", model.c_str(), "32", "--threads", "2"};
    command.insert(command.end(), options.begin(), options.end());
    std::istringstream in(Join(ExpectedAnswers()["prompt"]));
    std::ostringstream out, error;
    EXPECT_EQ(llm::RunCli(command, in, out, error), 0) << error.str();
    EXPECT_EQ(out.str(), expected);
  }
}

TEST(Cli, PrintsHowLikelyEachTokenOfATextIs) {
  const std::vector<std::vector<int>> texts = {{5, 9, 2}, {7}, {40, 0, 12, 7}};
  std::string input;
  for (const std::vector<int>& text : texts) input += Join(text) + "\n";

  llm::Workers workers(2);
  for (const auto& [name, bits] : {std::pair("32", llm::WeightBits::k32), {"8", llm::WeightBits::k8}}) {
    const Result result = RunProgram({kTinyModel.string(), "likelihood", "--bits", name}, input);

    EXPECT_EQ(result.error, "");
    EXPECT_EQ(result.code, 0);
    const auto expected = llm::LogLikelihoods(llm::Model::Load(kTinyModel, bits), texts, {.workers = workers});
    std::istringstream lines(result.out);
    std::string line;
    for (const std::vector<double>& likelihoods : expected) {
      ASSERT_TRUE(std::getline(lines, line));
      std::istringstream numbers(line);
      for (const double likelihood : likelihoods) {
        double found{};
        ASSERT_TRUE(numbers >> found);
        EXPECT_NEAR(found, likelihood, 1e-8) << name << " bits";
      }
      EXPECT_FALSE(numbers >> line);
    }
    EXPECT_FALSE(std::getline(lines, line));
  }
}

TEST(Cli, AcceptsTheMostThreadsAndTheDefault) {
  const Result result = RunProgram({kTinyModel.string(), "1", "--threads", "256"}, "1");
  EXPECT_EQ(result.code, 0) << result.error;

  std::istringstream in("1");
  std::ostringstream out, error;
  const std::string model = kTinyModel.string();
  EXPECT_EQ(llm::RunCli(std::vector<const char*>{"llm", model.c_str(), "1"}, in, out, error), 0) << error.str();
  EXPECT_EQ(out.str(), result.out);
}

TEST(Cli, ReportsTimesWhenAsked) {
  const Result result = RunProgram({kTinyModel.string(), "3", "--stats"}, "1 2 3 4\n5\n");

  EXPECT_EQ(result.code, 0);
  const std::string time = "([0-9.e-]+)";
  const std::regex expected("threads=2 block=96 load_seconds=" + time + "\n" +
                            "prompt_tokens=4 first_token_seconds=" + time + " tokens=3 last_token_seconds=" + time +
                            "\nprompt_tokens=1 first_token_seconds=" + time + " tokens=3 last_token_seconds=" + time +
                            "\n");
  std::smatch times;
  ASSERT_TRUE(std::regex_match(result.error, times, expected)) << result.error;
  EXPECT_LT(std::stod(times[2]), std::stod(times[3]));
  EXPECT_LT(std::stod(times[4]), std::stod(times[5]));
}

// Two threads on one core would compete for its vector units. Linux knows how many cores there are.
TEST(Cli, UsesOneThreadPerCoreByDefault) {
  std::ifstream file("/proc/cpuinfo");
  const std::string info{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  std::smatch cores;
  ASSERT_TRUE(std::regex_search(info, cores, std::regex("cpu cores\\s*: ([0-9]+)")));

  std::istringstream in("1");
  std::ostringstream out, error;
  const std::string model = kTinyModel.string();
  EXPECT_EQ(llm::RunCli(std::vector<const char*>{"llm", model.c_str(), "1", "--stats"}, in, out, error), 0);
  EXPECT_EQ(error.str().find("threads=" + cores[1].str() + " "), 0u) << error.str();
}

// The process number keeps test runs that happen at the same time apart.
std::string TempPrefix(const std::string& name) {
  return (std::filesystem::path(testing::TempDir()) / (std::to_string(getpid()) + "_" + name + ".")).string();
}

TEST(Cli, WritesScoresForEachPrompt) {
  const std::string prefix = TempPrefix("scores");

  const Result result = RunProgram({kTinyModel.string(), "3", "--scores", prefix}, "1 2\n5\n");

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
  EXPECT_NE(RunProgram({kTinyModel.string(), "1", "--scores", prefix}, "1").error.find("cannot write"), std::string::npos);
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
  EXPECT_EQ(RunProgram({model}, "1").code, 2);
  for (const std::vector<std::string>& options : std::vector<std::vector<std::string>>{
           {"extra"}, {"--unknown"}, {"--threads"}, {"--threads", "0"}, {"--threads", "257"}, {"--threads", "x"},
           {"--block", "0"}, {"--kernel", "gpu"}, {"--stats", "extra"}, {"--bits", "16"}, {"--bits"}}) {
    std::vector<std::string> arguments = {model, "1"};
    arguments.insert(arguments.end(), options.begin(), options.end());
    const Result result = RunProgram(arguments, "1");
    EXPECT_NE(result.code, 0) << options[0];
    EXPECT_NE(result.error.find(options.back()), std::string::npos) << result.error;
    EXPECT_EQ(result.out, "");
  }
  EXPECT_NE(RunProgram({model, "1", "--scores", ""}, "1").error.find("--scores needs a value"), std::string::npos);
  EXPECT_NE(RunProgram({model, "likelihood", "--scores", "x"}, "1 2").error.find("--scores"), std::string::npos);
  EXPECT_NE(RunProgram({model, "likelihood"}, "").error.find("no prompts"), std::string::npos);
  EXPECT_NE(RunProgram({model, "1"}, "").error.find("no prompts"), std::string::npos);
  EXPECT_NE(RunProgram({model, "0"}, "1").error.find("0 tokens"), std::string::npos);
  EXPECT_NE(RunProgram({"/nowhere", "1"}, "1").error.find("/nowhere"), std::string::npos);
  EXPECT_EQ(RunProgram({"/nowhere", "1"}, "1").code, 1);
  EXPECT_NE(RunProgram({model, "many"}, "1").error.find("many"), std::string::npos);
  EXPECT_NE(RunProgram({model, "-1"}, "1").error.find("-1"), std::string::npos);
  EXPECT_NE(RunProgram({model, "3x"}, "1").error.find("3x"), std::string::npos);
  EXPECT_NE(RunProgram({model, "1"}, "1 two").error.find("two"), std::string::npos);
  EXPECT_NE(RunProgram({model, "1"}, "1 -").error.find("'-'"), std::string::npos);
  EXPECT_NE(RunProgram({model, "1"}, "1 99999999999").error.find("99999999999"), std::string::npos);
  EXPECT_NE(RunProgram({model, "1"}, "99").error.find("99"), std::string::npos);
  EXPECT_NE(RunProgram({model, "1", "--scores", "/nowhere/logits"}, "1").error.find("/nowhere/logits"), std::string::npos);
}

}  // namespace
