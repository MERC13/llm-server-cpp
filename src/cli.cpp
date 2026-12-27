#include "cli.h"

#include <charconv>
#include <exception>
#include <fstream>
#include <future>
#include <istream>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "model/model.h"

namespace llm {
namespace {

template <typename Number>
Number ParseNumber(const std::string& text) {
  Number number{};
  const char* end = text.data() + text.size();
  const auto [stop, problem] = std::from_chars(text.data(), end, number);
  if (problem != std::errc() || stop != end) throw std::invalid_argument("'" + text + "' is not a usable number");
  return number;
}

std::vector<int> ParsePrompt(const std::string& line) {
  std::istringstream words(line);
  std::vector<int> tokens;
  for (std::string word; words >> word;) tokens.push_back(ParseNumber<int>(word));
  return tokens;
}

// Answers one prompt, saving the scores to `path` unless it's empty.
std::vector<int> Answer(const Model& model, const std::vector<int>& prompt, std::size_t count, const std::string& path) {
  if (path.empty()) return Generate(model, prompt, count);
  std::ofstream scores(path, std::ios::binary);
  std::vector<int> tokens = Generate(model, prompt, count, &scores);
  scores.flush();
  if (!scores) throw std::runtime_error("cannot write " + path);
  return tokens;
}

void Run(std::span<const char* const> arguments, std::istream& in, std::ostream& out) {
  const Model model = Model::Load(arguments[1]);
  const auto count = ParseNumber<std::size_t>(arguments[2]);
  std::vector<std::future<std::vector<int>>> answers;
  for (std::string line; std::getline(in, line);) {
    const std::string path = arguments.size() == 4 ? arguments[3] + std::to_string(answers.size()) : "";
    answers.push_back(std::async(std::launch::async, [&model, prompt = ParsePrompt(line), count, path] {
      return Answer(model, prompt, count, path);
    }));
  }
  for (std::future<std::vector<int>>& answer : answers) {
    const char* separator = "";
    for (const int token : answer.get()) {
      out << separator << token;
      separator = " ";
    }
    out << "\n";
  }
  out.flush();
  if (!out) throw std::runtime_error("cannot write the answers");
}

}  // namespace

int RunCli(std::span<const char* const> arguments, std::istream& in, std::ostream& out, std::ostream& error) {
  if (arguments.size() != 3 && arguments.size() != 4) {
    error << "usage: llm <model folder> <tokens to generate> [prefix for score files] < prompts\n";
    return 2;
  }
  try {
    Run(arguments, in, out);
    return 0;
  } catch (const std::exception& problem) {
    error << "error: " << problem.what() << "\n";
    return 1;
  }
}

}  // namespace llm
