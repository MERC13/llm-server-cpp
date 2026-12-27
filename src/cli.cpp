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

std::size_t ParseCount(const std::string& text) {
  std::size_t count{};
  const char* end = text.data() + text.size();
  const auto [stop, problem] = std::from_chars(text.data(), end, count);
  if (problem != std::errc() || stop != end) throw std::invalid_argument("'" + text + "' is not a token count");
  return count;
}

std::vector<int> ParsePrompt(const std::string& line) {
  std::istringstream words(line);
  std::vector<int> tokens;
  for (int token = 0; words >> token;) tokens.push_back(token);
  if (!words.eof()) throw std::invalid_argument("'" + line + "' is not a list of token IDs");
  return tokens;
}

void Run(std::span<const char* const> arguments, std::istream& in, std::ostream& out) {
  const Model model = Model::Load(arguments[1]);
  const std::size_t count = ParseCount(arguments[2]);
  std::vector<std::future<Generation>> answers;
  for (std::string line; std::getline(in, line);) {
    answers.push_back(std::async(std::launch::async, [&model, count, prompt = ParsePrompt(line)] {
      return Generate(model, prompt, count);
    }));
  }

  std::ofstream logits;
  if (arguments.size() == 4) {
    logits.open(arguments[3], std::ios::binary);
    if (!logits) throw std::runtime_error(std::string("cannot write ") + arguments[3]);
  }
  for (std::future<Generation>& answer : answers) {
    const Generation result = answer.get();
    for (std::size_t i = 0; i < result.tokens.size(); ++i) out << (i == 0 ? "" : " ") << result.tokens[i];
    out << "\n";
    logits.write(reinterpret_cast<const char*>(result.logits.data()),
                 static_cast<std::streamsize>(result.logits.size() * sizeof(float)));
  }
}

}  // namespace

int RunCli(std::span<const char* const> arguments, std::istream& in, std::ostream& out, std::ostream& error) {
  if (arguments.size() != 3 && arguments.size() != 4) {
    error << "usage: llm <model folder> <tokens to generate> [file for logits] < prompts\n";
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
