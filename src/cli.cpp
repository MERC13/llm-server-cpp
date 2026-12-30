#include "cli.h"

#include <chrono>
#include <exception>
#include <fstream>
#include <iomanip>
#include <istream>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "model/model.h"
#include "options.h"

namespace llm {
namespace {

std::vector<int> ParsePrompt(const std::string& line) {
  std::istringstream words(line);
  std::vector<int> tokens;
  for (std::string word; words >> word;) tokens.push_back(ParseNumber<int>(word));
  return tokens;
}

struct Options {
  std::string folder;
  std::size_t count;  // Of tokens to generate, or 0 to print how likely the prompts are.
  std::string score_prefix;
  bool stats = false;
  ComputeOptions compute;
};

Options ParseOptions(std::span<const char* const> arguments) {
  const std::string task = arguments[2];
  Options options{.folder = arguments[1], .count = 0, .score_prefix = "", .compute = {}};
  if (task != "likelihood") {
    options.count = ParseNumber<std::size_t>(task);
    if (options.count == 0) throw std::invalid_argument("0 tokens to generate leaves nothing to do");
  }
  for (std::size_t i = 3; i < arguments.size(); ++i) {
    const std::string name = arguments[i];
    const auto value = [&] { return OptionValue(arguments, i); };
    if (name == "--stats") {
      options.stats = true;
    } else if (name == "--scores") {
      options.score_prefix = value();
    } else if (!ParseComputeOption(name, value, options.compute)) {
      throw std::invalid_argument("there is no option called '" + name + "'");
    }
  }
  if (options.count == 0 && !options.score_prefix.empty()) throw std::invalid_argument("--scores needs tokens to generate");
  return options;
}

double SecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void Run(const Options& options, std::istream& in, std::ostream& out, std::ostream& error) {
  const auto start = std::chrono::steady_clock::now();
  const Model model = Model::Load(options.folder, options.compute.bits);
  if (options.stats) {
    error << "threads=" << options.compute.threads << " block=" << options.compute.block << " load_seconds=" << SecondsSince(start)
          << "\n";
  }
  Workers workers(options.compute.threads);
  const Compute compute{.workers = workers, .kernel = options.compute.kernel, .block = options.compute.block};

  std::size_t number = 0;
  if (options.count == 0) {
    std::vector<std::vector<int>> texts;
    for (std::string line; std::getline(in, line);) texts.push_back(ParsePrompt(line));
    number = texts.size();
    out << std::setprecision(10);
    for (const std::vector<double>& likelihoods : LogLikelihoods(model, texts, compute)) {
      for (const double likelihood : likelihoods) out << likelihood << " ";
      out << "\n";
    }
  }
  for (std::string line; std::getline(in, line); ++number) {  // Nothing is left if the texts were scored.
    const std::vector<int> prompt = ParsePrompt(line);
    const std::string path = options.score_prefix + std::to_string(number);
    std::ofstream file;
    if (!options.score_prefix.empty()) file.open(path, std::ios::binary);

    const auto began = std::chrono::steady_clock::now();
    std::vector<double> times;
    Generate(model, prompt, options.count, compute, [&](int token, std::span<const float> scores) {
      out << (times.empty() ? "" : " ") << token;
      times.push_back(SecondsSince(began));
      if (file.is_open()) {
        const auto bytes = std::as_bytes(scores);
        file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
      }
      return true;
    });
    out << "\n";
    file.flush();
    if (!file) throw std::runtime_error("cannot write " + path);
    if (options.stats) {
      error << "prompt_tokens=" << prompt.size() << " first_token_seconds=" << times.front()
            << " tokens=" << times.size() << " last_token_seconds=" << times.back() << "\n";
    }
  }
  if (number == 0) throw std::invalid_argument("there are no prompts to read");
  out.flush();
  if (!out) throw std::runtime_error("cannot write the answers");
}

}  // namespace

int RunCli(std::span<const char* const> arguments, std::istream& in, std::ostream& out, std::ostream& error) {
  if (arguments.size() < 3) {
    error << "usage: llm <model folder> <tokens to generate>|likelihood [--scores <prefix>] [--threads <number>]\n"
             "           [--kernel scalar|avx512] [--block <tokens>] [--bits 4|8|32] [--stats] < prompts\n";
    return 2;
  }
  try {
    Run(ParseOptions(arguments), in, out, error);
    return 0;
  } catch (const std::exception& problem) {
    error << "error: " << problem.what() << "\n";
    return 1;
  }
}

}  // namespace llm
