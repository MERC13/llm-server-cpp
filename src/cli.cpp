#include "cli.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <exception>
#include <fstream>
#include <istream>
#include <map>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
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

struct Options {
  std::string folder;
  std::size_t count;
  std::string score_prefix;
  // Two threads on the same core compete for its vector units, so by default each core gets one. This
  // assumes two hardware threads per core.
  std::size_t threads = std::max(1u, std::thread::hardware_concurrency() / 2);
  Kernel kernel = BestKernel();
  std::size_t block = kDefaultBlock;
  bool stats = false;
};

std::size_t ParseBetween(const std::string& text, std::size_t low, std::size_t high) {
  const auto number = ParseNumber<std::size_t>(text);
  if (number < low || number > high) {
    throw std::invalid_argument(text + " is not between " + std::to_string(low) + " and " + std::to_string(high));
  }
  return number;
}

Kernel ParseKernel(const std::string& name) {
  const std::map<std::string, Kernel> kernels = SupportedKernels();
  const auto found = kernels.find(name);
  if (found == kernels.end()) throw std::invalid_argument("this processor has no kernel called '" + name + "'");
  return found->second;
}

Options ParseOptions(std::span<const char* const> arguments) {
  Options options{.folder = arguments[1], .count = ParseNumber<std::size_t>(arguments[2]), .score_prefix = ""};
  for (std::size_t i = 3; i < arguments.size(); ++i) {
    const std::string name = arguments[i];
    const auto value = [&]() -> std::string {
      const std::string text = ++i < arguments.size() ? arguments[i] : "";
      if (text.empty()) throw std::invalid_argument(name + " needs a value");
      return text;
    };
    if (name == "--stats") {
      options.stats = true;
    } else if (name == "--scores") {
      options.score_prefix = value();
    } else if (name == "--threads") {
      options.threads = ParseBetween(value(), 1, 256);
    } else if (name == "--block") {
      options.block = ParseNumber<std::size_t>(value());
    } else if (name == "--kernel") {
      options.kernel = ParseKernel(value());
    } else {
      throw std::invalid_argument("there is no option called '" + name + "'");
    }
  }
  return options;
}

double SecondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void Run(const Options& options, std::istream& in, std::ostream& out, std::ostream& error) {
  const auto start = std::chrono::steady_clock::now();
  const Model model = Model::Load(options.folder);
  if (options.stats) {
    error << "threads=" << options.threads << " block=" << options.block << " load_seconds=" << SecondsSince(start)
          << "\n";
  }
  Workers workers(options.threads);
  const Compute compute{.workers = workers, .kernel = options.kernel, .block = options.block};

  std::size_t number = 0;
  for (std::string line; std::getline(in, line); ++number) {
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
    });
    out << "\n";
    file.flush();
    if (!options.score_prefix.empty() && !file) throw std::runtime_error("cannot write " + path);
    if (options.stats && !times.empty()) {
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
    error << "usage: llm <model folder> <tokens to generate> [--scores <prefix>] [--threads <number>]\n"
             "           [--kernel scalar|avx512] [--block <tokens>] [--stats] < prompts\n";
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
