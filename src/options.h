#pragma once

#include <charconv>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>

#include "model/model.h"

// Command-line options. All of these throw std::invalid_argument if the text is unusable.
namespace llm {

template <typename Number>
Number ParseNumber(const std::string& text) {
  Number number{};
  const char* end = text.data() + text.size();
  const auto [stop, problem] = std::from_chars(text.data(), end, number);
  if (problem != std::errc() || stop != end) throw std::invalid_argument("'" + text + "' is not a usable number");
  return number;
}

// Reads a whole number from `low` to `high`.
std::size_t ParseBetween(const std::string& text, std::size_t low, std::size_t high);

// Moves `i` from an option's name to its value, and returns the value.
std::string OptionValue(std::span<const char* const> arguments, std::size_t& i);

// Threads to use by default: one for each core, but at most as many as a container may keep busy. Linux says that in the
// file `limit`, such as "250000 100000" for two and a half processors. Without a usable file, there's no limit.
std::size_t DefaultThreads(std::size_t processors, const std::filesystem::path& limit);

// The options that both programs have.
struct ComputeOptions {
  ComputeOptions();
  std::size_t threads;
  Kernel kernel = BestKernel();
  std::size_t block = kDefaultBlock;
  WeightBits bits = WeightBits::k8;
};

// Handles --threads, --kernel, --block and --bits, and returns false for any other name. `value` returns the
// option's value.
bool ParseComputeOption(const std::string& name, const std::function<std::string()>& value, ComputeOptions& options);

}  // namespace llm
