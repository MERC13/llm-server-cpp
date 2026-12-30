#include "options.h"

#include <algorithm>
#include <map>
#include <thread>

namespace llm {
namespace {

Kernel ParseKernel(const std::string& name) {
  const std::map<std::string, Kernel> kernels = SupportedKernels();
  const auto found = kernels.find(name);
  if (found == kernels.end()) throw std::invalid_argument("this processor has no kernel called '" + name + "'");
  return found->second;
}

}  // namespace

std::size_t ParseBetween(const std::string& text, std::size_t low, std::size_t high) {
  const auto number = ParseNumber<std::size_t>(text);
  if (number < low || number > high) {
    throw std::invalid_argument(text + " is not between " + std::to_string(low) + " and " + std::to_string(high));
  }
  return number;
}

std::string OptionValue(std::span<const char* const> arguments, std::size_t& i) {
  const std::string name = arguments[i], value = ++i < arguments.size() ? arguments[i] : "";
  if (value.empty()) throw std::invalid_argument(name + " needs a value");
  return value;
}

// Two threads on the same core compete for its vector units, so by default each core gets one. This
// assumes two hardware threads per core.
ComputeOptions::ComputeOptions() : threads(std::max(1u, std::thread::hardware_concurrency() / 2)) {}

bool ParseComputeOption(const std::string& name, const std::function<std::string()>& value, ComputeOptions& options) {
  if (name == "--threads") {
    options.threads = ParseBetween(value(), 1, 256);
  } else if (name == "--block") {
    options.block = ParseNumber<std::size_t>(value());
  } else if (name == "--kernel") {
    options.kernel = ParseKernel(value());
  } else if (name == "--bits") {
    const std::map<std::string, WeightBits> formats = {{"4", WeightBits::k4}, {"8", WeightBits::k8}, {"32", WeightBits::k32}};
    const std::string bits = value();
    const auto found = formats.find(bits);
    if (found == formats.end()) throw std::invalid_argument("--bits is 4, 8 or 32, not " + bits);
    options.bits = found->second;
  } else {
    return false;
  }
  return true;
}

}  // namespace llm
