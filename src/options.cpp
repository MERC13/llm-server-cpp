#include "options.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <map>
#include <sstream>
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

std::size_t DefaultThreads(std::size_t processors, const std::string& limit) {
  // Two threads on the same core compete for its vector units. This assumes two hardware threads per core.
  std::size_t threads = processors / 2;
  // With more threads than a container may keep busy, Linux pauses all of them for most of the time. 16 threads on two
  // processors took 10 times as long as two.
  std::istringstream numbers(limit);
  std::uint64_t time{}, period{};
  if (numbers >> time >> period && period != 0) threads = std::min<std::size_t>(threads, time / period);
  return std::max<std::size_t>(threads, 1);
}

ComputeOptions::ComputeOptions() {
  std::string limit;
  std::getline(std::ifstream("/sys/fs/cgroup/cpu.max"), limit);
  threads = DefaultThreads(std::thread::hardware_concurrency(), limit);
}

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
