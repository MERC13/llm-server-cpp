#include "kernels/kernels.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace llm {

float Dot(const float* a, const float* b, std::size_t size) {
  // The same steps in the same order as the AVX-512 kernel, so both give exactly the same result: 16 running
  // sums, one rounding for each multiplication with its addition, and then halves that are added to each other.
  // That also loses less to rounding than a single sum.
  constexpr std::size_t kLanes = 16;
  std::array<float, kLanes> sums{};
  const std::size_t left = size % kLanes, end = size - left;
  for (std::size_t i = 0; i < end; i += kLanes) {
    for (std::size_t lane = 0; lane < kLanes; ++lane) sums[lane] = std::fma(a[i + lane], b[i + lane], sums[lane]);
  }
  for (std::size_t lane = 0; lane < left; ++lane) sums[lane] = std::fma(a[end + lane], b[end + lane], sums[lane]);
  for (std::size_t half = kLanes / 2; half != 0; half /= 2) {
    for (std::size_t lane = 0; lane < half; ++lane) sums[lane] += sums[lane + half];
  }
  return sums[0];
}

void Softmax(std::span<float> x) {
  // exp() of a large score overflows, so shift every score to make the largest one 0.
  const float largest = *std::max_element(x.begin(), x.end());
  float total = 0.0f;
  for (float& value : x) {
    value = std::exp(value - largest);
    total += value;
  }
  for (float& value : x) value /= total;
}

void RmsNorm(std::span<const float> weight, float epsilon, std::span<const float> x, std::span<float> out) {
  const float mean_square = Dot(x.data(), x.data(), x.size()) / static_cast<float>(x.size());
  const float scale = 1.0f / std::sqrt(mean_square + epsilon);
  for (std::size_t i = 0; i < x.size(); ++i) out[i] = x[i] * scale * weight[i];
}

void WidenBf16(std::span<const std::byte> bf16, std::span<float> out) {
  const std::byte* next = bf16.data();
  for (float& value : out) {
    std::uint16_t bits{};
    std::memcpy(&bits, next, sizeof(bits));  // The file doesn't promise any alignment.
    value = std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    next += sizeof(bits);
  }
}

void NarrowToBf16(std::span<const float> numbers, std::span<std::uint16_t> bf16) {
  for (std::size_t i = 0; i < numbers.size(); ++i) {
    const auto bits = std::bit_cast<std::uint32_t>(numbers[i]);
    // Adds almost half of the last digit that stays, and the rest of that half if this digit is odd. In some NaNs,
    // the addition would run over and leave a normal number.
    const std::uint32_t rounded = (bits + 0x7FFF + (bits >> 16 & 1)) >> 16;
    bf16[i] = static_cast<std::uint16_t>(std::isnan(numbers[i]) ? 0x7FC0 : rounded);
  }
}

}  // namespace llm
