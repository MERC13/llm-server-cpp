#include "kernels/kernels.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace llm {

float Dot(const float* a, const float* b, std::size_t size) {
  // One running sum per lane lets the compiler use vector instructions without reordering any
  // additions, and it loses less to rounding than a single sum.
  constexpr std::size_t kLanes = 16;
  std::array<float, kLanes> sums{};
  std::size_t i = 0;
  for (; i + kLanes <= size; i += kLanes) {
    for (std::size_t lane = 0; lane < kLanes; ++lane) sums[lane] += a[i + lane] * b[i + lane];
  }
  float total = 0.0f;
  for (const float sum : sums) total += sum;
  for (; i < size; ++i) total += a[i] * b[i];
  return total;
}

void MatVec(std::span<const float> matrix, std::span<const float> x, std::span<float> y) {
  const float* row = matrix.data();
  for (float& value : y) {
    value = Dot(row, x.data(), x.size());
    row += x.size();
  }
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

}  // namespace llm
