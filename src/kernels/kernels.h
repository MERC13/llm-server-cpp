#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <new>
#include <span>
#include <string>
#include <vector>

// The math the model is built from. Every matrix is stored row by row.
namespace llm {

// Makes a list start at a multiple of 64 bytes, which is the size of a cache line and of an AVX-512 register.
// Otherwise, most loads touch two lines, and reading a prompt takes up to 30% longer.
template <typename T>
struct CacheAligned {
  using value_type = T;
  static constexpr std::align_val_t kAlignment{64};

  CacheAligned() = default;
  template <typename Other>
  explicit CacheAligned(const CacheAligned<Other>& /*other*/) {}
  T* allocate(std::size_t count) { return static_cast<T*>(::operator new(count * sizeof(T), kAlignment)); }
  void deallocate(T* list, std::size_t /*count*/) { ::operator delete(list, kAlignment); }
  bool operator==(const CacheAligned&) const = default;
};
using Floats = std::vector<float, CacheAligned<float>>;  // For everything that goes into a multiplication.
// The bits of 16-bit floats (IEEE's binary16). They keep 11 binary digits instead of 24.
using Halves = std::vector<std::uint16_t, CacheAligned<std::uint16_t>>;

float Dot(const float* a, const float* b, std::size_t size);

// Versions of the matrix multiplication and the conversions. The scalar one is the reference for the other, and
// both give exactly the same results.
enum class Kernel : std::uint8_t { kScalar, kAvx512 };
std::map<std::string, Kernel> SupportedKernels();  // The ones this processor can run, by name.
Kernel BestKernel();

// outputs[input][row] = dot(matrix[row], inputs[input]), where every row and input has `columns` values.
struct Product {
  std::span<const float> matrix, inputs;
  std::span<float> outputs;
  std::size_t columns;
  // Distance between the results of one input and those of the next. By default, there are no gaps.
  std::size_t output_step = outputs.size() / (inputs.size() / columns);
};
// Fills in the results of the rows from first_row up to, but not including, last_row.
void Multiply(Kernel kernel, const Product& p, std::size_t first_row, std::size_t last_row);

// Returns the largest absolute value, or NaN if there is one. The bits of positive floats are in the same order as
// their values, with NaN above everything else.
inline float LargestMagnitude(std::span<const float> x) {
  std::uint32_t largest = 0;
  for (const float value : x) largest = std::max(largest, std::bit_cast<std::uint32_t>(std::abs(value)));
  return std::bit_cast<float>(largest);
}

// Turns scores into probabilities, in place.
void Softmax(std::span<float> x);

// Scales x to a root mean square of about 1, then multiplies by the learned weights.
void RmsNorm(std::span<const float> weight, float epsilon, std::span<const float> x, std::span<float> out);

// Rounds to the nearest 16-bit float, or to the even one of two that are equally near. From 65,520 up, that's infinity.
void Narrow(Kernel kernel, std::span<const float> numbers, std::span<std::uint16_t> halves);
void Widen(Kernel kernel, std::span<const std::uint16_t> halves, std::span<float> numbers);

// Converts little-endian BF16, which is the upper half of a 32-bit float.
void WidenBf16(std::span<const std::byte> bf16, std::span<float> out);

}  // namespace llm
