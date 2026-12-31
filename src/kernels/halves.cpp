#include <immintrin.h>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

#include "kernels/kernels.h"

// Builds a function for AVX-512 whatever the rest of the program is built for. Only a processor that has it can
// run the function.
#define LLM_AVX512 __attribute__((target("avx512f")))

namespace llm {
namespace {

constexpr std::size_t kLanes = 16;  // Floats in one AVX-512 register.

// These convert as many numbers as fill whole registers, and return how many that were.
LLM_AVX512 std::size_t NarrowRegisters(std::span<const float> numbers, std::span<std::uint16_t> halves) {
  const std::size_t end = numbers.size() - numbers.size() % kLanes;
  for (std::size_t i = 0; i != end; i += kLanes) {
    const __m256i rounded = _mm512_cvtps_ph(_mm512_loadu_ps(&numbers[i]), _MM_FROUND_TO_NEAREST_INT);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(&halves[i]), rounded);
  }
  return end;
}
LLM_AVX512 std::size_t WidenRegisters(std::span<const std::uint16_t> halves, std::span<float> numbers) {
  const std::size_t end = halves.size() - halves.size() % kLanes;
  for (std::size_t i = 0; i != end; i += kLanes) {
    _mm512_storeu_ps(&numbers[i], _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&halves[i]))));
  }
  return end;
}

}  // namespace

void Narrow(Kernel kernel, std::span<const float> numbers, std::span<std::uint16_t> halves) {
  std::size_t i = kernel == Kernel::kAvx512 ? NarrowRegisters(numbers, halves) : 0;
  for (; i < numbers.size(); ++i) halves[i] = std::bit_cast<std::uint16_t>(static_cast<_Float16>(numbers[i]));
}

void Widen(Kernel kernel, std::span<const std::uint16_t> halves, std::span<float> numbers) {
  std::size_t i = kernel == Kernel::kAvx512 ? WidenRegisters(halves, numbers) : 0;
  for (; i < halves.size(); ++i) numbers[i] = static_cast<float>(std::bit_cast<_Float16>(halves[i]));
}

}  // namespace llm
