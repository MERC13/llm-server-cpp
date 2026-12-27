#include <immintrin.h>

#include <cstddef>

#include "kernels/kernels.h"

// The attribute builds these functions for AVX-512 whatever the rest of the program is built for, so
// the sanitizer builds test the same code. Only a processor that has AVX-512 can run them.
#define LLM_AVX512 __attribute__((target("avx512f")))

namespace llm {
namespace {

constexpr std::size_t kLanes = 16;  // Floats in one AVX-512 register.

// Multiplies kRows rows with kInputs inputs at once, so each value loaded is used several times.
// Each result has its own 16 running sums and adds in the same order whatever the tile's size, so
// tiles of different sizes give identical bits.
template <std::size_t kRows, std::size_t kInputs>
LLM_AVX512 void Tile(const Product& p, std::size_t first_row, std::size_t first_input, std::size_t rows) {
  const std::size_t columns = p.columns;
  const float* matrix = p.matrix.data() + first_row * p.row_step;
  const float* inputs = p.inputs.data() + first_input * columns;
  float* out = p.outputs.data() + first_input * rows + first_row;
  __m512 sums[kInputs][kRows];
  for (auto& input : sums) {
    for (__m512& sum : input) sum = _mm512_setzero_ps();
  }
  const std::size_t left = columns % kLanes, end = columns - left;
  for (std::size_t i = 0; i != end; i += kLanes) {
    __m512 row[kRows];
    for (std::size_t r = 0; r < kRows; ++r) row[r] = _mm512_loadu_ps(matrix + r * p.row_step + i);
    for (std::size_t n = 0; n < kInputs; ++n) {
      const __m512 input = _mm512_loadu_ps(inputs + n * columns + i);
      for (std::size_t r = 0; r < kRows; ++r) sums[n][r] = _mm512_fmadd_ps(row[r], input, sums[n][r]);
    }
  }
  if (left != 0) {
    // Loads only the values that are left over and fills the other lanes with zeros.
    const auto mask = static_cast<__mmask16>((1u << left) - 1u);
    for (std::size_t n = 0; n < kInputs; ++n) {
      const __m512 input = _mm512_maskz_loadu_ps(mask, inputs + n * columns + end);
      for (std::size_t r = 0; r < kRows; ++r) {
        const __m512 row = _mm512_maskz_loadu_ps(mask, matrix + r * p.row_step + end);
        sums[n][r] = _mm512_fmadd_ps(row, input, sums[n][r]);
      }
    }
  }
  for (std::size_t n = 0; n < kInputs; ++n) {
    for (std::size_t r = 0; r < kRows; ++r) out[n * rows + r] = _mm512_reduce_add_ps(sums[n][r]);
  }
}

// `rows` is how many rows the whole matrix has. The sizes are fixed when compiling, so that all the
// sums stay in registers: 4 x 6 sums, 4 rows and 1 input fit in the 32 there are.
template <std::size_t kRows>
void MultiplyRows(const Product& p, std::size_t row, std::size_t rows) {
  const std::size_t inputs = p.inputs.size() / p.columns;
  for (std::size_t n = 0; n < inputs; n += 6) {
    switch (inputs - n) {
      case 1: Tile<kRows, 1>(p, row, n, rows); break;
      case 2: Tile<kRows, 2>(p, row, n, rows); break;
      case 3: Tile<kRows, 3>(p, row, n, rows); break;
      case 4: Tile<kRows, 4>(p, row, n, rows); break;
      case 5: Tile<kRows, 5>(p, row, n, rows); break;
      default: Tile<kRows, 6>(p, row, n, rows);
    }
  }
}

bool HasAvx512() { return __builtin_cpu_supports("avx512f"); }

}  // namespace

std::map<std::string, Kernel> SupportedKernels() {
  std::map<std::string, Kernel> kernels = {{"scalar", Kernel::kScalar}};
  if (HasAvx512()) kernels.emplace("avx512", Kernel::kAvx512);
  return kernels;
}

Kernel BestKernel() { return HasAvx512() ? Kernel::kAvx512 : Kernel::kScalar; }

void Multiply(Kernel kernel, const Product& p, std::size_t first_row, std::size_t last_row) {
  const std::size_t inputs = p.inputs.size() / p.columns, rows = p.outputs.size() / inputs;
  if (kernel == Kernel::kAvx512) {
    for (std::size_t row = first_row; row < last_row; row += 4) {
      switch (last_row - row) {
        case 1: MultiplyRows<1>(p, row, rows); break;
        case 2: MultiplyRows<2>(p, row, rows); break;
        case 3: MultiplyRows<3>(p, row, rows); break;
        default: MultiplyRows<4>(p, row, rows);
      }
    }
    return;
  }
  for (std::size_t row = first_row; row < last_row; ++row) {
    for (std::size_t n = 0; n < inputs; ++n) {
      p.outputs[n * rows + row] = Dot(&p.matrix[row * p.row_step], &p.inputs[n * p.columns], p.columns);
    }
  }
}

}  // namespace llm
