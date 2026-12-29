#include "kernels/rounded.h"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

#define LLM_AVX512_VNNI __attribute__((target("avx512f,avx512vnni")))

namespace llm {
namespace {

constexpr std::size_t kStripRows = EightBitMatrix::kStripRows;
constexpr std::int32_t kAdded = 128;  // To every number in a matrix. In 8 bits, that only flips the highest one.
using Numbers = std::array<std::int8_t, kSharingScale>;

// Rounds to a whole number, and from the middle between two to the even one. Floats around 1.5 x 2^23 have no room for
// digits after the point, so adding that number rounds, and the lowest bits then hold the result. Unlike std::lrint,
// this can be done for 16 values at once. NaN gives 0.
std::int8_t Nearest(float x) { return static_cast<std::int8_t>(std::bit_cast<std::int32_t>(x + 12582912.0f)); }

// Both of these round up to 32 values and return their scale. An infinite value or NaN makes the scale infinite or
// NaN, so nothing that is computed with it looks usable. They multiply before they divide, which is exact for weights
// from the file, so one in the middle between two numbers is always seen as that. If all values are zero, the
// division gives NaN, but the scale is zero then, so the numbers don't matter.
float RoundTo8Bits(std::span<const float> values, Numbers& numbers) {
  const float largest = LargestMagnitude(values);
  numbers = {};
  if (const float product = 127.0f * largest; !std::isfinite(product)) return product;
  for (std::size_t i = 0; i < values.size(); ++i) numbers[i] = Nearest(127.0f * values[i] / largest);
  return largest / 127.0f;
}

// The numbers go from -8 to 7. The value furthest from zero always gets -8, even if it's positive: the scale then has
// the other sign. With 7 as the largest number on both sides, all steps would be larger. If there are fewer than 32
// values, the other numbers keep what they had. They only get multiplied with zeros.
float RoundTo4Bits(std::span<const float> values, Numbers& numbers) {
  const float largest = LargestMagnitude(values);
  if (const float product = 8.0f * largest; !std::isfinite(product)) return product;
  const float furthest = *std::ranges::find(values, largest, [](float x) { return std::abs(x); });
  for (std::size_t i = 0; i < values.size(); ++i) {
    numbers[i] = std::min(Nearest(-8.0f * values[i] / furthest), std::int8_t{7});
  }
  return furthest / -8.0f;
}

// Returns the number for a column the way that the tile's scale needs it, so 16 times as large with 4 bits.
template <std::size_t kBits>
std::int32_t Number(const typename RoundedMatrix<kBits>::Tile& tile, std::size_t row, std::size_t column) {
  if constexpr (kBits == 8) {
    return tile.numbers[column / 4][row][column % 4] - kAdded;
  } else {
    const unsigned both = tile.numbers[column / 8][row][column % 4];
    return static_cast<std::int32_t>(column % 8 < 4 ? both % 16 * 16 : both / 16 * 16) - kAdded;
  }
}

template <std::size_t kBits>
float Dot(std::span<const typename RoundedMatrix<kBits>::Tile> tiles, std::size_t row, std::span<const EightBitInputs::Part> input) {
  float total = 0.0f;
  for (std::size_t t = 0; t < tiles.size(); ++t) {
    std::int32_t sum = 0;
    for (std::size_t i = 0; i < kSharingScale; ++i) sum += Number<kBits>(tiles[t], row, i) * input[t].numbers[i];
    // The sum of 32 products is small enough for a float to hold it exactly.
    total = std::fma(static_cast<float>(sum), tiles[t].scales[row] * input[t].scale, total);
  }
  return total;
}

// Loads the numbers of all rows for eight columns, four in each register.
template <std::size_t kBits>
LLM_AVX512_VNNI inline void LoadEight(const typename RoundedMatrix<kBits>::Tile& tile, std::size_t eight, __m512i (&numbers)[2]) {
  if constexpr (kBits == 8) {
    numbers[0] = _mm512_loadu_si512(&tile.numbers[2 * eight]);
    numbers[1] = _mm512_loadu_si512(&tile.numbers[2 * eight + 1]);
  } else {
    const __m512i both = _mm512_loadu_si512(&tile.numbers[eight]), upper_half = _mm512_set1_epi32(static_cast<int>(0xF0F0F0F0));
    numbers[0] = _mm512_and_si512(_mm512_slli_epi32(both, 4), upper_half);
    numbers[1] = _mm512_and_si512(both, upper_half);
  }
}

// Multiplies the 16 rows of a strip with kInputs inputs at once, so each number loaded is used several times.
template <std::size_t kBits, std::size_t kInputs>
LLM_AVX512_VNNI void MultiplyStrip(std::span<const typename RoundedMatrix<kBits>::Tile> tiles, const EightBitInputs& inputs,
                                   std::size_t first_input, float* out, std::size_t output_step, std::size_t rows) {
  const EightBitInputs::Part* parts[kInputs];
  __m512 totals[kInputs];
  for (std::size_t n = 0; n < kInputs; ++n) {
    parts[n] = inputs.Input(first_input + n).data();
    totals[n] = _mm512_setzero_ps();
  }
  for (std::size_t t = 0; t < tiles.size(); ++t) {
    __m512i sums[kInputs];
    for (std::size_t n = 0; n < kInputs; ++n) sums[n] = _mm512_set1_epi32(parts[n][t].correction);
    for (std::size_t eight = 0; eight < kSharingScale / 8; ++eight) {
      __m512i numbers[2];
      LoadEight<kBits>(tiles[t], eight, numbers);
      for (std::size_t half = 0; half < 2; ++half) {
        for (std::size_t n = 0; n < kInputs; ++n) {
          std::int32_t input{};
          std::memcpy(&input, &parts[n][t].numbers[8 * eight + 4 * half], sizeof(input));
          sums[n] = _mm512_dpbusd_epi32(sums[n], numbers[half], _mm512_set1_epi32(input));
        }
      }
    }
    const __m512 scales = _mm512_loadu_ps(tiles[t].scales.data());
    for (std::size_t n = 0; n < kInputs; ++n) {
      const __m512 scale = _mm512_mul_ps(scales, _mm512_set1_ps(parts[n][t].scale));
      totals[n] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sums[n]), scale, totals[n]);
    }
  }
  const auto mask = static_cast<__mmask16>((1u << rows) - 1u);
  for (std::size_t n = 0; n < kInputs; ++n) _mm512_mask_storeu_ps(out + n * output_step, mask, totals[n]);
}

}  // namespace

template <std::size_t kBits>
RoundedMatrix<kBits>::RoundedMatrix(std::size_t rows, std::size_t columns)
    : rows_(rows), columns_(columns), width_((columns + kSharingScale - 1) / kSharingScale), tiles_(strips() * width_) {}

template <std::size_t kBits>
void RoundedMatrix<kBits>::SetRow(std::size_t row, std::span<const float> values) {
  Numbers numbers{};
  for (std::size_t t = 0; t < width_; ++t) {
    Tile& tile = tiles_[row / kStripRows * width_ + t];
    const std::size_t lane = row % kStripRows, start = t * kSharingScale;
    const std::span<const float> part = values.subspan(start, std::min(kSharingScale, columns_ - start));
    if constexpr (kBits == 8) {
      tile.scales[lane] = RoundTo8Bits(part, numbers);
      for (std::size_t i = 0; i < kSharingScale; ++i) {
        tile.numbers[i / 4][lane][i % 4] = static_cast<std::uint8_t>(numbers[i] ^ kAdded);
      }
    } else {
      tile.scales[lane] = RoundTo4Bits(part, numbers) / 16.0f;
      for (std::size_t i = 0; i < kSharingScale / 2; ++i) {
        const std::size_t column = i / 4 * 8 + i % 4;
        // Each half gets 8 added, so 8 + 16 * 8 in total.
        tile.numbers[i / 4][lane][i % 4] = static_cast<std::uint8_t>(numbers[column] + 16 * numbers[column + 4] + 136);
      }
    }
  }
}

template <std::size_t kBits>
void RoundedMatrix<kBits>::GetRow(std::size_t row, std::span<float> values) const {
  const std::span<const Tile> tiles = Strip(row / kStripRows);
  const std::size_t lane = row % kStripRows;
  for (std::size_t i = 0; i < columns_; ++i) {
    const Tile& tile = tiles[i / kSharingScale];
    values[i] = static_cast<float>(Number<kBits>(tile, lane, i % kSharingScale)) * tile.scales[lane];
  }
}

void EightBitInputs::Set(std::span<const float> values, std::size_t columns, Workers& workers) {
  size_ = values.size() / columns;
  const std::size_t width = (columns + kSharingScale - 1) / kSharingScale;
  parts_.resize(size_ * width);
  workers.ForEach(parts_.size(), [&](std::size_t first, std::size_t last) {
    for (std::size_t i = first; i < last; ++i) {
      const std::size_t start = i % width * kSharingScale;
      const std::span<const float> input = values.subspan(i / width * columns, columns);
      Part& part = parts_[i];
      part.scale = RoundTo8Bits(input.subspan(start, std::min(kSharingScale, columns - start)), part.numbers);
      std::int32_t sum = 0;
      for (const std::int8_t number : part.numbers) sum += number;
      part.correction = -kAdded * sum;
    }
  });
}

template <std::size_t kBits>
void Multiply(Kernel kernel, const RoundedMatrix<kBits>& matrix, const EightBitInputs& inputs, std::span<float> outputs,
              std::size_t first_strip, std::size_t last_strip) {
  for (std::size_t strip = first_strip; strip < last_strip; ++strip) {
    const std::span<const typename RoundedMatrix<kBits>::Tile> tiles = matrix.Strip(strip);
    const std::size_t first_row = strip * kStripRows, rows = std::min(kStripRows, matrix.rows() - first_row);
    if (kernel == Kernel::kScalar) {
      for (std::size_t n = 0; n < inputs.size(); ++n) {
        for (std::size_t row = 0; row < rows; ++row) {
          outputs[n * matrix.rows() + first_row + row] = Dot<kBits>(tiles, row, inputs.Input(n));
        }
      }
    } else {
      for (std::size_t n = 0; n < inputs.size(); n += 8) {
        float* out = &outputs[n * matrix.rows() + first_row];
        switch (inputs.size() - n) {
          case 1: MultiplyStrip<kBits, 1>(tiles, inputs, n, out, matrix.rows(), rows); break;
          case 2: MultiplyStrip<kBits, 2>(tiles, inputs, n, out, matrix.rows(), rows); break;
          case 3: MultiplyStrip<kBits, 3>(tiles, inputs, n, out, matrix.rows(), rows); break;
          case 4: MultiplyStrip<kBits, 4>(tiles, inputs, n, out, matrix.rows(), rows); break;
          case 5: MultiplyStrip<kBits, 5>(tiles, inputs, n, out, matrix.rows(), rows); break;
          case 6: MultiplyStrip<kBits, 6>(tiles, inputs, n, out, matrix.rows(), rows); break;
          case 7: MultiplyStrip<kBits, 7>(tiles, inputs, n, out, matrix.rows(), rows); break;
          default: MultiplyStrip<kBits, 8>(tiles, inputs, n, out, matrix.rows(), rows);
        }
      }
    }
  }
}

template class RoundedMatrix<8>;
template class RoundedMatrix<4>;
template void Multiply(Kernel, const EightBitMatrix&, const EightBitInputs&, std::span<float>, std::size_t, std::size_t);
template void Multiply(Kernel, const FourBitMatrix&, const EightBitInputs&, std::span<float>, std::size_t, std::size_t);

}  // namespace llm
