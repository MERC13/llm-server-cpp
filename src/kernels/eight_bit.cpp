#include "kernels/eight_bit.h"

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

// Rounds up to 32 values to whole numbers from -127 to 127 and returns their scale. An infinite value or NaN
// makes the scale infinite or NaN, so nothing that is computed with it looks usable.
float Round(std::span<const float> values, std::array<std::int8_t, kSharingScale>& numbers) {
  const float largest = LargestMagnitude(values);
  numbers = {};
  if (const float product = 127.0f * largest; !std::isfinite(product)) return product;
  for (std::size_t i = 0; i < values.size(); ++i) {
    // Multiplying first is exact for weights from the file, so one in the middle between two numbers always goes
    // to the even one. Floats around 1.5 x 2^23 have no room for digits after the point, so adding that number
    // rounds, and the lowest bits then hold the result. Unlike std::lrint, this can be done for 16 values at once.
    // If all values are zero, this gives NaN, but the scale is zero then, so the numbers don't matter.
    numbers[i] = static_cast<std::int8_t>(std::bit_cast<std::int32_t>(127.0f * values[i] / largest + 12582912.0f));
  }
  return largest / 127.0f;
}

float Dot(std::span<const EightBitMatrix::Tile> tiles, std::size_t row, std::span<const EightBitInputs::Part> input) {
  float total = 0.0f;
  for (std::size_t t = 0; t < tiles.size(); ++t) {
    std::int32_t sum = input[t].correction;
    for (std::size_t i = 0; i < kSharingScale; ++i) sum += tiles[t].numbers[i / 4][row][i % 4] * input[t].numbers[i];
    // The sum of 32 products is small enough for a float to hold it exactly.
    total = std::fma(static_cast<float>(sum), tiles[t].scales[row] * input[t].scale, total);
  }
  return total;
}

// Multiplies the 16 rows of a strip with kInputs inputs at once, so each number loaded is used several times.
template <std::size_t kInputs>
LLM_AVX512_VNNI void MultiplyStrip(std::span<const EightBitMatrix::Tile> tiles, const EightBitInputs& inputs,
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
    for (std::size_t four = 0; four < kSharingScale / 4; ++four) {
      const __m512i numbers = _mm512_loadu_si512(&tiles[t].numbers[four]);
      for (std::size_t n = 0; n < kInputs; ++n) {
        std::int32_t input{};
        std::memcpy(&input, &parts[n][t].numbers[4 * four], sizeof(input));
        sums[n] = _mm512_dpbusd_epi32(sums[n], numbers, _mm512_set1_epi32(input));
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

EightBitMatrix::EightBitMatrix(std::size_t rows, std::size_t columns)
    : rows_(rows), columns_(columns), width_((columns + kSharingScale - 1) / kSharingScale), tiles_(strips() * width_) {}

void EightBitMatrix::SetRow(std::size_t row, std::span<const float> values) {
  std::array<std::int8_t, kSharingScale> numbers{};
  for (std::size_t t = 0; t < width_; ++t) {
    Tile& tile = tiles_[row / kStripRows * width_ + t];
    const std::size_t lane = row % kStripRows, start = t * kSharingScale;
    tile.scales[lane] = Round(values.subspan(start, std::min(kSharingScale, columns_ - start)), numbers);
    for (std::size_t i = 0; i < kSharingScale; ++i) {
      tile.numbers[i / 4][lane][i % 4] = static_cast<std::uint8_t>(numbers[i] ^ kAdded);
    }
  }
}

void EightBitMatrix::GetRow(std::size_t row, std::span<float> values) const {
  const std::span<const Tile> tiles = Strip(row / kStripRows);
  const std::size_t lane = row % kStripRows;
  for (std::size_t i = 0; i < columns_; ++i) {
    const Tile& tile = tiles[i / kSharingScale];
    const std::size_t place = i % kSharingScale;
    values[i] = static_cast<float>(tile.numbers[place / 4][lane][place % 4] - kAdded) * tile.scales[lane];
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
      part.scale = Round(input.subspan(start, std::min(kSharingScale, columns - start)), part.numbers);
      std::int32_t sum = 0;
      for (const std::int8_t number : part.numbers) sum += number;
      part.correction = -kAdded * sum;
    }
  });
}

void Multiply(Kernel kernel, const EightBitMatrix& matrix, const EightBitInputs& inputs, std::span<float> outputs,
              std::size_t first_strip, std::size_t last_strip) {
  for (std::size_t strip = first_strip; strip < last_strip; ++strip) {
    const std::span<const EightBitMatrix::Tile> tiles = matrix.Strip(strip);
    const std::size_t first_row = strip * kStripRows, rows = std::min(kStripRows, matrix.rows() - first_row);
    if (kernel == Kernel::kScalar) {
      for (std::size_t n = 0; n < inputs.size(); ++n) {
        for (std::size_t row = 0; row < rows; ++row) {
          outputs[n * matrix.rows() + first_row + row] = Dot(tiles, row, inputs.Input(n));
        }
      }
    } else {
      for (std::size_t n = 0; n < inputs.size(); n += 8) {
        float* out = &outputs[n * matrix.rows() + first_row];
        switch (inputs.size() - n) {
          case 1: MultiplyStrip<1>(tiles, inputs, n, out, matrix.rows(), rows); break;
          case 2: MultiplyStrip<2>(tiles, inputs, n, out, matrix.rows(), rows); break;
          case 3: MultiplyStrip<3>(tiles, inputs, n, out, matrix.rows(), rows); break;
          case 4: MultiplyStrip<4>(tiles, inputs, n, out, matrix.rows(), rows); break;
          case 5: MultiplyStrip<5>(tiles, inputs, n, out, matrix.rows(), rows); break;
          case 6: MultiplyStrip<6>(tiles, inputs, n, out, matrix.rows(), rows); break;
          case 7: MultiplyStrip<7>(tiles, inputs, n, out, matrix.rows(), rows); break;
          default: MultiplyStrip<8>(tiles, inputs, n, out, matrix.rows(), rows);
        }
      }
    }
  }
}

}  // namespace llm
