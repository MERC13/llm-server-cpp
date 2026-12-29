#include "kernels/eight_bit.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace {

using llm::EightBitInputs;
using llm::EightBitMatrix;

EightBitMatrix MakeMatrix(const std::vector<float>& values, std::size_t columns) {
  EightBitMatrix matrix(values.size() / columns, columns);
  for (std::size_t row = 0; row < matrix.rows(); ++row) matrix.SetRow(row, std::span(values).subspan(row * columns, columns));
  return matrix;
}

std::vector<float> Row(const EightBitMatrix& matrix, std::size_t row, std::size_t columns) {
  std::vector<float> values(columns);
  matrix.GetRow(row, values);
  return values;
}

std::vector<float> Multiply(llm::Kernel kernel, const EightBitMatrix& matrix, const std::vector<float>& x, std::size_t columns) {
  llm::Workers workers(2);
  EightBitInputs inputs;
  inputs.Set(x, columns, workers);
  std::vector<float> y(inputs.size() * matrix.rows(), -1.0f);
  llm::Multiply(kernel, matrix, inputs, y, 0, matrix.strips());
  return y;
}

// The largest of the 32 values gets the number 127, so here the scale is 0.5.
TEST(EightBit, RoundsToTheNearestNumber) {
  std::vector<float> values(32);
  values[0] = -63.5f;
  values[1] = 1.0f;
  values[2] = 1.2f;
  values[3] = 1.3f;
  values[4] = -1.3f;
  values[5] = 1.25f;  // Exactly between 1.0 and 1.5. An even number of halves wins.
  values[6] = 1.75f;
  values[31] = 63.4f;
  const EightBitMatrix matrix = MakeMatrix(values, 32);

  std::vector<float> expected(32);
  expected[0] = -63.5f;
  expected[1] = expected[2] = expected[5] = 1.0f;
  expected[3] = 1.5f;
  expected[4] = -1.5f;
  expected[6] = 2.0f;
  expected[31] = 63.5f;
  EXPECT_EQ(Row(matrix, 0, 32), expected);
}

// Weights in the file have few digits, so many are exactly half as large as another one.
TEST(EightBit, HalvesAlwaysGoToTheEvenNumber) {
  for (int n = 128; n < 256; ++n) {
    std::vector<float> values(32);
    values[0] = static_cast<float>(n) * 0.013671875f;  // 7/512, so everything here is exact.
    values[1] = values[0] / 2.0f;
    values[2] = -values[1];
    const std::vector<float> found = Row(MakeMatrix(values, 32), 0, 32);
    EXPECT_FLOAT_EQ(found[1], values[0] * 64 / 127) << n;  // 63.5 lies between 63 and 64.
    EXPECT_FLOAT_EQ(found[2], -values[0] * 64 / 127) << n;
  }
}

// Every row and every 32 columns have their own scale, so one large weight only costs its neighbours precision.
TEST(EightBit, ALargeValueOnlyAffectsTheOnesThatShareItsScale) {
  std::vector<float> values(210, 0.001f);
  values[70 + 40] = 1000.0f;
  const EightBitMatrix matrix = MakeMatrix(values, 70);
  for (std::size_t row = 0; row < 3; ++row) {
    const std::vector<float> found = Row(matrix, row, 70);
    for (std::size_t i = 0; i < 70; ++i) {
      const float expected = row == 1 && i / 32 == 1 ? (i == 40 ? 1000.0f : 0.0f) : 0.001f;
      EXPECT_FLOAT_EQ(found[i], expected) << row << ", " << i;
    }
  }
}

// With 127 as the largest of every 32 values, all scales are 1. Whole numbers then multiply and add without any
// rounding, so the results must be exact. Every shape that a loop treats differently is covered.
TEST(EightBit, MultiplyIsExactForWholeNumbersOfAnyShape) {
  for (const std::size_t columns : {1, 3, 4, 31, 32, 33, 64, 70}) {
    for (const std::size_t rows : {1, 15, 16, 17, 40}) {
      for (std::size_t inputs = 1; inputs <= 19; ++inputs) {
        std::vector<float> weights(rows * columns), x(inputs * columns);
        for (std::size_t i = 0; i < weights.size(); ++i) {
          weights[i] = i % columns % 32 == 0 ? 127.0f : static_cast<float>(i * 31 % 255) - 127.0f;
        }
        for (std::size_t i = 0; i < x.size(); ++i) {
          x[i] = i % columns % 32 == 0 ? -127.0f : static_cast<float>(i * 47 % 255) - 127.0f;
        }
        const EightBitMatrix matrix = MakeMatrix(weights, columns);
        ASSERT_EQ(matrix.rows(), rows);
        std::vector<float> expected(inputs * rows);
        for (std::size_t n = 0; n < inputs; ++n) {
          for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t i = 0; i < columns; ++i) expected[n * rows + row] += weights[row * columns + i] * x[n * columns + i];
          }
        }
        for (const auto& [name, kernel] : llm::SupportedKernels()) {
          ASSERT_EQ(Multiply(kernel, matrix, x, columns), expected)
              << name << ": " << rows << " rows, " << columns << " columns, " << inputs << " inputs";
        }
      }
    }
  }
}

// The scales fill one line of the processor's cache and the numbers eight, so every load is from a single line.
static_assert(sizeof(EightBitMatrix::Tile) == 64 + 512);

TEST(EightBit, StartsWithoutInputs) { EXPECT_EQ(EightBitInputs().size(), 0u); }

// The processor has a similar instruction that stops at the largest number it can hold.
TEST(EightBit, TheLargestNumbersDoNotOverflow) {
  constexpr std::size_t kColumns = 4864;
  for (const float a : {-1.0f, 1.0f}) {
    for (const float b : {-1.0f, 1.0f}) {
      const EightBitMatrix matrix = MakeMatrix(std::vector<float>(16 * kColumns, a * 127.0f), kColumns);
      for (const auto& [name, kernel] : llm::SupportedKernels()) {
        EXPECT_EQ(Multiply(kernel, matrix, std::vector<float>(kColumns, b * 127.0f), kColumns),
                  std::vector<float>(16, a * b * 127.0f * 127.0f * kColumns))
            << name;
      }
    }
  }
}

// Threads each take some of the strips, so a range must fill its own results and leave the rest alone.
TEST(EightBit, MultiplyFillsOnlyTheStripsItIsGiven) {
  constexpr std::size_t kRows = 40, kInputs = 3;
  const EightBitMatrix matrix = MakeMatrix(std::vector<float>(kRows * 5, 127.0f), 5);
  ASSERT_EQ(matrix.strips(), 3u);
  llm::Workers workers(1);
  EightBitInputs inputs;
  inputs.Set(std::vector<float>(kInputs * 5, 127.0f), 5, workers);
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    for (std::size_t first = 0; first <= 3; ++first) {
      for (std::size_t last = first; last <= 3; ++last) {
        std::vector<float> y(kInputs * kRows, -1.0f);
        llm::Multiply(kernel, matrix, inputs, y, first, last);
        for (std::size_t i = 0; i < y.size(); ++i) {
          const std::size_t strip = i % kRows / 16;
          ASSERT_EQ(y[i], strip >= first && strip < last ? 5 * 127.0f * 127.0f : -1.0f) << name << ", " << first << " to " << last;
        }
      }
    }
  }
}

// The target for this format: the plain and the SIMD version agree to the last bit, however the inputs are split.
TEST(EightBit, KernelsAndBlocksGiveTheSameBits) {
  constexpr std::size_t kColumns = 101, kRows = 37, kInputs = 21;
  std::vector<float> weights(kRows * kColumns), x(kInputs * kColumns);
  for (std::size_t i = 0; i < weights.size(); ++i) weights[i] = std::sin(static_cast<float>(i)) * 0.01f;
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::cos(static_cast<float>(3 * i)) * static_cast<float>(i % 13);
  const EightBitMatrix matrix = MakeMatrix(weights, kColumns);
  const std::vector<float> expected = Multiply(llm::Kernel::kScalar, matrix, x, kColumns);
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    EXPECT_EQ(Multiply(kernel, matrix, x, kColumns), expected) << name;
    for (std::size_t n = 0; n < kInputs; ++n) {
      const std::vector<float> input(&x[n * kColumns], &x[n * kColumns] + kColumns);
      const std::vector<float> alone = Multiply(kernel, matrix, input, kColumns);
      EXPECT_TRUE(std::equal(alone.begin(), alone.end(), &expected[n * kRows])) << name << ", input " << n;
    }
  }
}

// The first part of the sum is so large that the 1 after it gets lost, and the last part takes it away again.
// Any other order would keep the 1.
TEST(EightBit, AddsThePartsOfARowInOrder) {
  std::vector<float> weights(96), x(96);
  weights[0] = 127.0f;
  weights[32] = x[32] = 1.0f;
  weights[64] = -127.0f;
  x[0] = x[64] = 127.0f * 65536.0f;  // A float holds the product exactly.
  const EightBitMatrix matrix = MakeMatrix(weights, 96);
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    EXPECT_EQ(Multiply(kernel, matrix, x, 96)[0], 0.0f) << name;
  }
}

// Rounding changes each number by at most half a scale, so the result can't be further off than this.
TEST(EightBit, StaysCloseToTheExactProduct) {
  constexpr std::size_t kColumns = 896;
  std::vector<float> weights(kColumns), x(kColumns);
  double exact = 0.0, most = 0.0;
  for (std::size_t i = 0; i < kColumns; ++i) {
    weights[i] = std::sin(static_cast<float>(i * i));
    x[i] = std::cos(static_cast<float>(3 * i));
    exact += static_cast<double>(weights[i]) * x[i];
    most += (std::abs(weights[i]) + std::abs(x[i]) + 0.004) / 254;
  }
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    const float found = Multiply(kernel, MakeMatrix(weights, kColumns), x, kColumns)[0];
    EXPECT_NEAR(found, exact, most) << name;
    EXPECT_NE(static_cast<double>(found), exact) << name;
  }
}

// An unusable number must not turn into a plausible one, because the server looks for it at the very end.
TEST(EightBit, UnusableInputsGiveUnusableResults) {
  const EightBitMatrix matrix = MakeMatrix(std::vector<float>(800, 1.0f), 40);
  for (const float bad : {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::max(), 3e36f}) {
    for (const std::size_t place : {0, 1, 31, 32, 39}) {
      std::vector<float> x(80, 1.0f);
      x[40 + place] = bad;
      for (const auto& [name, kernel] : llm::SupportedKernels()) {
        const std::vector<float> y = Multiply(kernel, matrix, x, 40);
        for (std::size_t i = 0; i < y.size(); ++i) EXPECT_EQ(std::isfinite(y[i]), i < 20) << name << ", " << bad << " at " << place;
      }
    }
  }
}

// 127 times the largest value has to fit in a float. Just below that limit, everything still works.
TEST(EightBit, TheLargestUsableNumber) {
  const float largest = std::nextafter(std::numeric_limits<float>::max() / 127.0f, 0.0f);
  std::vector<float> values(32, largest);
  values[1] = -largest;
  const std::vector<float> found = Row(MakeMatrix(values, 32), 0, 32);
  EXPECT_FLOAT_EQ(found[0], largest);
  EXPECT_FLOAT_EQ(found[1], -largest);
  EXPECT_FALSE(std::isfinite(Row(MakeMatrix(std::vector<float>(32, largest * 1.01f), 32), 0, 32)[0]));
}

// Dividing by the largest value fails if that is zero, and is less exact if it's close to zero.
TEST(EightBit, NumbersCloseToZeroAreHarmless) {
  for (const float tiny : {0.0f, std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::min()}) {
    const std::vector<float> values(32, tiny);
    EXPECT_NEAR(Row(MakeMatrix(values, 32), 0, 32)[31], tiny, 1e-40f) << tiny;
    for (const auto& [name, kernel] : llm::SupportedKernels()) {
      EXPECT_NEAR(Multiply(kernel, MakeMatrix(std::vector<float>(32, 1.0f), 32), values, 32)[0], 32 * tiny, 1e-38f)
          << name << ", " << tiny;
    }
  }
  const float small = 1e-35f;  // Still has all its digits.
  EXPECT_FLOAT_EQ(Row(MakeMatrix(std::vector<float>(32, small), 32), 0, 32)[5], small);
}

// Shorter inputs after longer ones must not leave anything behind.
TEST(EightBit, InputsCanBeSetAgain) {
  const EightBitMatrix wide = MakeMatrix(std::vector<float>(140, 127.0f), 70), narrow = MakeMatrix({127.0f, 127.0f, 127.0f}, 3);
  llm::Workers workers(3);
  EightBitInputs inputs;
  inputs.Set(std::vector<float>(350, 127.0f), 70, workers);
  EXPECT_EQ(inputs.size(), 5u);
  inputs.Set(std::vector<float>{127.0f, 0.0f, 1.0f, 2.0f, 127.0f, 0.0f}, 3, workers);
  EXPECT_EQ(inputs.size(), 2u);
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    std::vector<float> y(2);
    llm::Multiply(kernel, narrow, inputs, y, 0, 1);
    EXPECT_EQ(y, (std::vector<float>{127.0f * 128.0f, 127.0f * 129.0f})) << name;
  }
}

}  // namespace
