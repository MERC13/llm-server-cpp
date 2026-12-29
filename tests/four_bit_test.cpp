#include "kernels/rounded.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace {

using llm::EightBitInputs;
using llm::FourBitMatrix;

FourBitMatrix MakeMatrix(const std::vector<float>& values, std::size_t columns) {
  FourBitMatrix matrix(values.size() / columns, columns);
  for (std::size_t row = 0; row < matrix.rows(); ++row) matrix.SetRow(row, std::span(values).subspan(row * columns, columns));
  return matrix;
}

std::vector<float> Row(const FourBitMatrix& matrix, std::size_t row, std::size_t columns) {
  std::vector<float> values(columns);
  matrix.GetRow(row, values);
  return values;
}

std::vector<float> Multiply(llm::Kernel kernel, const FourBitMatrix& matrix, const std::vector<float>& x, std::size_t columns) {
  llm::Workers workers(2);
  EightBitInputs inputs;
  inputs.Set(x, columns, workers);
  std::vector<float> y(inputs.size() * matrix.rows(), -1.0f);
  llm::Multiply(kernel, matrix, inputs, y, 0, matrix.strips());
  return y;
}

// The value furthest from zero gets the number -8, so here the scale is -0.5, or 0.5 with all signs turned around.
// There is no number 8, so the other side ends one step earlier.
TEST(FourBit, RoundsToTheNearestNumber) {
  const std::vector<std::pair<float, float>> cases = {
      {4.0f, 4.0f},    {1.0f, 1.0f},   {1.2f, 1.0f},   {1.3f, 1.5f},   {-1.3f, -1.5f}, {0.2f, 0.0f},   {-3.5f, -3.5f},
      {-3.8f, -3.5f},  {-4.0f, -3.5f}, {4.0f, 4.0f},   {3.8f, 4.0f},   {3.7f, 3.5f},   {-3.7f, -3.5f},
      {1.25f, 1.0f},   {1.75f, 2.0f},  // Exactly between two numbers. An even number of halves wins.
      {-1.25f, -1.0f}, {-1.75f, -2.0f}};
  for (const float sign : {1.0f, -1.0f}) {
    std::vector<float> values(32), expected(32);
    for (std::size_t i = 0; i < cases.size(); ++i) {
      values[31 - i] = sign * cases[i].first;
      expected[31 - i] = sign * cases[i].second;
    }
    // The first one that is furthest from zero decides, so there has to be one before the value on the other side.
    values[0] = expected[0] = sign * 4.0f;
    EXPECT_EQ(Row(MakeMatrix(values, 32), 0, 32), expected) << sign;
  }
}

// Every row and every 32 columns have their own scale, so one large weight only costs its neighbours precision.
TEST(FourBit, ALargeValueOnlyAffectsTheOnesThatShareItsScale) {
  std::vector<float> values(210, 0.001f);
  values[70 + 40] = 1000.0f;
  const FourBitMatrix matrix = MakeMatrix(values, 70);
  for (std::size_t row = 0; row < 3; ++row) {
    const std::vector<float> found = Row(matrix, row, 70);
    for (std::size_t i = 0; i < 70; ++i) {
      const float expected = row == 1 && i / 32 == 1 ? (i == 40 ? 1000.0f : 0.0f) : 0.001f;
      EXPECT_FLOAT_EQ(found[i], expected) << row << ", " << i;
    }
  }
}

TEST(FourBit, StartsWithZerosAndRowsCanBeSetAgain) {
  FourBitMatrix matrix(18, 40);
  EXPECT_EQ(Row(matrix, 17, 40), std::vector<float>(40));
  matrix.SetRow(17, std::vector<float>(40, -3.0f));
  matrix.SetRow(17, std::vector<float>(40, 5.0f));
  EXPECT_EQ(Row(matrix, 17, 40), std::vector<float>(40, 5.0f));
  EXPECT_EQ(Row(matrix, 16, 40), std::vector<float>(40));
}

// With -8 among every 32 weights, all scales are 1. Whole numbers then multiply and add without any rounding, so the
// results must be exact. Every shape that a loop treats differently is covered.
TEST(FourBit, MultiplyIsExactForWholeNumbersOfAnyShape) {
  for (const std::size_t columns : {1, 3, 4, 5, 8, 31, 32, 33, 64, 70}) {
    for (const std::size_t rows : {1, 15, 16, 17, 40}) {
      for (std::size_t inputs = 1; inputs <= 9; ++inputs) {
        std::vector<float> weights(rows * columns), x(inputs * columns);
        for (std::size_t i = 0; i < weights.size(); ++i) {
          weights[i] = i % columns % 32 == 0 ? -8.0f : static_cast<float>(i * 7 % 16) - 8.0f;
        }
        for (std::size_t i = 0; i < x.size(); ++i) {
          x[i] = i % columns % 32 == 0 ? -127.0f : static_cast<float>(i * 47 % 255) - 127.0f;
        }
        const FourBitMatrix matrix = MakeMatrix(weights, columns);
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

// The scales fill one line of the processor's cache and the numbers four, so every load is from a single line.
static_assert(sizeof(FourBitMatrix::Tile) == 64 + 256);

TEST(FourBit, TheLargestNumbersDoNotOverflow) {
  constexpr std::size_t kColumns = 4864;
  for (const float a : {-8.0f, 8.0f}) {
    for (const float b : {-127.0f, 127.0f}) {
      const FourBitMatrix matrix = MakeMatrix(std::vector<float>(16 * kColumns, a), kColumns);
      for (const auto& [name, kernel] : llm::SupportedKernels()) {
        EXPECT_EQ(Multiply(kernel, matrix, std::vector<float>(kColumns, b), kColumns), std::vector<float>(16, a * b * kColumns)) << name;
      }
    }
  }
}

// The target for this format: the plain and the SIMD version agree to the last bit, however the inputs are split.
TEST(FourBit, KernelsAndBlocksGiveTheSameBits) {
  constexpr std::size_t kColumns = 101, kRows = 37, kInputs = 21;
  std::vector<float> weights(kRows * kColumns), x(kInputs * kColumns);
  for (std::size_t i = 0; i < weights.size(); ++i) weights[i] = std::sin(static_cast<float>(i)) * 0.01f;
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::cos(static_cast<float>(3 * i)) * static_cast<float>(i % 13);
  const FourBitMatrix matrix = MakeMatrix(weights, kColumns);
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

// An input that is zero everywhere except for one column gives that column of the matrix.
TEST(FourBit, MultipliesTheNumbersThatRowsShow) {
  constexpr std::size_t kColumns = 70, kRows = 18;
  std::vector<float> weights(kRows * kColumns), x(kColumns * kColumns);
  for (std::size_t i = 0; i < weights.size(); ++i) weights[i] = std::sin(static_cast<float>(i * i));
  for (std::size_t i = 0; i < kColumns; ++i) x[i * kColumns + i] = 1.0f;
  const FourBitMatrix matrix = MakeMatrix(weights, kColumns);
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    const std::vector<float> y = Multiply(kernel, matrix, x, kColumns);
    for (std::size_t row = 0; row < kRows; ++row) {
      const std::vector<float> values = Row(matrix, row, kColumns);
      for (std::size_t i = 0; i < kColumns; ++i) {
        ASSERT_FLOAT_EQ(y[i * kRows + row], values[i]) << name << ", row " << row << ", column " << i;
        // A step is an eighth of the largest value. Only those that would need the number 8 are off by over half a step.
        ASSERT_NEAR(values[i], weights[row * kColumns + i], 0.126) << "row " << row << ", column " << i;
      }
    }
  }
}

// An unusable number must not turn into a plausible one, because the server looks for it at the very end.
TEST(FourBit, UnusableNumbersGiveUnusableResults) {
  const FourBitMatrix ones = MakeMatrix(std::vector<float>(800, 1.0f), 40);
  for (const float bad : {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::quiet_NaN()}) {
    for (const std::size_t place : {0, 1, 31, 32, 39}) {
      std::vector<float> x(80, 1.0f);
      x[40 + place] = bad;
      for (const auto& [name, kernel] : llm::SupportedKernels()) {
        const std::vector<float> y = Multiply(kernel, ones, x, 40);
        for (std::size_t i = 0; i < y.size(); ++i) EXPECT_EQ(std::isfinite(y[i]), i < 20) << name << ", " << bad << " at " << place;
        const std::vector<float> z = Multiply(kernel, MakeMatrix(x, 40), std::vector<float>(40, 1.0f), 40);
        EXPECT_FLOAT_EQ(z[0], 40.0f) << name;
        EXPECT_FALSE(std::isfinite(z[1])) << name << ", weight " << bad << " at " << place;
      }
    }
  }
}

// 8 times the largest value has to fit in a float. Just below that limit, everything still works.
TEST(FourBit, TheLargestUsableNumber) {
  const float largest = std::numeric_limits<float>::max() / 8.0f;
  std::vector<float> values(32, largest);
  values[1] = -largest;
  const std::vector<float> found = Row(MakeMatrix(values, 32), 0, 32);
  EXPECT_FLOAT_EQ(found[0], largest);
  EXPECT_FLOAT_EQ(found[1], -largest / 8 * 7);
  EXPECT_FALSE(std::isfinite(Row(MakeMatrix(std::vector<float>(32, largest * 1.01f), 32), 0, 32)[0]));
}

// Dividing by the largest value fails if that is zero.
TEST(FourBit, NumbersCloseToZeroAreHarmless) {
  for (const float tiny : {0.0f, -0.0f, std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::min()}) {
    EXPECT_NEAR(Row(MakeMatrix(std::vector<float>(32, tiny), 32), 0, 32)[31], tiny, 1e-40f) << tiny;
    for (const auto& [name, kernel] : llm::SupportedKernels()) {
      EXPECT_NEAR(Multiply(kernel, MakeMatrix(std::vector<float>(32, tiny), 32), std::vector<float>(32, 1.0f), 32)[0], 32 * tiny, 1e-38f)
          << name << ", " << tiny;
    }
  }
}

}  // namespace
