#include "kernels/kernels.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace {

using llm::Kernel;

// Asks Linux, so a wrong answer can't quietly skip the tests of the fast kernel.
TEST(Kernels, KnowsWhatTheProcessorSupports) {
  std::ifstream file("/proc/cpuinfo");
  const std::string info{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  std::map<std::string, Kernel> expected = {{"scalar", Kernel::kScalar}};
  if (info.find(" avx512f ") != std::string::npos) expected["avx512"] = Kernel::kAvx512;

  EXPECT_EQ(llm::SupportedKernels(), expected);
  EXPECT_EQ(llm::BestKernel(), expected.contains("avx512") ? Kernel::kAvx512 : Kernel::kScalar);
}

// Whole numbers this small multiply and add without rounding, so the results must be exact.
TEST(Kernels, MultiplyIsExactForWholeNumbersOfAnyShape) {
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    for (const std::size_t columns : {1, 2, 15, 16, 17, 31, 32, 33, 48, 70}) {
      for (std::size_t rows = 1; rows <= 9; ++rows) {
        for (std::size_t inputs = 1; inputs <= 13; ++inputs) {
          std::vector<float> matrix(rows * columns), x(inputs * columns), y(inputs * rows, -1.0f);
          for (std::size_t i = 0; i < matrix.size(); ++i) matrix[i] = static_cast<float>(i % 7) - 3.0f;
          for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(i % 5) + 1.0f;

          llm::Multiply(kernel, {.matrix = matrix, .inputs = x, .outputs = y, .columns = columns}, 0, rows);

          for (std::size_t n = 0; n < inputs; ++n) {
            for (std::size_t row = 0; row < rows; ++row) {
              float expected = 0.0f;
              for (std::size_t i = 0; i < columns; ++i) expected += matrix[row * columns + i] * x[n * columns + i];
              ASSERT_EQ(y[n * rows + row], expected)
                  << name << ": " << columns << " columns, input " << n << " of " << inputs << ", row " << row << " of " << rows;
            }
          }
        }
      }
    }
  }
}

// Threads each take some of the rows, so a range must fill its own results and leave the rest alone.
TEST(Kernels, MultiplyFillsOnlyTheRowsItIsGiven) {
  const std::vector<float> matrix(30, 1.0f), x(21, 2.0f);  // 10 rows and 7 inputs of 3 values
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    for (std::size_t first = 0; first <= 10; ++first) {
      for (std::size_t last = first; last <= 10; ++last) {
        std::vector<float> y(70, -1.0f);
        llm::Multiply(kernel, {.matrix = matrix, .inputs = x, .outputs = y, .columns = 3}, first, last);
        for (std::size_t i = 0; i < y.size(); ++i) {
          ASSERT_EQ(y[i], i % 10 >= first && i % 10 < last ? 6.0f : -1.0f) << first << " to " << last;
        }
      }
    }
  }
}

// The results of a few rows can go straight to their place in a wider table.
TEST(Kernels, MultiplyCanLeaveGapsBetweenResults) {
  const std::vector<float> matrix(18, 1.0f), x(21, 2.0f);  // 6 rows and 7 inputs of 3 values
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    std::vector<float> y(70, -1.0f);
    llm::Multiply(kernel, {.matrix = matrix, .inputs = x, .outputs = y, .columns = 3, .output_step = 10}, 1, 6);
    for (std::size_t i = 0; i < y.size(); ++i) {
      ASSERT_EQ(y[i], i % 10 >= 1 && i % 10 < 6 ? 6.0f : -1.0f) << name << ", " << i;
    }
  }
}

// Only speed depends on it, so no other test would notice.
TEST(Kernels, ListsOfFloatsStartAtACacheLine) {
  EXPECT_EQ(llm::CacheAligned<float>(), llm::CacheAligned<float>());  // C++ demands that they can be compared.
  for (const std::size_t size : {1, 3, 16, 1000, 100'000}) {
    const llm::Floats list(size);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(list.data()) % 64, 0u) << size;
  }
}

// Splitting the work into other blocks must not change even the last bit of an answer.
TEST(Kernels, MultiplyGivesTheSameBitsInAnyBlock) {
  constexpr std::size_t kColumns = 37, kRows = 11, kInputs = 14;
  std::vector<float> matrix(kRows * kColumns), x(kInputs * kColumns);
  for (std::size_t i = 0; i < matrix.size(); ++i) matrix[i] = std::sin(static_cast<float>(i));
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::cos(static_cast<float>(3 * i));
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    std::vector<float> together(kInputs * kRows), alone(kRows);
    llm::Multiply(kernel, {.matrix = matrix, .inputs = x, .outputs = together, .columns = kColumns}, 0, kRows);
    for (std::size_t n = 0; n < kInputs; ++n) {
      const std::span<const float> input = std::span(x).subspan(n * kColumns, kColumns);
      for (std::size_t row = 0; row < kRows; ++row) {
        llm::Multiply(kernel, {.matrix = matrix, .inputs = input, .outputs = alone, .columns = kColumns}, row, row + 1);
      }
      EXPECT_TRUE(std::equal(alone.begin(), alone.end(), &together[n * kRows])) << "input " << n;
    }
  }
}

// The scalar version is the reference for the fast one. They round differently, but only slightly.
TEST(Kernels, FastKernelAgreesWithScalar) {
  constexpr std::size_t kColumns = 4864;
  std::vector<float> matrix(kColumns), x(kColumns);
  float size = 0.0f;
  for (std::size_t i = 0; i < kColumns; ++i) {
    matrix[i] = std::sin(static_cast<float>(i));
    x[i] = std::cos(static_cast<float>(3 * i));
    size += std::abs(matrix[i] * x[i]);
  }
  const float expected = llm::Dot(matrix.data(), x.data(), kColumns);
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    std::vector<float> y(1);
    llm::Multiply(kernel, {.matrix = matrix, .inputs = x, .outputs = y, .columns = kColumns}, 0, 1);
    EXPECT_NEAR(y[0], expected, size * 1e-6f);
  }
}

// The kernels give nearly the same answers, so nothing else would notice if they were swapped. The
// product 1.000244140625^2 has one bit too many for a float. The scalar kernel rounds it away before
// adding, and AVX-512 adds first and rounds once.
TEST(Kernels, EachKernelRoundsInItsOwnWay) {
  const float x = 1.0f + std::ldexp(1.0f, -12);
  std::vector<float> a(32, 0.0f), b(32, 0.0f);
  a[0] = -1.0f;
  b[0] = 1.0f + std::ldexp(1.0f, -11);
  a[16] = b[16] = x;
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    std::vector<float> y(1);
    llm::Multiply(kernel, {.matrix = a, .inputs = b, .outputs = y, .columns = 32}, 0, 1);
    EXPECT_EQ(y[0], name == "avx512" ? std::ldexp(1.0f, -24) : 0.0f) << name;
  }
}

// Sixteen separate running sums lose less to rounding than one: the 1 survives here because it
// isn't added to the 1e8.
TEST(Kernels, EveryKernelKeepsSixteenRunningSums) {
  std::vector<float> a(32, 0.0f);
  const std::vector<float> ones(32, 1.0f);
  a[0] = 1e8f;
  a[1] = 1.0f;
  a[16] = -1e8f;

  EXPECT_EQ(llm::Dot(a.data(), ones.data(), a.size()), 1.0f);
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    std::vector<float> y(1);
    llm::Multiply(kernel, {.matrix = a, .inputs = ones, .outputs = y, .columns = 32}, 0, 1);
    EXPECT_EQ(y[0], 1.0f);
  }
}

TEST(Kernels, SoftmaxGivesProbabilities) {
  std::vector<float> x = {std::log(1.0f), std::log(2.0f), std::log(5.0f)};

  llm::Softmax(x);

  EXPECT_FLOAT_EQ(x[0], 0.125f);
  EXPECT_FLOAT_EQ(x[1], 0.25f);
  EXPECT_FLOAT_EQ(x[2], 0.625f);
}

// exp(1000) overflows, so this only works if the largest value is subtracted first.
TEST(Kernels, SoftmaxHandlesLargeValues) {
  std::vector<float> x = {1000.0f, 1000.0f, -1000.0f};

  llm::Softmax(x);

  EXPECT_EQ(x, (std::vector<float>{0.5f, 0.5f, 0.0f}));
}

TEST(Kernels, WidenBf16KeepsEveryValue) {
  const std::vector<std::uint16_t> bf16 = {0x3F80, 0xC000, 0x0000, 0x7F80, 0x0001};
  std::vector<std::byte> bytes(bf16.size() * 2);
  std::memcpy(bytes.data(), bf16.data(), bytes.size());
  std::vector<float> out(bf16.size());

  llm::WidenBf16(bytes, out);

  const float tiny = std::ldexp(1.0f, -133);  // The smallest BF16 number above zero.
  EXPECT_EQ(out, (std::vector<float>{1.0f, -2.0f, 0.0f, std::numeric_limits<float>::infinity(), tiny}));
}

}  // namespace
