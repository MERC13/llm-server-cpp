#include "kernels/kernels.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <vector>

#include "kernels/rounded.h"
#include "kernels/workers.h"

namespace {

using llm::Kernel;

// Asks Linux, so a wrong answer can't quietly skip the tests of the fast kernel.
TEST(Kernels, KnowsWhatTheProcessorSupports) {
  std::ifstream file("/proc/cpuinfo");
  const std::string info{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  std::map<std::string, Kernel> expected = {{"scalar", Kernel::kScalar}};
  // The kernel needs the basic instructions, and the ones for 8-bit numbers.
  const bool fast = info.find(" avx512f ") != std::string::npos && info.find(" avx512_vnni ") != std::string::npos;
  if (fast) expected["avx512"] = Kernel::kAvx512;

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

// The scalar version is the reference for the fast one, and they agree to the last bit. With 8-bit weights, even
// the smallest difference would grow: it can push a value over the middle between two numbers.
TEST(Kernels, AllKernelsGiveTheSameBits) {
  for (const std::size_t columns : {1, 7, 15, 16, 17, 24, 64, 100, 896, 4864}) {
    std::vector<float> matrix(5 * columns), x(7 * columns), expected(35);
    for (std::size_t i = 0; i < matrix.size(); ++i) matrix[i] = std::sin(static_cast<float>(i));
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::cos(static_cast<float>(3 * i));
    llm::Multiply(Kernel::kScalar, {.matrix = matrix, .inputs = x, .outputs = expected, .columns = columns}, 0, 5);
    for (const auto& [name, kernel] : llm::SupportedKernels()) {
      std::vector<float> y(35);
      llm::Multiply(kernel, {.matrix = matrix, .inputs = x, .outputs = y, .columns = columns}, 0, 5);
      EXPECT_EQ(y, expected) << name << ", " << columns << " columns";
    }
    // And it's the right result, up to a little rounding.
    double exact = 0.0, size = 0.0;
    for (std::size_t i = 0; i < columns; ++i) {
      exact += static_cast<double>(matrix[4 * columns + i]) * x[6 * columns + i];
      size += std::abs(static_cast<double>(matrix[4 * columns + i]) * x[6 * columns + i]);
    }
    EXPECT_NEAR(expected[34], exact, size * 1e-6) << columns << " columns";
  }
}

// Returns the shortest time of several runs, because other programs can only make a run longer.
double Seconds(const std::function<void()>& work) {
  double shortest = 1e9;
  for (int n = 0; n < 20; ++n) {
    const auto start = std::chrono::steady_clock::now();
    work();
    shortest = std::min(shortest, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  }
  return shortest;
}

// The results are the same, so only the time shows whether the fast kernel really runs. It's over 10 times as fast,
// unless the compiler may use AVX-512 for the plain version too, as in a release build. That one is then only 3 times
// slower with 32 bits.
TEST(Kernels, TheFastKernelIsFast) {
  if (!llm::SupportedKernels().contains("avx512")) GTEST_SKIP();
  constexpr std::size_t kColumns = 512, kRows = 32;
  const std::vector<float> weights(kRows * kColumns, 0.5f), x(8 * kColumns, 2.0f);
  std::vector<float> y(8 * kRows);
  llm::EightBitMatrix rounded(kRows, kColumns);
  for (std::size_t row = 0; row < kRows; ++row) rounded.SetRow(row, std::span(weights).first(kColumns));
  llm::Workers workers(1);
  llm::EightBitInputs inputs;
  inputs.Set(x, kColumns, workers);
  std::map<Kernel, double> in_32_bits, in_8_bits;
  for (const Kernel kernel : {Kernel::kScalar, Kernel::kAvx512}) {
    in_32_bits[kernel] = Seconds([&] { llm::Multiply(kernel, {.matrix = weights, .inputs = x, .outputs = y, .columns = kColumns}, 0, kRows); });
    in_8_bits[kernel] = Seconds([&] { llm::Multiply(kernel, rounded, inputs, y, 0, rounded.strips()); });
  }
#ifdef __AVX512F__
  constexpr double kFaster = 1.5;
#else
  constexpr double kFaster = 3;
#endif
  EXPECT_LT(kFaster * in_32_bits[Kernel::kAvx512], in_32_bits[Kernel::kScalar]);
  EXPECT_LT(3 * in_8_bits[Kernel::kAvx512], in_8_bits[Kernel::kScalar]);
  std::printf("%.1f and %.1f times as fast\n", in_32_bits[Kernel::kScalar] / in_32_bits[Kernel::kAvx512],
              in_8_bits[Kernel::kScalar] / in_8_bits[Kernel::kAvx512]);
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

TEST(Kernels, FindsTheLargestMagnitude) {
  EXPECT_EQ(llm::LargestMagnitude(std::vector<float>{}), 0.0f);
  EXPECT_EQ(llm::LargestMagnitude(std::vector<float>{0.0f, -0.0f}), 0.0f);
  const float infinity = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  for (std::size_t place = 0; place < 35; ++place) {
    std::vector<float> x(35, 0.5f);
    for (const float value : {3.0f, -3.0f, infinity, -infinity}) {
      x[place] = value;
      EXPECT_EQ(llm::LargestMagnitude(x), std::abs(value)) << place;
    }
    x[(place + 7) % 35] = infinity;
    for (const float value : {nan, -nan}) {
      x[place] = value;
      EXPECT_TRUE(std::isnan(llm::LargestMagnitude(x))) << place;
    }
  }
}

// What a BF16 number stands for, from the definition of the format: a sign, 8 bits for the exponent, 7 for the rest.
float ValueOf(unsigned bf16) {
  const int exponent = static_cast<int>(bf16 >> 7 & 255), rest = static_cast<int>(bf16 & 127);
  float value = exponent == 0 ? std::ldexp(static_cast<float>(rest), -133) : std::ldexp(static_cast<float>(128 + rest), exponent - 134);
  if (exponent == 255) value = rest == 0 ? std::numeric_limits<float>::infinity() : std::numeric_limits<float>::quiet_NaN();
  return bf16 >> 15 == 0 ? value : -value;
}

TEST(Kernels, WidenBf16KeepsEveryValue) {
  std::vector<std::uint16_t> bf16(65'536);
  for (std::size_t i = 0; i < bf16.size(); ++i) bf16[i] = static_cast<std::uint16_t>(i);
  std::vector<std::byte> bytes(bf16.size() * 2 + 1);
  std::memcpy(&bytes[1], bf16.data(), bytes.size() - 1);  // The file doesn't promise any alignment.
  std::vector<float> out(bf16.size());

  llm::WidenBf16(std::span(bytes).subspan(1), out);

  EXPECT_EQ(out[0x3F80], 1.0f);
  EXPECT_EQ(out[0xC000], -2.0f);
  for (unsigned i = 0; i < out.size(); ++i) {
    const float expected = ValueOf(i);
    ASSERT_TRUE(std::isnan(expected) ? std::isnan(out[i]) : out[i] == expected && std::signbit(out[i]) == std::signbit(expected)) << i;
  }
}

// Every value a BF16 number can have, and the floats around the middle between it and the next one.
TEST(Kernels, NarrowToBf16RoundsToTheNearest) {
  constexpr unsigned kInfinity = 0x7F80;
  const float infinity = std::numeric_limits<float>::infinity();
  std::vector<float> numbers = {infinity, std::numeric_limits<float>::max(), std::numeric_limits<float>::denorm_min()};
  std::vector<unsigned> expected = {kInfinity, kInfinity, 0};
  for (unsigned bf16 = 0; bf16 < kInfinity; ++bf16) {
    // Infinity takes the place of 2^128, the next number if there were one.
    const double value = ValueOf(bf16), next = bf16 + 1 == kInfinity ? 0x1p128 : static_cast<double>(ValueOf(bf16 + 1));
    const auto middle = static_cast<float>((value + next) / 2);
    ASSERT_EQ(middle, (value + next) / 2);
    numbers.insert(numbers.end(), {static_cast<float>(value), std::nextafter(middle, 0.0f), middle, std::nextafter(middle, infinity)});
    expected.insert(expected.end(), {bf16, bf16, bf16 + bf16 % 2, bf16 + 1});
  }
  for (std::size_t i = 0, size = numbers.size(); i < size; ++i) {
    numbers.push_back(-numbers[i]);
    expected.push_back(expected[i] + 0x8000);
  }
  std::vector<std::uint16_t> out(numbers.size());
  llm::NarrowToBf16(numbers, out);
  for (std::size_t i = 0; i < out.size(); ++i) ASSERT_EQ(out[i], expected[i]) << numbers[i];
}

// A value that isn't a number has to stay one, so that the answer it spoils is never used.
TEST(Kernels, NarrowToBf16KeepsNan) {
  std::vector<float> broken;
  for (const std::uint32_t bits : {0x7F800001u, 0x7FC00000u, 0x7FFF7FFFu, 0x7FFFFFFFu}) {
    broken.push_back(std::bit_cast<float>(bits));
    broken.push_back(std::bit_cast<float>(bits | 0x80000000u));
  }
  std::vector<std::uint16_t> out(broken.size());
  llm::NarrowToBf16(broken, out);
  for (const std::uint16_t bf16 : out) EXPECT_TRUE(std::isnan(ValueOf(bf16))) << bf16;
}

}  // namespace
