#include "kernels/kernels.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

// Whole numbers this small multiply and add without rounding, so the results must be exact.
TEST(Kernels, DotIsExactForWholeNumbersOfAnyLength) {
  for (std::size_t size = 0; size <= 70; ++size) {
    std::vector<float> a(size), b(size);
    float expected = 0.0f;
    for (std::size_t i = 0; i < size; ++i) {
      a[i] = static_cast<float>(i % 7) - 3.0f;
      b[i] = static_cast<float>(i % 5) + 1.0f;
      expected += a[i] * b[i];
    }
    EXPECT_EQ(llm::Dot(a.data(), b.data(), size), expected) << "size " << size;
  }
}

// Sixteen separate running sums lose less to rounding than one: the 1 survives here because it
// isn't added to the 1e8.
TEST(Kernels, DotKeepsSixteenRunningSums) {
  std::vector<float> a(32, 0.0f);
  const std::vector<float> ones(32, 1.0f);
  a[0] = 1e8f;
  a[1] = 1.0f;
  a[16] = -1e8f;

  EXPECT_EQ(llm::Dot(a.data(), ones.data(), a.size()), 1.0f);
}

TEST(Kernels, MatVecMultipliesEachRow) {
  const std::vector<float> matrix = {1, 2, 3, 4, 5, 6};
  const std::vector<float> x = {1, 10, 100};
  std::vector<float> y(2);

  llm::MatVec(matrix, x, y);

  EXPECT_EQ(y, (std::vector<float>{321, 654}));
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
