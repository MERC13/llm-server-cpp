#pragma once

#include <cstddef>
#include <span>

// The math the model is built from. Every matrix is stored row by row.
namespace llm {

float Dot(const float* a, const float* b, std::size_t size);

// y[row] = dot(matrix row, x). The matrix has y.size() rows of x.size() values.
void MatVec(std::span<const float> matrix, std::span<const float> x, std::span<float> y);

// Turns scores into probabilities, in place.
void Softmax(std::span<float> x);

// Scales x to a root mean square of about 1, then multiplies by the learned weights.
void RmsNorm(std::span<const float> weight, float epsilon, std::span<const float> x, std::span<float> out);

// Converts little-endian BF16, which is the upper half of a 32-bit float.
void WidenBf16(std::span<const std::byte> bf16, std::span<float> out);

}  // namespace llm
