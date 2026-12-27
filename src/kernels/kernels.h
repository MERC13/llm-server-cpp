#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>

// The math the model is built from. Every matrix is stored row by row.
namespace llm {

float Dot(const float* a, const float* b, std::size_t size);

// Versions of the matrix multiplication. The scalar one is the reference for the other.
enum class Kernel : std::uint8_t { kScalar, kAvx512 };
std::map<std::string, Kernel> SupportedKernels();  // The ones this processor can run, by name.
Kernel BestKernel();

// outputs[input][row] = dot(matrix[row], inputs[input]), where every row and input has `columns` values.
struct Product {
  std::span<const float> matrix, inputs;
  std::span<float> outputs;
  std::size_t columns;
  std::size_t row_step = columns;  // Distance between the starts of two matrix rows.
};
// Fills in the results of the rows from first_row up to, but not including, last_row.
void Multiply(Kernel kernel, const Product& p, std::size_t first_row, std::size_t last_row);

// Turns scores into probabilities, in place.
void Softmax(std::span<float> x);

// Scales x to a root mean square of about 1, then multiplies by the learned weights.
void RmsNorm(std::span<const float> weight, float epsilon, std::span<const float> x, std::span<float> out);

// Converts little-endian BF16, which is the upper half of a 32-bit float.
void WidenBf16(std::span<const std::byte> bf16, std::span<float> out);

}  // namespace llm
