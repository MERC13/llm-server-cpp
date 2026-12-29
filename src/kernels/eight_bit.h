#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "kernels/kernels.h"
#include "kernels/workers.h"

// Matrix multiplication with 8 bits per number instead of 32. Every 32 values in a row are stored as whole
// numbers from -127 to 127 and share a scale, the factor that turns them back into the values.
namespace llm {

constexpr std::size_t kSharingScale = 32;

class EightBitMatrix {
 public:
  // 16 rows are stored side by side, because one AVX-512 register has room for a result of each.
  static constexpr std::size_t kStripRows = 16;

  // Starts out with zeros.
  EightBitMatrix(std::size_t rows, std::size_t columns);

  std::size_t rows() const { return rows_; }
  std::size_t strips() const { return (rows_ + kStripRows - 1) / kStripRows; }

  void SetRow(std::size_t row, std::span<const float> values);
  void GetRow(std::size_t row, std::span<float> values) const;

  // 32 columns of a strip, in the order in which the multiplication needs them.
  struct Tile {
    std::array<float, kStripRows> scales;
    // Four neighbouring columns of all rows, then the next four. The processor's instruction adds up four
    // products at a time and wants one side without a sign, so 128 is added to each number.
    std::array<std::array<std::array<std::uint8_t, 4>, kStripRows>, kSharingScale / 4> numbers;
  };
  std::span<const Tile> Strip(std::size_t strip) const { return std::span(tiles_).subspan(strip * width_, width_); }

 private:
  std::size_t rows_, columns_, width_;  // The width is in tiles.
  std::vector<Tile, CacheAligned<Tile>> tiles_;
};

// The scales fill one line of the processor's cache and the numbers eight, so every load is from a single line.
static_assert(sizeof(EightBitMatrix::Tile) == 64 + 512);

// What a matrix is multiplied with: one input after another, each with a value for every column.
class EightBitInputs {
 public:
  // Rounds the values on all threads. Reuses the memory of earlier inputs.
  void Set(std::span<const float> values, std::size_t columns, Workers& workers);

  std::size_t size() const { return size_; }

  struct Part {
    float scale;
    std::int32_t correction;  // Undoes the 128 that was added to every number in the matrix.
    std::array<std::int8_t, kSharingScale> numbers;
  };
  std::span<const Part> Input(std::size_t input) const {
    const std::size_t width = parts_.size() / size_;
    return std::span(parts_).subspan(input * width, width);
  }

 private:
  std::size_t size_ = 0;
  std::vector<Part> parts_;
};

// outputs[input][row] = dot(matrix[row], inputs[input]) for the rows of the strips from first_strip up to, but
// not including, last_strip.
void Multiply(Kernel kernel, const EightBitMatrix& matrix, const EightBitInputs& inputs, std::span<float> outputs,
              std::size_t first_strip, std::size_t last_strip);

}  // namespace llm
