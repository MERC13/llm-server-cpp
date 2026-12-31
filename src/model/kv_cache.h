#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

#include "kernels/kernels.h"
#include "model/config.h"

namespace llm {

// How a cache stores its numbers. 16 bits need half the memory, but round to about 3 decimal places.
enum class CacheBits : std::uint8_t { k32, k16 };

// The keys and values of a few tokens in a row, for every layer. They depend on all the text up to there, so
// requests that start with the same text can use the same blocks.
struct KvBlock {
  static constexpr std::size_t kTokens = 16;

  // For each layer, the keys and then the values. Each head has its part of them for all tokens in one place,
  // because that is what attention reads together.
  std::variant<Floats, Halves> numbers;
  // For the BlockStore. The id is 0 until the block is in the store.
  std::uint64_t id = 0, last_used{};
};

// The keys and values of every token one request has seen, so no token is processed twice.
class KvCache {
 public:
  // Has room for `capacity` tokens, but takes memory only for the blocks it has started.
  KvCache(const ModelConfig& config, std::size_t capacity, CacheBits bits = CacheBits::k32)
      : size_(config.head_size), heads_(config.kv_heads), layers_(config.layers), capacity_(capacity), bits_(bits) {
    if (capacity > config.max_tokens) throw std::length_error("the sequence is longer than the model allows");
  }

  std::size_t length() const { return length_; }  // In tokens.
  std::span<std::shared_ptr<KvBlock>> blocks() { return blocks_; }

  // Adds room for more tokens and returns the position of the first.
  std::size_t Append(std::size_t count) {
    const std::size_t first = Grow(count);
    while (blocks_.size() * KvBlock::kTokens < length_) {
      const std::size_t numbers = layers_ * 2 * heads_ * KvBlock::kTokens * size_;
      auto block = std::make_shared<KvBlock>();
      if (bits_ == CacheBits::k16) block->numbers.emplace<Halves>(numbers);
      else block->numbers.emplace<Floats>(numbers);
      blocks_.push_back(std::move(block));
    }
    return first;
  }

  // Adds the tokens of a block that is already filled in. All blocks before it must be full.
  void Append(std::shared_ptr<KvBlock> block) {
    Grow(KvBlock::kTokens);
    blocks_.push_back(std::move(block));
  }

  void Clear() {
    blocks_.clear();
    length_ = 0;
  }

  // Stores one head's keys or values of the token at this position.
  void SetKeys(std::size_t layer, std::size_t head, std::size_t position, std::span<const float> keys, Kernel kernel) {
    Set(2 * layer * heads_ + head, position, keys, kernel);
  }
  void SetValues(std::size_t layer, std::size_t head, std::size_t position, std::span<const float> values, Kernel kernel) {
    Set((2 * layer + 1) * heads_ + head, position, values, kernel);
  }

  // Returns one head's keys or values of `count` tokens in a row, which must be in the same block. With 16 bits, it
  // converts them and puts them in `space`, which needs room for them.
  std::span<const float> Keys(std::size_t layer, std::size_t head, std::size_t position, std::size_t count, std::span<float> space,
                              Kernel kernel) const {
    return Get(2 * layer * heads_ + head, position, count, space, kernel);
  }
  std::span<const float> Values(std::size_t layer, std::size_t head, std::size_t position, std::size_t count, std::span<float> space,
                                Kernel kernel) const {
    return Get((2 * layer + 1) * heads_ + head, position, count, space, kernel);
  }

 private:
  std::size_t Grow(std::size_t count) {
    if (count > capacity_ - length_) throw std::length_error("the sequence is longer than its cache");
    return std::exchange(length_, length_ + count);
  }

  // Where a token's numbers start in its block.
  std::size_t Start(std::size_t part, std::size_t position) const {
    return (part * KvBlock::kTokens + position % KvBlock::kTokens) * size_;
  }
  void Set(std::size_t part, std::size_t position, std::span<const float> numbers, Kernel kernel) {
    KvBlock& block = *blocks_[position / KvBlock::kTokens];
    const std::size_t start = Start(part, position);
    if (auto* halves = std::get_if<Halves>(&block.numbers)) return Narrow(kernel, numbers, std::span(*halves).subspan(start, size_));
    std::ranges::copy(numbers, std::span(std::get<Floats>(block.numbers)).subspan(start, size_).begin());
  }
  std::span<const float> Get(std::size_t part, std::size_t position, std::size_t count, std::span<float> space, Kernel kernel) const {
    const KvBlock& block = *blocks_[position / KvBlock::kTokens];
    const std::size_t start = Start(part, position), size = count * size_;
    const auto* halves = std::get_if<Halves>(&block.numbers);
    if (halves == nullptr) return std::span(std::get<Floats>(block.numbers)).subspan(start, size);
    Widen(kernel, std::span(*halves).subspan(start, size), space.first(size));
    return space.first(size);
  }

  std::size_t size_;  // Of one head.
  std::size_t heads_, layers_;
  std::size_t capacity_;
  CacheBits bits_;
  std::size_t length_ = 0;
  std::vector<std::shared_ptr<KvBlock>> blocks_;
};

}  // namespace llm
