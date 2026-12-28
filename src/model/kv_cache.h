#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "kernels/kernels.h"
#include "model/config.h"

namespace llm {

// The keys and values of a few tokens in a row, for every layer. They depend on all the text up to there, so
// requests that start with the same text can use the same blocks.
struct KvBlock {
  static constexpr std::size_t kTokens = 16;

  // For each layer, the keys and then the values. Each head has its part of them for all tokens in one place,
  // because that is what attention reads together.
  Floats numbers;
  // For the BlockStore, which numbers its blocks and notes when each was last used.
  std::uint64_t id = 0, last_used = 0;
};

// The keys and values of every token one request has seen, so no token is processed twice.
class KvCache {
 public:
  // Has room for `capacity` tokens, but takes memory only for the blocks it has started.
  KvCache(const ModelConfig& config, std::size_t capacity)
      : size_(config.head_size), heads_(config.kv_heads), layers_(config.layers), capacity_(capacity) {
    if (capacity > config.max_tokens) throw std::length_error("the sequence is longer than the model allows");
  }

  std::size_t length() const { return length_; }  // In tokens.
  std::span<std::shared_ptr<KvBlock>> blocks() { return blocks_; }

  // Adds room for more tokens and returns the position of the first.
  std::size_t Append(std::size_t count) {
    const std::size_t first = Grow(count);
    while (blocks_.size() * KvBlock::kTokens < length_) {
      blocks_.push_back(std::make_shared<KvBlock>());
      blocks_.back()->numbers.resize(layers_ * 2 * heads_ * KvBlock::kTokens * size_);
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

  // One head's keys or values for the token at this position and for those after it in its block.
  std::span<float> Keys(std::size_t layer, std::size_t head, std::size_t position) {
    return Rows(2 * layer * heads_ + head, position);
  }
  std::span<float> Values(std::size_t layer, std::size_t head, std::size_t position) {
    return Rows((2 * layer + 1) * heads_ + head, position);
  }

 private:
  std::size_t Grow(std::size_t count) {
    if (count > capacity_ - length_) throw std::length_error("the sequence is longer than its cache");
    return std::exchange(length_, length_ + count);
  }

  std::span<float> Rows(std::size_t part, std::size_t position) {
    const std::size_t row = position % KvBlock::kTokens;
    return std::span(blocks_[position / KvBlock::kTokens]->numbers)
        .subspan((part * KvBlock::kTokens + row) * size_, (KvBlock::kTokens - row) * size_);
  }

  std::size_t size_;  // Of one head.
  std::size_t heads_, layers_;
  std::size_t capacity_;
  std::size_t length_ = 0;
  std::vector<std::shared_ptr<KvBlock>> blocks_;
};

}  // namespace llm
