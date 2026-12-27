#pragma once

#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include "model/config.h"

namespace llm {

// The keys and values of every token one request has seen, so no token is processed twice.
class KvCache {
 public:
  // Sets aside room for `capacity` tokens. Growing step by step would need up to twice the memory.
  KvCache(const ModelConfig& config, std::size_t capacity)
      : size_(config.kv_size()), capacity_(capacity), keys_(config.layers), values_(config.layers) {
    if (capacity > config.max_tokens) throw std::length_error("the sequence is longer than the model allows");
    for (std::vector<float>& layer : keys_) layer.reserve(capacity * size_);
    for (std::vector<float>& layer : values_) layer.reserve(capacity * size_);
  }

  // Adds room for more tokens and returns the position of the first.
  std::size_t Append(std::size_t count) {
    if (count > capacity_ - length_) throw std::length_error("the sequence is longer than its cache");
    const std::size_t first = length_;
    length_ += count;
    for (std::vector<float>& layer : keys_) layer.resize(length_ * size_);
    for (std::vector<float>& layer : values_) layer.resize(length_ * size_);
    return first;
  }

  // The keys or values of `count` tokens in a row, one token after another.
  std::span<float> Keys(std::size_t layer, std::size_t position, std::size_t count) {
    return std::span(keys_[layer]).subspan(position * size_, count * size_);
  }
  std::span<float> Values(std::size_t layer, std::size_t position, std::size_t count) {
    return std::span(values_[layer]).subspan(position * size_, count * size_);
  }

 private:
  std::size_t size_;
  std::size_t capacity_;
  std::size_t length_ = 0;
  std::vector<std::vector<float>> keys_, values_;  // One list per layer.
};

}  // namespace llm
