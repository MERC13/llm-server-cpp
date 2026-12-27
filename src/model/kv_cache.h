#pragma once

#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include "model/config.h"

namespace llm {

// The keys and values of every token one request has seen, so each new token costs one pass.
class KvCache {
 public:
  explicit KvCache(const ModelConfig& config)
      : size_(config.kv_size()), max_tokens_(config.max_tokens), keys_(config.layers), values_(config.layers) {}

  // Makes room for one more token and returns its position. Earlier spans become invalid.
  std::size_t Append() {
    if (length_ == max_tokens_) throw std::length_error("the sequence is longer than the model allows");
    ++length_;
    for (std::vector<float>& layer : keys_) layer.resize(length_ * size_);
    for (std::vector<float>& layer : values_) layer.resize(length_ * size_);
    return length_ - 1;
  }

  std::span<float> Key(std::size_t layer, std::size_t position) {
    return std::span(keys_[layer]).subspan(position * size_, size_);
  }
  std::span<float> Value(std::size_t layer, std::size_t position) {
    return std::span(values_[layer]).subspan(position * size_, size_);
  }

 private:
  std::size_t size_;
  std::size_t max_tokens_;
  std::size_t length_ = 0;
  std::vector<std::vector<float>> keys_, values_;  // One list per layer.
};

}  // namespace llm
