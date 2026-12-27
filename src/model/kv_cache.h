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
  KvCache(const ModelConfig& config, std::size_t capacity)
      : layers_(config.layers),
        size_(config.kv_size()),
        capacity_(capacity),
        keys_(layers_ * capacity * size_),
        values_(layers_ * capacity * size_) {}

  // Makes room for one more token and returns its position.
  std::size_t Append() {
    if (length_ == capacity_) throw std::length_error("the KV cache is full");
    return length_++;
  }

  std::span<float> Key(std::size_t layer, std::size_t position) { return At(keys_, layer, position); }
  std::span<float> Value(std::size_t layer, std::size_t position) { return At(values_, layer, position); }

 private:
  std::span<float> At(std::vector<float>& all, std::size_t layer, std::size_t position) const {
    return std::span(all).subspan((layer * capacity_ + position) * size_, size_);
  }

  std::size_t layers_;
  std::size_t size_;
  std::size_t capacity_;
  std::size_t length_ = 0;
  std::vector<float> keys_;
  std::vector<float> values_;
};

}  // namespace llm
