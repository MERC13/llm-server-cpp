#include "model/block_store.h"

#include <algorithm>
#include <limits>

namespace llm {
namespace {

constexpr std::size_t kSize = KvBlock::kTokens;

// The store itself holds each of its blocks once.
bool IsInUse(const std::shared_ptr<KvBlock>& block) { return block.use_count() > 1; }

}  // namespace

BlockStore::Key BlockStore::KeyOf(std::span<const int> text, KvCache& cache, std::size_t block) {
  constexpr std::uint64_t kStart = std::numeric_limits<std::uint64_t>::max();  // There is no block before it.
  const std::span<const int> tokens = text.subspan(block * kSize, kSize);
  return {block == 0 ? kStart : cache.blocks()[block - 1]->id, {tokens.begin(), tokens.end()}};
}

void BlockStore::Continue(std::span<const int> text, KvCache& cache) const {
  while (cache.length() % kSize == 0 && cache.length() + kSize < text.size()) {
    const auto found = blocks_.find(KeyOf(text, cache, cache.length() / kSize));
    if (found == blocks_.end()) return;
    cache.Append(found->second);
  }
}

void BlockStore::Keep(std::span<const int> text, KvCache& cache) {
  const std::size_t full = cache.length() / kSize;
  now_ += full;
  for (std::size_t n = 0; n < full; ++n) {
    // Later blocks count as a little older, so that they are forgotten first. Without those before them, they
    // couldn't be found any more.
    const std::uint64_t now = now_ - n;
    std::shared_ptr<KvBlock>& block = cache.blocks()[n];
    if (block->id == 0) {
      const auto [place, is_new] = blocks_.try_emplace(KeyOf(text, cache, n), block);
      if (is_new) block->id = now;
      block = place->second;
    }
    block->last_used = now;
  }
}

std::size_t BlockStore::in_use() const {
  return static_cast<std::size_t>(std::ranges::count_if(blocks_, [](const auto& entry) { return IsInUse(entry.second); }));
}

void BlockStore::ShrinkTo(std::size_t most) {
  while (blocks_.size() > most) {
    const auto oldest = std::ranges::min_element(
        blocks_, {}, [](const auto& entry) { return std::pair(IsInUse(entry.second), entry.second->last_used); });
    if (IsInUse(oldest->second)) return;
    blocks_.erase(oldest);
  }
}

}  // namespace llm
