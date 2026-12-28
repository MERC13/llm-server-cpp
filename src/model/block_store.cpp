#include "model/block_store.h"

#include <algorithm>

namespace llm {

constexpr std::size_t kSize = KvBlock::kTokens;

BlockStore::Key BlockStore::KeyOf(std::span<const int> text, KvCache& cache, std::size_t block) {
  const std::span<const int> tokens = text.subspan(block * kSize, kSize);
  return {block == 0 ? 1 : cache.blocks()[block - 1]->id, {tokens.begin(), tokens.end()}};
}

void BlockStore::Continue(std::span<const int> text, KvCache& cache) const {
  while (cache.length() % kSize == 0 && cache.length() + kSize < text.size()) {
    const auto found = blocks_.find(KeyOf(text, cache, cache.length() / kSize));
    if (found == blocks_.end()) return;
    cache.Append(found->second);
  }
}

void BlockStore::Keep(std::span<const int> text, KvCache& cache) {
  ++now_;
  for (std::size_t n = 0; n < cache.length() / kSize; ++n) {
    std::shared_ptr<KvBlock>& block = cache.blocks()[n];
    if (block->id == 0) {
      const auto [place, is_new] = blocks_.try_emplace(KeyOf(text, cache, n), block);
      if (is_new) block->id = ++last_id_;
      block = place->second;
    }
    block->last_used = now_;
  }
}

bool BlockStore::ShrinkTo(std::size_t most) {
  if (blocks_.size() <= most) return true;
  const std::size_t excess = blocks_.size() - most;
  std::vector<decltype(blocks_)::iterator> unused;
  for (auto entry = blocks_.begin(); entry != blocks_.end(); ++entry) {
    if (entry->second.use_count() == 1) unused.push_back(entry);
  }
  if (unused.size() < excess) return false;
  // Every use of a block also uses those before it. If they were last used at the same time, the later block
  // goes first. So no block stays behind that can't be found any more.
  std::ranges::sort(unused, {}, [](const auto entry) { return std::pair(entry->second->last_used, ~entry->second->id); });
  for (const auto entry : std::span(unused).first(excess)) blocks_.erase(entry);
  return true;
}

}  // namespace llm
