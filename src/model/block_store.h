#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "model/kv_cache.h"

namespace llm {

// Remembers the full blocks of every text that was read, so that a request that starts with the same text
// doesn't have to read it again or store it twice. Only one thread may use it and its caches at a time.
class BlockStore {
 public:
  // Adds the blocks that are known to come next in the text of `cache`. Leaves at least one token of the
  // text, because the model has to read the last one to say what follows.
  void Continue(std::span<const int> text, KvCache& cache) const;

  // Remembers the full blocks of `cache`, which holds the start of this text, and notes that they were just
  // used. Where a block with the same text is known already, the cache uses that one from now on.
  void Keep(std::span<const int> text, KvCache& cache);

  // Forgets the blocks that were used least recently until there are only `most`, or all that are left are in
  // use by a cache.
  void ShrinkTo(std::size_t most);

  std::size_t size() const { return blocks_.size(); }  // In blocks.
  std::size_t in_use() const;                          // How many of them are used by a cache.

 private:
  // The block before it, which stands for all the text up to there, and the tokens of the block itself.
  using Key = std::pair<std::uint64_t, std::vector<int>>;
  static Key KeyOf(std::span<const int> text, KvCache& cache, std::size_t block);

  std::map<Key, std::shared_ptr<KvBlock>> blocks_;
  std::uint64_t last_id_ = 1;  // 0 is for blocks that aren't in the store, and 1 for the start of a text.
  std::uint64_t now_ = 0;      // Counts the calls of Keep.
};

}  // namespace llm
