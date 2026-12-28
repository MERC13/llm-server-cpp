#include "model/kv_cache.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "model/block_store.h"
#include "tiny_model.h"

namespace {

constexpr std::size_t kSize = llm::KvBlock::kTokens;

const llm::ModelConfig& Config() {
  static const llm::ModelConfig config = llm::ParseConfig(ReadFile(kTinyModel / "config.json"));
  return config;
}

// Token n of the text is n for this one, and others differ from it where they say so.
std::vector<int> Text(std::size_t size) {
  std::vector<int> text(size);
  for (std::size_t n = 0; n < size; ++n) text[n] = static_cast<int>(n);
  return text;
}

// A number that depends on all of the text up to and including the token at this position, as keys do.
float Mark(std::span<const int> text, std::size_t position) {
  unsigned hash = 1;
  for (const int token : text.first(position + 1)) hash = hash * 31 + static_cast<unsigned>(token);
  return static_cast<float>(hash % 1'000'003);
}

// Stands in for the model: adds up to `count` tokens of the text that the cache doesn't have yet.
void Read(std::span<const int> text, std::size_t count, llm::KvCache& cache) {
  for (std::size_t n = 0; n < count && cache.length() < text.size(); ++n) {
    const std::size_t position = cache.Append(1);
    cache.Keys(1, 1, position)[0] = Mark(text, position);
  }
}

// Whether every token in the cache has the number that belongs to its text.
bool IsRight(std::span<const int> text, llm::KvCache& cache) {
  for (std::size_t position = 0; position < cache.length(); ++position) {
    if (cache.Keys(1, 1, position)[0] != Mark(text, position)) return false;
  }
  return true;
}

// Reads a text as the scheduler does and returns how many of its tokens were known.
std::size_t Known(llm::BlockStore& store, const std::vector<int>& text, llm::KvCache& cache) {
  store.Continue(text, cache);
  const std::size_t known = cache.length();
  Read(text, text.size(), cache);
  EXPECT_TRUE(IsRight(text, cache));
  store.Keep(text, cache);
  EXPECT_TRUE(IsRight(text, cache));
  return known;
}
std::size_t Known(llm::BlockStore& store, const std::vector<int>& text) {
  llm::KvCache cache(Config(), Config().max_tokens);
  return Known(store, text, cache);
}

// Memory for each extra agent is what this server is about.
TEST(KvCache, TakesMemoryBlockByBlock) {
  llm::KvCache cache(Config(), 64);
  EXPECT_EQ(cache.blocks().size(), 0u);
  cache.Append(1);
  EXPECT_EQ(cache.blocks().size(), 1u);
  const float *key = cache.Keys(1, 0, 0).data(), *value = cache.Values(1, 0, 0).data();
  cache.Append(kSize - 1);
  EXPECT_EQ(cache.blocks().size(), 1u);
  cache.Append(1);
  EXPECT_EQ(cache.blocks().size(), 2u);
  cache.Append(64 - kSize - 1);
  EXPECT_EQ(cache.blocks().size(), 64 / kSize);
  EXPECT_EQ(cache.length(), 64u);
  for (const auto& block : cache.blocks()) {
    EXPECT_EQ(block->numbers.size(), kSize * Config().layers * 2 * Config().kv_size());
    EXPECT_EQ(block->numbers.capacity(), block->numbers.size());
  }
  // The numbers that are there never move.
  EXPECT_EQ(cache.Keys(1, 0, 0).data(), key);
  EXPECT_EQ(cache.Values(1, 0, 0).data(), value);
}

TEST(KvCache, HasALimitForSharedBlocksToo) {
  llm::KvCache full(Config(), 64), cache(Config(), 2 * kSize - 1);
  full.Append(64);
  cache.Append(full.blocks()[0]);
  EXPECT_EQ(cache.length(), kSize);
  EXPECT_THROW(cache.Append(full.blocks()[1]), std::length_error);
  EXPECT_EQ(cache.length(), kSize);
  EXPECT_EQ(cache.Append(kSize - 1), kSize);
}

TEST(KvCache, HasASeparatePlaceForEveryNumber) {
  llm::KvCache cache(Config(), 40);
  cache.Append(40);
  const auto for_each = [&](const auto& use) {
    float number = 0.0f;
    for (std::size_t layer = 0; layer < Config().layers; ++layer) {
      for (std::size_t n = 0; n < 40 * Config().kv_heads; ++n) {
        const std::size_t head = n % Config().kv_heads, position = n / Config().kv_heads;
        for (const std::span<float> all : {cache.Keys(layer, head, position), cache.Values(layer, head, position)}) {
          // Up to the end of the block, so that one head's part of a block can be used as a matrix.
          EXPECT_EQ(all.size(), (kSize - position % kSize) * Config().head_size);
          for (float& place : all.first(Config().head_size)) use(place, ++number);
        }
      }
    }
  };
  for_each([](float& place, float number) { place = number; });
  for_each([](const float& place, float number) { EXPECT_EQ(place, number); });
}

TEST(BlockStore, FindsAsMuchAsItKnows) {
  llm::BlockStore store;
  const std::vector<int> text = Text(3 * kSize + 5);
  EXPECT_EQ(Known(store, text), 0u);
  EXPECT_EQ(store.size(), 3u);  // Only full blocks are kept.
  EXPECT_EQ(Known(store, text), 3 * kSize);
  EXPECT_EQ(Known(store, Text(4 * kSize)), 3 * kSize);
  EXPECT_EQ(store.size(), 4u);
  for (std::size_t n = 0; n < 3 * kSize; ++n) {
    std::vector<int> other = text;
    other[n] = 99;
    EXPECT_EQ(Known(store, other), n / kSize * kSize) << n;
  }
}

// The model has to read the last token to say what comes next.
TEST(BlockStore, LeavesATokenToRead) {
  llm::BlockStore store;
  Known(store, Text(2 * kSize));
  EXPECT_EQ(store.size(), 2u);
  EXPECT_EQ(Known(store, Text(2 * kSize)), kSize);
  EXPECT_EQ(Known(store, Text(2 * kSize + 1)), 2 * kSize);
}

TEST(BlockStore, OnlyContinuesFullBlocks) {
  llm::BlockStore store;
  const std::vector<int> text = Text(3 * kSize);
  Known(store, text);
  for (const std::size_t read : {std::size_t{1}, kSize - 1, kSize + 1}) {
    llm::KvCache cache(Config(), 64);
    Read(text, read, cache);
    store.Continue(text, cache);
    EXPECT_EQ(cache.length(), read);
  }
  // This one is full, but the store doesn't know yet which text it belongs to.
  llm::KvCache cache(Config(), 64);
  Read(text, kSize, cache);
  store.Continue(text, cache);
  EXPECT_EQ(cache.length(), kSize);
  store.Keep(text, cache);
  store.Continue(text, cache);
  EXPECT_EQ(cache.length(), 2 * kSize);
}

// Two requests can read the same text at the same time. Afterwards, one copy is enough.
TEST(BlockStore, KeepsOneCopy) {
  llm::BlockStore store;
  const std::vector<int> text = Text(2 * kSize + 1);
  llm::KvCache a(Config(), 64), b(Config(), 64);
  for (llm::KvCache* cache : {&a, &b}) Read(text, text.size(), *cache);
  for (llm::KvCache* cache : {&a, &b}) store.Keep(text, *cache);
  EXPECT_EQ(store.size(), 2u);
  EXPECT_EQ(a.blocks()[0], b.blocks()[0]);
  EXPECT_EQ(a.blocks()[1], b.blocks()[1]);
  EXPECT_NE(a.blocks()[2], b.blocks()[2]);  // They can still write to this one.
}

TEST(BlockStore, ForgetsWhatWasUsedLeastRecently) {
  llm::BlockStore store;
  std::vector<std::vector<int>> texts;
  for (int n = 0; n < 3; ++n) {
    texts.push_back(Text(2 * kSize + 1));
    texts.back()[0] = 90 + n;
    Known(store, texts.back());
  }
  EXPECT_TRUE(store.ShrinkTo(6));
  EXPECT_EQ(Known(store, texts[0]), 2 * kSize);  // Now the second one is the oldest.
  EXPECT_TRUE(store.ShrinkTo(5));
  EXPECT_EQ(store.size(), 5u);
  // Of its two blocks, the second one had to go, because it can't be found without the first.
  llm::KvCache cache(Config(), 64);
  store.Continue(texts[1], cache);
  EXPECT_EQ(cache.length(), kSize);
  EXPECT_TRUE(store.ShrinkTo(2));
  EXPECT_FALSE(store.ShrinkTo(0));  // `cache` still uses a block.
}

TEST(BlockStore, NeverForgetsWhatIsInUse) {
  llm::BlockStore store;
  std::vector<int> text = Text(3 * kSize), other = Text(3 * kSize);
  other[kSize] = 99;
  {
    llm::KvCache cache(Config(), 64);
    Known(store, text, cache);
    Known(store, other);  // Newer, but nobody uses its second and third block any more.
    EXPECT_EQ(store.size(), 5u);
    EXPECT_FALSE(store.ShrinkTo(2));
    EXPECT_EQ(store.size(), 5u);  // Forgetting some would not have helped.
    EXPECT_TRUE(store.ShrinkTo(3));
    EXPECT_TRUE(IsRight(text, cache));
    EXPECT_EQ(Known(store, text), 2 * kSize);
  }
  EXPECT_TRUE(store.ShrinkTo(0));
  EXPECT_EQ(Known(store, text), 0u);
}

// Many texts that start alike, with a small store. A list of everything that was read since its blocks were
// last forgotten isn't available from outside, so this checks what must always hold: the numbers belong to
// the text, what a cache uses stays, and a block never outlives the one before it.
TEST(BlockStore, StaysRightInARandomOrder) {
  std::mt19937 random(1);
  const auto pick = [&](std::size_t count) { return std::uniform_int_distribution<std::size_t>(0, count - 1)(random); };
  llm::BlockStore store;
  struct Reader {
    std::vector<int> text;
    llm::KvCache cache{Config(), Config().max_tokens};
  };
  std::vector<Reader> readers;
  std::size_t shared = 0, refused = 0;
  for (int step = 0; step < 20'000; ++step) {
    const std::size_t action = pick(10);
    if (action == 0 && readers.size() < 6) {
      std::vector<int> text(1 + pick(64));
      // Differs from the others in at most a few places, which are often at the start of a block.
      for (int n = 0; n < 2; ++n) text[pick(text.size()) / (kSize / 2) * (kSize / 2)] = static_cast<int>(pick(3));
      readers.push_back({.text = std::move(text)});
    } else if (action == 1 && !readers.empty()) {
      readers.erase(readers.begin() + static_cast<std::ptrdiff_t>(pick(readers.size())));
    } else if (action == 2) {
      refused += !store.ShrinkTo(pick(12));
    } else if (!readers.empty()) {
      Reader& reader = readers[pick(readers.size())];
      const std::size_t before = reader.cache.length();
      store.Continue(reader.text, reader.cache);
      shared += reader.cache.length() - before;
      ASSERT_TRUE(reader.cache.length() == before || reader.cache.length() < reader.text.size());
      Read(reader.text, 1 + pick(20), reader.cache);
      store.Keep(reader.text, reader.cache);
      ASSERT_TRUE(IsRight(reader.text, reader.cache)) << step;
    }
  }
  EXPECT_GT(shared, 10'000u);
  EXPECT_GT(refused, 100u);
  readers.clear();
  EXPECT_TRUE(store.ShrinkTo(0));
}

}  // namespace
