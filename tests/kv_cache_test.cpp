#include "model/kv_cache.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <variant>
#include <vector>

#include "model/block_store.h"
#include "tiny_model.h"

namespace {

constexpr std::size_t kSize = llm::KvBlock::kTokens;

// The tiny model, but for texts as long as one request to the server can have by default.
const llm::ModelConfig& Config() {
  static const llm::ModelConfig config = [] {
    llm::ModelConfig tiny = llm::ParseConfig(ReadFile(kTinyModel / "config.json"));
    tiny.max_tokens = 8256;
    return tiny;
  }();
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

// The first number in the keys of one token, where the text's mark goes.
float FirstKey(const llm::KvCache& cache, std::size_t position) {
  std::vector<float> space(Config().head_size);
  return cache.Keys(1, 1, position, 1, space, llm::BestKernel())[0];
}

// Stands in for the model: adds up to `count` tokens of the text that the cache doesn't have yet.
void Read(std::span<const int> text, std::size_t count, llm::KvCache& cache) {
  for (std::size_t n = 0; n < count && cache.length() < text.size(); ++n) {
    const std::size_t position = cache.Append(1);
    cache.SetKeys(1, 1, position, std::vector<float>(Config().head_size, Mark(text, position)), llm::BestKernel());
  }
}

// Whether every token in the cache has the number that belongs to its text.
bool IsRight(std::span<const int> text, llm::KvCache& cache) {
  for (std::size_t position = 0; position < cache.length(); ++position) {
    if (FirstKey(cache, position) != Mark(text, position)) return false;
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
  std::vector<float> space;  // With 32 bits, the cache needs none.
  const auto key = [&] { return cache.Keys(1, 0, 0, 1, space, llm::BestKernel()).data(); };
  const auto value = [&] { return cache.Values(1, 0, 0, 1, space, llm::BestKernel()).data(); };
  EXPECT_EQ(cache.blocks().size(), 0u);
  cache.Append(1);
  EXPECT_EQ(cache.blocks().size(), 1u);
  const float *first_key = key(), *first_value = value();
  cache.Append(kSize - 1);
  EXPECT_EQ(cache.blocks().size(), 1u);
  cache.Append(1);
  EXPECT_EQ(cache.blocks().size(), 2u);
  cache.Append(64 - kSize - 1);
  EXPECT_EQ(cache.blocks().size(), 64 / kSize);
  EXPECT_EQ(cache.length(), 64u);
  for (const auto& block : cache.blocks()) {
    const auto& numbers = std::get<llm::Floats>(block->numbers);
    EXPECT_EQ(numbers.size(), kSize * Config().layers * 2 * Config().kv_size());
    EXPECT_EQ(numbers.capacity(), numbers.size());
  }
  // The numbers that are there never move.
  EXPECT_EQ(key(), first_key);
  EXPECT_EQ(value(), first_value);
}

TEST(KvCache, NeedsHalfTheMemoryWith16Bits) {
  llm::KvCache cache(Config(), 64, llm::CacheBits::k16);
  cache.Append(kSize + 1);
  EXPECT_EQ(cache.blocks().size(), 2u);
  for (const auto& block : cache.blocks()) {
    const auto& numbers = std::get<llm::Halves>(block->numbers);
    EXPECT_EQ(numbers.size() * sizeof(numbers[0]), kSize * Config().layers * 2 * Config().kv_size() * sizeof(float) / 2);
    EXPECT_EQ(numbers.capacity(), numbers.size());
  }
}

TEST(KvCache, RoundsTo16BitsOnlyIfItShould) {
  const std::vector<float> numbers(Config().head_size, 1.0f + 0x1p-20f), rounded(Config().head_size, 1.0f);
  for (const llm::CacheBits bits : {llm::CacheBits::k32, llm::CacheBits::k16}) {
    llm::KvCache cache(Config(), 64, bits);
    cache.Append(1);
    cache.SetKeys(0, 0, 0, numbers, llm::BestKernel());
    cache.SetValues(0, 0, 0, numbers, llm::BestKernel());
    std::vector<float> space(Config().head_size);
    const std::vector<float>& expected = bits == llm::CacheBits::k32 ? numbers : rounded;
    EXPECT_TRUE(std::ranges::equal(cache.Keys(0, 0, 0, 1, space, llm::BestKernel()), expected));
    EXPECT_TRUE(std::ranges::equal(cache.Values(0, 0, 0, 1, space, llm::BestKernel()), expected));
  }
}

TEST(KvCache, HasALimitForSharedBlocksToo) {
  llm::KvCache full(Config(), 64), cache(Config(), 2 * kSize - 1);
  full.Append(64);
  cache.Append(full.blocks()[0]);
  EXPECT_EQ(cache.length(), kSize);
  EXPECT_THROW(cache.Append(full.blocks()[1]), std::length_error);
  EXPECT_EQ(cache.length(), kSize);
  EXPECT_EQ(cache.Append(kSize - 1), kSize);
  cache.Clear();
  EXPECT_EQ(cache.length(), 0u);
  EXPECT_EQ(cache.Append(1), 0u);
  EXPECT_EQ(cache.blocks().size(), 1u);
}

TEST(KvCache, HasASeparatePlaceForEveryNumber) {
  const std::size_t length = Config().max_tokens - 5, size = Config().head_size;
  std::vector<float> token(size), space(kSize * size);
  for (const llm::CacheBits bits : {llm::CacheBits::k32, llm::CacheBits::k16}) {
    llm::KvCache cache(Config(), length, bits);
    cache.Append(length);
    // There are about 260,000 places, but 16 bits are only exact up to 2,048. So each place gets two numbers, one
    // after the other, and no other place gets the same two.
    for (const std::size_t divisor : {1, 2048}) {
      const auto number = [&](std::size_t part, std::size_t position, std::size_t i) {
        return static_cast<float>(((part * length + position) * size + i) / divisor % 2048);
      };
      const auto for_each_part = [&](const auto& use) {
        for (std::size_t n = 0; n < 2 * Config().layers * Config().kv_heads; ++n) use(n, n / 2 / Config().kv_heads, n / 2 % Config().kv_heads);
      };
      for_each_part([&](std::size_t part, std::size_t layer, std::size_t head) {
        for (std::size_t position = 0; position < length; ++position) {
          for (std::size_t i = 0; i < size; ++i) token[i] = number(part, position, i);
          if (part % 2 == 0) cache.SetKeys(layer, head, position, token, llm::BestKernel());
          else cache.SetValues(layer, head, position, token, llm::BestKernel());
        }
      });
      for_each_part([&](std::size_t part, std::size_t layer, std::size_t head) {
        // One head's part of a block can be used as a matrix, from any token to any other.
        for (std::size_t first = part % 3, count; first < length; first += count) {
          count = std::min(kSize - first % kSize, length - first);
          const std::span<const float> all = part % 2 == 0 ? cache.Keys(layer, head, first, count, space, llm::BestKernel())
                                                           : cache.Values(layer, head, first, count, space, llm::BestKernel());
          ASSERT_EQ(all.size(), count * size);
          for (std::size_t i = 0; i < all.size(); ++i) ASSERT_EQ(all[i], number(part, first + i / size, i % size));
        }
      });
    }
  }
}

TEST(BlockStore, FindsAsMuchAsItKnows) {
  llm::BlockStore store;
  const std::vector<int> text = Text(3 * kSize + 5);
  EXPECT_EQ(Known(store, text), 0u);
  EXPECT_EQ(store.size(), 3u);  // Only full blocks are kept.
  EXPECT_EQ(Known(store, text), 3 * kSize);
  EXPECT_EQ(Known(store, Text(4 * kSize)), 3 * kSize);
  EXPECT_EQ(store.size(), 4u);
}

// The real model has 151,936 tokens, so any part of a number can be the one that differs. What comes after it is
// the same, but doesn't mean the same any more.
TEST(BlockStore, TellsAlmostEqualTextsApart) {
  llm::BlockStore store;
  const std::vector<int> text = Text(30 * kSize + 5);
  Known(store, text);
  for (std::size_t n = 0; n < 30 * kSize; n += 7) {
    std::vector<int> other = text;
    other[n] ^= std::array{0x400, 0x1'0000, 0x100'0000}[n % 3];
    EXPECT_EQ(Known(store, other), n / kSize * kSize) << n;
  }
  EXPECT_GT(store.size(), 1000u);
  store.ShrinkTo(900);
  EXPECT_EQ(store.size(), 900u);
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
  store.ShrinkTo(6);
  EXPECT_EQ(Known(store, texts[0]), 2 * kSize);  // Now the second one is the oldest.
  store.ShrinkTo(5);
  EXPECT_EQ(store.size(), 5u);
  // Of its two blocks, the second one had to go, because it can't be found without the first.
  llm::KvCache cache(Config(), 64);
  store.Continue(texts[1], cache);
  EXPECT_EQ(cache.length(), kSize);
  store.ShrinkTo(2);
  EXPECT_EQ(store.size(), 2u);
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
    EXPECT_EQ(store.in_use(), 3u);
    store.ShrinkTo(4);
    EXPECT_EQ(store.size(), 4u);
    store.ShrinkTo(2);
    EXPECT_EQ(store.size(), 3u);
    EXPECT_TRUE(IsRight(text, cache));
    EXPECT_EQ(Known(store, text), 2 * kSize);
  }
  EXPECT_EQ(store.in_use(), 0u);
  store.ShrinkTo(0);
  EXPECT_EQ(Known(store, text), 0u);
}

// Many texts that start alike, with a small store. The numbers in a cache must always belong to its text, and
// what a cache uses must stay.
TEST(BlockStore, StaysRightInARandomOrder) {
  std::mt19937 random(1);
  const auto pick = [&](std::size_t count) { return std::uniform_int_distribution<std::size_t>(0, count - 1)(random); };
  llm::BlockStore store;
  struct Reader {
    std::vector<int> text;
    llm::KvCache cache{Config(), Config().max_tokens};
  };
  std::vector<Reader> readers;
  std::size_t shared = 0, kept = 0;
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
      const std::size_t most = pick(12), before = store.size(), in_use = store.in_use();
      store.ShrinkTo(most);
      ASSERT_EQ(store.size(), std::min(before, std::max(most, in_use)));
      kept += in_use > most;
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
  EXPECT_GT(kept, 100u);
}

}  // namespace
