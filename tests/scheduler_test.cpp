#include "server/scheduler.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <iterator>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <random>
#include <semaphore>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "deadline.h"
#include "tiny_model.h"

namespace {

using namespace std::chrono_literals;

const auto always = [] { return true; };
const auto never_ends = [](int) { return false; };

std::vector<int> Alone(const llm::Model& model, const std::vector<int>& prompt, std::size_t count, const llm::Compute& compute) {
  std::vector<int> tokens;
  llm::Generate(model, prompt, count, compute, [&](int token, std::span<const float>) {
    tokens.push_back(token);
    return true;
  });
  return tokens;
}

std::vector<int> All(llm::Answer& answer) {
  std::vector<int> tokens;
  while (const std::optional<int> token = answer.Next(always)) tokens.push_back(*token);
  return tokens;
}

std::string Problem(llm::Answer& answer) {
  try {
    All(answer);
  } catch (const std::runtime_error& problem) {
    return problem.what();
  }
  return "";
}

// Counts the memory blocks that exist. Every list of floats for the model's math is allocated with an alignment,
// and the functions at the end of this file note those that have the size of a block.
class CountBlocks {
 public:
  explicit CountBlocks(const llm::Model& model) {
    llm::KvCache cache = model.NewCache(1);
    cache.Append(1);
    const std::lock_guard lock(mutex);
    size = std::visit([](const auto& numbers) { return numbers.size() * sizeof(numbers[0]); }, cache.blocks()[0]->numbers);
    blocks.clear();
    most_blocks = 0;
  }
  ~CountBlocks() {
    const std::lock_guard lock(mutex);
    size = 0;
    until_failure.reset();
  }
  CountBlocks(const CountBlocks&) = delete;
  CountBlocks& operator=(const CountBlocks&) = delete;

  static std::size_t most() {
    const std::lock_guard lock(mutex);
    return most_blocks;
  }
  // Pretends once that there's no memory, after this many more blocks.
  static void FailAfter(std::size_t count) {
    const std::lock_guard lock(mutex);
    until_failure = count;
  }
  // Returns whether this memory can be used.
  static bool Add(void* memory, std::size_t its_size) {
    const std::lock_guard lock(mutex);
    if (its_size != size) return true;
    if (until_failure && (*until_failure)-- == 0) {
      until_failure.reset();
      return false;
    }
    blocks.insert(memory);
    most_blocks = std::max(most_blocks, blocks.size());
    return true;
  }
  static void Remove(void* memory) {
    const std::lock_guard lock(mutex);
    blocks.erase(memory);
  }

 private:
  inline static std::mutex mutex;
  inline static std::size_t size = 0, most_blocks = 0;
  inline static std::optional<std::size_t> until_failure;
  inline static std::set<void*> blocks;
};

// All of these run with a cache of 32-bit numbers and with one of 16, which rounded weights have.
class SchedulerTest : public testing::TestWithParam<llm::WeightBits> {
 protected:
  // Starts a request that notes `name` for each token it gets.
  std::shared_ptr<llm::Answer> Start(llm::Scheduler& scheduler, char name, const std::vector<int>& prompt, std::size_t count) {
    return scheduler.Start(prompt, count, [this, name](int) {
      order_ += name;
      return false;
    });
  }
  // The same with a prompt of this length, which has nothing in common with those of other names.
  std::shared_ptr<llm::Answer> Start(llm::Scheduler& scheduler, char name, std::size_t prompt, std::size_t count) {
    return Start(scheduler, name, std::vector<int>(prompt, name - 'a' + 1), count);
  }

  // Starts a request with 1 token to read and `count` to write, and holds the scheduler in the middle of
  // its first pass, so that whatever the test does next happens before the second one.
  std::shared_ptr<llm::Answer> StartAndHold(llm::Scheduler& scheduler, char name, std::size_t count) {
    auto answer = scheduler.Start({1}, count, [this, name, first = true](int) mutable {
      order_ += name;
      if (std::exchange(first, false)) {
        holding_.release();
        go_on_.acquire();
      }
      return false;
    });
    holding_.acquire();
    return answer;
  }

  const Deadline deadline_;
  llm::Model model_ = llm::Model::Load(kTinyModel, GetParam());
  llm::Workers workers_{2};
  llm::Workers alone_{1};  // The scheduler uses the others.
  llm::Compute compute_{.workers = workers_, .block = 4};
  std::binary_semaphore holding_{0}, go_on_{0};
  std::string order_;  // Who got a token, in order. Only the scheduler writes it, before it hands over the token.
};

TEST_P(SchedulerTest, GivesTheSameAnswersTogetherAsOneAtATime) {
  std::vector<std::vector<int>> prompts;
  for (int n = 0; n < 9; ++n) {
    prompts.emplace_back();
    for (int i = 0; i < 1 + n * n % 31; ++i) prompts.back().push_back((n * 11 + i * 7) % 41);
  }
  for (const auto& [name, kernel] : llm::SupportedKernels()) {
    for (const std::size_t block : {1, 5, 48}) {
      const llm::Compute compute{.workers = workers_, .kernel = kernel, .block = block};
      std::vector<std::vector<int>> expected;
      expected.reserve(prompts.size());
      for (const auto& prompt : prompts) expected.push_back(Alone(model_, prompt, 33 - prompt.size(), compute));
      for (const std::size_t running : {1, 4, 16}) {
        llm::Scheduler scheduler(model_, compute, {.running = running, .tokens = 1000});
        std::vector<std::shared_ptr<llm::Answer>> answers;
        answers.reserve(prompts.size());
        for (const auto& prompt : prompts) answers.push_back(scheduler.Start(prompt, 33 - prompt.size(), never_ends));
        for (std::size_t n = 0; n < prompts.size(); ++n) {
          EXPECT_EQ(All(*answers[n]), expected[n]) << name << ", blocks of " << block << ", " << running << " at once, " << n;
        }
      }
    }
  }
}

// With blocks of 4, a prompt of 20 tokens next to one answer takes 7 passes of up to 3 tokens.
TEST_P(SchedulerTest, KeepsAnsweringWhileItReadsANewPrompt) {
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 10);
  const auto b = Start(scheduler, 'b', 20, 3);
  go_on_.release();
  EXPECT_EQ(All(*a).size(), 10u);
  EXPECT_EQ(All(*b).size(), 3u);
  EXPECT_EQ(order_, "a" "aaaaaa" "ab" "ab" "ab");
}

// The first pass after `a` reads 3 tokens of b, the second its last 2 and 1 of c. Then c has 4 left, and
// there's room for 2 in each pass.
TEST_P(SchedulerTest, ReadsPromptsInTheOrderTheyArrive) {
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 5);
  const auto b = Start(scheduler, 'b', 5, 3);
  const auto c = Start(scheduler, 'c', 5, 1);
  go_on_.release();
  for (const auto& answer : {a, b, c}) All(*answer);
  EXPECT_EQ(order_, "a" "a" "ab" "ab" "abc");
}

// In passes with room for 4, the short prompt takes 2 passes, and the long one gets 2 tokens in each of them.
TEST_P(SchedulerTest, ReadsAShortPromptNextToALongOne) {
  compute_.block = 5;
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 12);
  const auto b = Start(scheduler, 'b', 40, 1);
  const auto c = Start(scheduler, 'c', 4, 1);
  go_on_.release();
  for (const auto& answer : {a, b, c}) All(*answer);
  EXPECT_EQ(order_, "a" "a" "ac" "aaaaaaaa" "ab");
}

TEST_P(SchedulerTest, ReadsSeveralPromptsInOnePassIfTheyFit) {
  compute_.block = 12;
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 3);
  const auto b = Start(scheduler, 'b', 5, 1), c = Start(scheduler, 'c', 2, 1), d = Start(scheduler, 'd', 3, 1);
  go_on_.release();
  for (const auto& answer : {a, b, c, d}) All(*answer);
  EXPECT_EQ(order_, "a" "acbd" "a");
}

// Nine prompts of different lengths don't show that sixteen fit, because the short ones are done too early.
TEST_P(SchedulerTest, SixteenAtOnceGetTheirOwnAnswers) {
  llm::Scheduler scheduler(model_, compute_, {});
  std::vector<std::shared_ptr<llm::Answer>> answers = {StartAndHold(scheduler, 'a', 40)};
  std::vector<std::vector<int>> prompts = {{1}};
  for (int n = 1; n < 16; ++n) {
    prompts.push_back({n * 2 + 5});
    answers.push_back(scheduler.Start(prompts.back(), 40, [this, n](int) {
      order_ += static_cast<char>('a' + n);
      return false;
    }));
  }
  go_on_.release();
  std::set<std::vector<int>> different;
  for (std::size_t n = 0; n < 16; ++n) {
    const std::vector<int> tokens = All(*answers[n]);
    EXPECT_EQ(tokens, Alone(model_, prompts[n], 40, {.workers = alone_})) << n;
    different.insert(tokens);
  }
  EXPECT_GT(different.size(), 10u);
  std::string expected = "a";
  for (int pass = 0; pass < 39; ++pass) expected += "abcdefghijklmnop";
  EXPECT_EQ(order_, expected + "bcdefghijklmnop");
}

// More answers than fit in a block must not keep a new prompt waiting until they are done.
TEST_P(SchedulerTest, AlwaysReadsSomeOfANewPrompt) {
  compute_.block = 1;
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 6);
  const auto b = Start(scheduler, 'b', 1, 6);
  const auto c = Start(scheduler, 'c', 3, 1);
  go_on_.release();
  for (const auto& answer : {a, b, c}) All(*answer);
  EXPECT_EQ(order_, "a" "ab" "abc" "ab" "ab" "ab" "b");
}

TEST_P(SchedulerTest, StopsAfterTheTokenThatEndsTheAnswer) {
  const std::vector<int> expected = Alone(model_, {1, 2, 3}, 20, compute_);
  llm::Scheduler scheduler(model_, compute_, {.running = 1, .tokens = 0});
  int calls = 0;
  const auto answer = scheduler.Start({1, 2, 3}, 20, [&](int token) { return ++calls == 4 && token == expected[3]; });
  EXPECT_EQ(All(*answer), std::vector<int>(expected.begin(), expected.begin() + 4));
  EXPECT_EQ(answer->Next(always), std::nullopt);
  EXPECT_EQ(All(*scheduler.Start({1, 2, 3}, 20, never_ends)), expected);  // Its place is free again.
  EXPECT_EQ(calls, 4);
}

TEST_P(SchedulerTest, LimitsHowManyRun) {
  llm::Scheduler scheduler(model_, compute_, {.running = 2, .tokens = 1000});
  const auto a = StartAndHold(scheduler, 'a', 3);
  const auto b = Start(scheduler, 'b', 1, 3), c = Start(scheduler, 'c', 1, 2), d = Start(scheduler, 'd', 1, 1);
  go_on_.release();
  for (const auto& answer : {a, b, c, d}) All(*answer);
  EXPECT_EQ(order_, "a" "ab" "ab" "bc" "cd");
}

// What the owner decided, and memory for 16 prompts of 1,040 tokens with the longest answers by default.
TEST(SchedulerLimits, AreTheOnesWeChose) {
  EXPECT_EQ(llm::SchedulerLimits{}.running, 16u);
  EXPECT_EQ(llm::SchedulerLimits{}.tokens, 16u * (1040 + 1024));
  EXPECT_EQ(llm::SchedulerLimits{}.each, llm::SchedulerLimits{}.tokens / 4);
  EXPECT_TRUE(llm::SchedulerLimits{}.sharing);
  EXPECT_EQ(llm::KvBlock::kTokens, 16u);
}

TEST_P(SchedulerTest, SleepsWhenThereIsNothingToDo) {
  llm::Scheduler scheduler(model_, compute_, {});
  All(*Start(scheduler, 'a', 1, 1));
  std::this_thread::sleep_for(20ms);
  const std::clock_t before = std::clock();  // The processor time of the whole program.
  std::this_thread::sleep_for(200ms);
  EXPECT_LT(std::clock() - before, CLOCKS_PER_SEC / 10);
}

// Room for 4 blocks of 16 tokens in total, which is as many as one request may need.
TEST_P(SchedulerTest, SetsAsideMemoryForTheWholeAnswer) {
  for (const bool sharing : {true, false}) {
    order_.clear();
    llm::Scheduler scheduler(model_, compute_, {.running = 16, .tokens = 10, .sharing = sharing});
    const auto a = StartAndHold(scheduler, 'a', 15);  // Needs a whole block.
    const auto b = Start(scheduler, 'b', 4, 44);      // Fits exactly.
    const auto c = Start(scheduler, 'c', 1, 63);      // Has to wait for both,
    const auto d = Start(scheduler, 'd', 1, 1);       // and must not be overtaken by this one.
    go_on_.release();
    for (const auto& answer : {a, b, c, d}) All(*answer);
    std::string both;
    for (int n = 0; n < 13; ++n) both += "ab";
    EXPECT_EQ(order_, "aa" + both + std::string(31, 'b') + std::string(63, 'c') + "d") << sharing;
  }
}

TEST_P(SchedulerTest, FreesThePlaceOfAnAnswerNobodyWants) {
  llm::Scheduler scheduler(model_, compute_, {.running = 1, .tokens = 1000});
  auto a = StartAndHold(scheduler, 'a', 60);
  auto b = Start(scheduler, 'b', 1, 60);
  const auto c = Start(scheduler, 'c', 1, 2);
  a.reset();
  b.reset();
  go_on_.release();
  EXPECT_EQ(All(*c).size(), 2u);
  EXPECT_EQ(order_, "acc");
  for (int n = 0; n < 5; ++n) EXPECT_EQ(All(*Start(scheduler, 'd', 1, 1)).size(), 1u);
}

TEST_P(SchedulerTest, NoticesThatNobodyIsWaiting) {
  llm::Scheduler scheduler(model_, compute_, {.running = 1, .tokens = 1000});
  const auto a = StartAndHold(scheduler, 'a', 2);
  const auto b = Start(scheduler, 'b', 1, 1);
  int asked = 0;
  const auto start = std::chrono::steady_clock::now();
  EXPECT_THROW(b->Next([&] { return ++asked < 4; }), std::runtime_error);  // While it waits,
  EXPECT_GE(std::chrono::steady_clock::now() - start, 100ms) << "it asks all the time";
  go_on_.release();
  All(*a);
  EXPECT_THROW(b->Next([] { return false; }), std::runtime_error);  // and also when it doesn't have to.
}

TEST_P(SchedulerTest, BreaksOffEverythingWhenItStops) {
  llm::Scheduler scheduler(model_, compute_, {.running = 1, .tokens = 1000});
  const auto a = StartAndHold(scheduler, 'a', 60), b = Start(scheduler, 'b', 1, 60);
  scheduler.Stop();
  go_on_.release();
  EXPECT_EQ(a->Next(always).has_value(), true);  // What was already there still arrives.
  EXPECT_EQ(Problem(*a), "the answer was broken off");
  EXPECT_EQ(Problem(*b), "the answer was broken off");
  EXPECT_EQ(order_, "a");
  EXPECT_THROW(Start(scheduler, 'c', 1, 1), std::runtime_error);
}

// Token 41 doesn't exist.
TEST_P(SchedulerTest, SurvivesAPassThatFails) {
  llm::Scheduler scheduler(model_, compute_, {.running = 1, .tokens = 0});
  for (int n = 0; n < 5; ++n) EXPECT_EQ(Problem(*scheduler.Start({41}, 1, never_ends)), "token 41 is not in the vocabulary");
  EXPECT_EQ(All(*scheduler.Start({1}, 63, never_ends)).size(), 63u);
  // It also frees the place of an answer that someone still holds.
  const auto failed = scheduler.Start({41}, 1, never_ends);
  EXPECT_EQ(Problem(*failed), "token 41 is not in the vocabulary");
  EXPECT_EQ(All(*scheduler.Start({1}, 63, never_ends)).size(), 63u);
}

TEST_P(SchedulerTest, RejectsLengthsTheModelCannotHandle) {
  llm::Scheduler scheduler(model_, compute_, {});
  EXPECT_THROW(scheduler.Start({}, 1, never_ends), std::invalid_argument);
  EXPECT_THROW(scheduler.Start({1}, 0, never_ends), std::invalid_argument);
  EXPECT_THROW(scheduler.Start({1}, 64, never_ends), std::invalid_argument);
  EXPECT_THROW(scheduler.Start({1}, static_cast<std::size_t>(-1), never_ends), std::invalid_argument);
}

// In these tests, one answer is always running, and new prompts get 3 tokens read in each pass next to it. A block
// of memory has 16 tokens.
class SharingTest : public SchedulerTest {
 protected:
  // The numbers from `first` on, as a text.
  static std::vector<int> Text(int first, std::size_t size) {
    std::vector<int> text(size);
    std::iota(text.begin(), text.end(), first);
    return text;
  }
  static std::vector<int> Join(std::vector<int> a, const std::vector<int>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
  }

  // Returns how many passes it takes to read this prompt.
  std::size_t PassesFor(llm::Scheduler& scheduler, const std::vector<int>& prompt) {
    order_.clear();
    const auto a = StartAndHold(scheduler, 'a', 15);
    const auto b = Start(scheduler, 'b', prompt, 1);
    go_on_.release();
    EXPECT_EQ(All(*b), Alone(model_, prompt, 1, {.workers = alone_}));
    All(*a);
    EXPECT_NE(order_.find('b'), std::string::npos);
    return order_.find('b') - 1;
  }
};

TEST_P(SharingTest, ReadsKnownTextOnlyOnce) {
  for (const bool sharing : {true, false}) {
    llm::Scheduler scheduler(model_, compute_, {.sharing = sharing});
    EXPECT_EQ(PassesFor(scheduler, Text(1, 33)), 11u);
    EXPECT_EQ(PassesFor(scheduler, Text(1, 33)), sharing ? 1u : 11u);  // Only the last token is new.
    EXPECT_EQ(PassesFor(scheduler, Join(Text(1, 20), Text(1, 13))), sharing ? 6u : 11u);
  }
}

// b reads the 32 tokens that all of them start with, and then each reads its own last one.
TEST_P(SharingTest, ReadsTheSameTextOnceForAllThatArriveTogether) {
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 14);
  std::vector<std::shared_ptr<llm::Answer>> answers = {a};
  for (const char name : {'b', 'c', 'd'}) answers.push_back(Start(scheduler, name, Join(Text(1, 32), {name - 'a'}), 1));
  go_on_.release();
  for (const auto& answer : answers) All(*answer);
  EXPECT_EQ(order_, "a" "aaaaaaaaaa" "ab" "acd" "a");
}

// b and c have 16 tokens in common, and each 9 more. After 6 passes, c has only 9 left to read, like b, which
// came first.
TEST_P(SharingTest, GoesSeparateWaysWhereTheTextsDiffer) {
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 14);
  const auto b = Start(scheduler, 'b', Join(Text(1, 16), Text(20, 9)), 1), c = Start(scheduler, 'c', Join(Text(1, 16), Text(30, 9)), 1);
  go_on_.release();
  for (const auto& answer : {a, b, c}) All(*answer);
  EXPECT_EQ(order_, "a" "aaaaaaaa" "ab" "aa" "ac" "a");
}

// b was first and c is shorter, so both would get a part of the room. But they start with the same 32 tokens, and
// one of them reads those with all of the room. That is b, because it was first.
TEST_P(SharingTest, DoesNotReadTheSameTextTwiceAtTheSameTime) {
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 20);
  const auto b = Start(scheduler, 'b', Join(Text(1, 32), Text(0, 6)), 1), c = Start(scheduler, 'c', Join(Text(1, 32), {9}), 1);
  go_on_.release();
  for (const auto& answer : {a, b, c}) All(*answer);
  // 11 passes of 3 tokens for the 32 tokens and the first of b's own. In the next one, c needs 1 token and b gets
  // 2, which leaves it 3 for the last one.
  EXPECT_EQ(order_, "a" "aaaaaaaaaaa" "ac" "ab" "aaaaaa");
  EXPECT_EQ(b->known(), 0u);
  EXPECT_EQ(c->known(), 32u);
}

// c is exactly one block, so it has to read all of it itself to get its token, and can't leave it to b. Each gets
// half of the room for 8 tokens, so c has its token after 4 passes. Then b has all of it for its other 17.
TEST_P(SharingTest, ReadsTheLastTokenOfItsPromptItself) {
  compute_.block = 9;
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 12);
  const auto b = Start(scheduler, 'b', Text(1, 33), 1), c = Start(scheduler, 'c', Text(1, 16), 1);
  go_on_.release();
  for (const auto& answer : {a, b, c}) All(*answer);
  EXPECT_EQ(order_, "a" "aaa" "ac" "aa" "ab" "aaaa");
}

// All of them fit in one pass, but c lets b read their common block first.
TEST_P(SharingTest, WaitsForAPromptThatEndsWithTheBlock) {
  compute_.block = 48;
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 5);
  const auto b = Start(scheduler, 'b', Text(1, 16), 1), c = Start(scheduler, 'c', Text(1, 20), 1);
  go_on_.release();
  for (const auto& answer : {a, b, c}) All(*answer);
  EXPECT_EQ(order_, "a" "ab" "ac" "aa");
}

// Room for 47 tokens in each pass. After the first of them, b has just one left to read. c still leaves that to b,
// so that nothing is read twice.
TEST_P(SharingTest, WaitsForAPromptWithOneTokenLeft) {
  compute_.block = 48;
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 6);
  const std::vector<int> text = Join(Text(1, 24), Text(3, 24));
  const auto b = Start(scheduler, 'b', text, 1), c = Start(scheduler, 'c', Join(text, {5}), 1);
  go_on_.release();
  for (const auto& answer : {a, b, c}) All(*answer);
  EXPECT_EQ(order_, "a" "a" "ab" "ac" "aa");
  EXPECT_EQ(c->known(), 48u);
}

// Room for 47 tokens in each pass. Without sharing, c can't use what b reads, so both read everything in the same
// pass. With sharing, c would wait for b.
TEST_P(SharingTest, NobodyWaitsForTextThatIsNotShared) {
  compute_.block = 48;
  llm::Scheduler scheduler(model_, compute_, {.sharing = false});
  const auto a = StartAndHold(scheduler, 'a', 4);
  const auto b = Start(scheduler, 'b', Text(1, 20), 1), c = Start(scheduler, 'c', Text(1, 20), 1);
  go_on_.release();
  for (const auto& answer : {a, b, c}) All(*answer);
  EXPECT_EQ(order_, "a" "abc" "aa");
}

// In passes with room for 4, d and b first read 2 tokens each. Then the shorter c comes, which is the first block of
// b, and gets b's share until d's client leaves. By then c has read 6 tokens of the block and b only 2, but b can't
// use a block that it has started, so it goes on itself: 2 tokens in each of the 5 passes that c still needs, and
// then its last 8 in 2 passes.
TEST_P(SharingTest, FinishesABlockThatItHasStarted) {
  compute_.block = 5;
  llm::Scheduler scheduler(model_, compute_, {});
  std::shared_ptr<llm::Answer> b, c, d;
  int passes = 0;
  const auto a = scheduler.Start({1}, 16, [&](int) {
    order_ += 'a';
    if (++passes == 1) {
      holding_.release();
      go_on_.acquire();
    }
    if (passes == 2) c = Start(scheduler, 'c', Text(1, 16), 1);
    if (passes == 5) d.reset();
    return false;
  });
  holding_.acquire();
  d = Start(scheduler, 'd', Text(20, 21), 1);
  b = Start(scheduler, 'b', Text(1, 20), 1);
  go_on_.release();
  All(*a);
  for (const auto& answer : {b, c}) All(*answer);
  EXPECT_EQ(order_, "a" "a" "aaa" "aaaa" "ac" "a" "ab" "aaaa");
}

// Their second blocks are the same, but not their first ones, so neither can use what the other one reads. Each
// pass reads one block of both.
TEST_P(SharingTest, DoesNotWaitForSomeoneWithAnotherStart) {
  compute_.block = 33;
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 6);
  const auto b = Start(scheduler, 'b', Join(Text(1, 16), Text(20, 18)), 1), c = Start(scheduler, 'c', Join(Text(2, 16), Text(20, 17)), 1);
  go_on_.release();
  for (const auto& answer : {a, b, c}) All(*answer);
  EXPECT_EQ(order_, "a" "aa" "acb" "aa");
}

// c waits for b to read their common text. When b's client leaves, c has to read it.
TEST_P(SharingTest, SomeoneElseGoesOnWhenTheReaderLeaves) {
  llm::Scheduler scheduler(model_, compute_, {.running = 3});
  std::shared_ptr<llm::Answer> b, c;
  int passes = 0;
  const auto a = scheduler.Start({1}, 20, [&](int) {
    order_ += 'a';
    if (++passes == 1) {
      holding_.release();
      go_on_.acquire();
    }
    if (passes == 4) b.reset();
    return false;
  });
  holding_.acquire();
  b = Start(scheduler, 'b', Text(1, 33), 1);
  c = Start(scheduler, 'c', Text(1, 33), 1);
  go_on_.release();
  const std::vector<int> tokens = All(*c);
  All(*a);
  EXPECT_EQ(tokens, Alone(model_, Text(1, 33), 1, {.workers = alone_}));
  EXPECT_EQ(order_, "aaaa" "aaaaaaaaaa" "ac" "aaaaa");
}

// The long b was first. c is long too and starts with the same text as the short d, which may not have to wait
// for b because of that. In passes with room for 4, c gets 2 tokens for d in each of them.
TEST_P(SharingTest, AShortPromptPassesItsTurnToWhoeverReadsItsText) {
  compute_.block = 5;
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 30);
  const auto b = Start(scheduler, 'b', Text(0, 40), 1);
  const auto c = Start(scheduler, 'c', Text(1, 40), 1);
  const auto d = Start(scheduler, 'd', Text(1, 17), 1);
  go_on_.release();
  for (const auto& answer : {a, b, c, d}) All(*answer);
  EXPECT_EQ(order_.substr(0, order_.find('d')), "a" "aaaaaaaa" "a") << order_;
}

// The next message of a chat starts with everything so far, including the answer.
TEST_P(SharingTest, KnowsItsOwnAnswers) {
  llm::Scheduler scheduler(model_, compute_, {});
  const std::vector<int> start = Text(1, 10), answer = All(*scheduler.Start(start, 40, never_ends));
  const std::vector<int> next = Join(Join(start, answer), {5});
  const auto a = StartAndHold(scheduler, 'a', 8);
  const auto b = Start(scheduler, 'b', next, 2);
  go_on_.release();
  EXPECT_EQ(All(*b), Alone(model_, next, 2, {.workers = alone_}));
  All(*a);
  EXPECT_EQ(order_, "a" "ab" "ab" "aaaaa");  // 48 of the 51 tokens were known.
}

// Memory for 5 blocks. Each request needs 3, and 2 of them are the same for all.
TEST_P(SharingTest, CountsSharedMemoryOnlyOnce) {
  for (const bool sharing : {true, false}) {
    order_.clear();
    llm::Scheduler scheduler(model_, compute_, {.tokens = 80, .sharing = sharing});
    All(*scheduler.Start(Text(1, 33), 1, never_ends));
    std::vector<std::shared_ptr<llm::Answer>> answers;
    answers.push_back(scheduler.Start(Text(1, 33), 8, [this, first = true](int) mutable {
      order_ += 'a';
      if (std::exchange(first, false)) {
        holding_.release();
        go_on_.acquire();
      }
      return false;
    }));
    holding_.acquire();
    for (const char name : {'b', 'c', 'd'}) answers.push_back(Start(scheduler, name, Text(1, 33), 2));
    go_on_.release();
    for (const auto& answer : answers) All(*answer);
    EXPECT_EQ(order_.substr(0, 6), sharing ? "aabcab" : "aaaaaa") << order_;
  }
}

// Memory for 4 blocks. The answer that is running takes one of them.
TEST_P(SharingTest, ForgetsTheOldestTextWhenItNeedsTheMemory) {
  llm::Scheduler scheduler(model_, compute_, {.tokens = 64});
  EXPECT_EQ(PassesFor(scheduler, Text(1, 31)), 11u);  // Its one full block stays.
  EXPECT_EQ(PassesFor(scheduler, Text(1, 31)), 5u);
  EXPECT_EQ(PassesFor(scheduler, Text(2, 31)), 11u);
  EXPECT_EQ(PassesFor(scheduler, Text(1, 31)), 5u);  // Both are still there.
  EXPECT_EQ(PassesFor(scheduler, Text(3, 31)), 11u);  // Needs 2 blocks, so the older one has to go,
  EXPECT_EQ(PassesFor(scheduler, Text(1, 31)), 5u);   // which isn't this one.
  EXPECT_EQ(PassesFor(scheduler, Text(2, 31)), 11u);
  EXPECT_EQ(All(*scheduler.Start(std::vector<int>(47, 5), 17, never_ends)).size(), 17u);  // Needs all 4 blocks.
  EXPECT_EQ(PassesFor(scheduler, Text(2, 31)), 11u);
}

// Memory for 4 blocks again. The second request sets aside all of them, but its answer is short.
TEST_P(SharingTest, ForgetsNothingForMemoryThatIsOnlySetAside) {
  llm::Scheduler scheduler(model_, compute_, {.tokens = 64});
  EXPECT_EQ(PassesFor(scheduler, Text(1, 31)), 11u);
  EXPECT_EQ(All(*scheduler.Start({5}, 63, [](int) { return true; })).size(), 1u);
  EXPECT_EQ(PassesFor(scheduler, Text(1, 31)), 5u);
}

// Memory for 4 blocks. One holds text that c knows, but c has to wait, because b sets aside all of them. While b
// fills them, c must not hold on to that text.
TEST_P(SharingTest, WaitsWithoutHoldingOnToMemory) {
  const CountBlocks blocks(model_);
  llm::Scheduler scheduler(model_, compute_, {.tokens = 64});
  All(*scheduler.Start(Text(1, 31), 1, never_ends));
  const auto b = StartAndHold(scheduler, 'b', 63);
  const auto c = Start(scheduler, 'c', Text(1, 31), 17);
  go_on_.release();
  for (const auto& answer : {b, c}) All(*answer);
  EXPECT_EQ(order_, std::string(63, 'b') + std::string(17, 'c'));
  EXPECT_EQ(blocks.most(), 4u);
}

// Whatever happens, there are never more blocks than fit in the memory, and all of it gets used.
TEST_P(SharingTest, NeverTakesMoreMemoryThanItMay) {
  for (const bool sharing : {true, false}) {
    std::mt19937 random(5);
    const auto pick = [&](std::size_t count) { return std::uniform_int_distribution<std::size_t>(0, count - 1)(random); };
    const CountBlocks blocks(model_);
    llm::Scheduler scheduler(model_, compute_, {.running = 6, .tokens = 160, .sharing = sharing});
    std::list<std::shared_ptr<llm::Answer>> open;
    for (int n = 0; n < 400; ++n) {
      std::vector<int> prompt = Text(static_cast<int>(pick(4)), 1 + pick(36));
      const std::size_t count = 1 + pick(63 - prompt.size());
      open.push_back(scheduler.Start(std::move(prompt), count, never_ends));
      if (pick(5) == 0) open.erase(std::next(open.begin(), static_cast<std::ptrdiff_t>(pick(open.size()))));
      while (open.size() > pick(12)) {
        All(*open.front());
        open.pop_front();
      }
    }
    EXPECT_EQ(blocks.most(), 10u) << sharing;
  }
}

// b and c take part in the same pass. There's memory for b's 3 blocks but not for c's, so the pass breaks off
// before anything is computed. Nobody may use what is in b's blocks.
TEST_P(SharingTest, NobodyGetsTextFromAPassThatFailed) {
  const CountBlocks blocks(model_);
  compute_.block = 100;
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 6);
  const auto b = Start(scheduler, 'b', Text(1, 33), 1), c = Start(scheduler, 'c', Text(5, 33), 1);
  CountBlocks::FailAfter(3);
  go_on_.release();
  for (const auto& answer : {a, b, c}) EXPECT_EQ(Problem(*answer), "std::bad_alloc");
  const auto again = scheduler.Start(Text(1, 33), 20, never_ends);
  EXPECT_EQ(All(*again), Alone(model_, Text(1, 33), 20, {.workers = alone_}));
  EXPECT_EQ(again->known(), 0u);
}

TEST_P(SharingTest, LimitsWhatOneRequestCanSetAside) {
  llm::Scheduler scheduler(model_, compute_, {.tokens = 0, .each = 40});
  EXPECT_EQ(All(*scheduler.Start(Text(1, 30), 10, never_ends)).size(), 10u);
  try {
    scheduler.Start(Text(1, 30), 11, never_ends);
    ADD_FAILURE() << "it should be too long";
  } catch (const std::invalid_argument& problem) {
    EXPECT_STREQ(problem.what(), "one request can use 40 tokens, but the prompt has 30 and the answer may have 11");
  }
}

TEST_P(SharingTest, SaysHowMuchWasKnown) {
  llm::Scheduler scheduler(model_, compute_, {});
  const auto known = [&](const std::vector<int>& prompt) {
    const auto answer = scheduler.Start(prompt, 5, never_ends);
    All(*answer);
    return answer->known();
  };
  EXPECT_EQ(known(Text(1, 33)), 0u);
  EXPECT_EQ(known(Text(1, 33)), 32u);
  EXPECT_EQ(known(Text(1, 32)), 16u);
  EXPECT_EQ(known(Text(1, 10)), 0u);
}

// Requests with many starts in common arrive and leave at random, with so little memory that text is forgotten
// all the time. Every answer must be the one the model gives alone. Some texts are much longer than the tiny model
// was made for, because a mistake can depend on how many blocks come before.
TEST_P(SharingTest, NeverChangesAnAnswer) {
  llm::ModelConfig config = model_.config();
  config.max_tokens = 1000;
  const std::string weights = ReadFile(kTinyModel / "model.safetensors");
  const llm::Model model(config, std::as_bytes(std::span(weights)), GetParam());
  std::mt19937 random(3);
  const auto pick = [&](std::size_t count) { return std::uniform_int_distribution<std::size_t>(0, count - 1)(random); };
  struct Load {
    std::size_t longest, block, requests;
    bool sharing;
  };
  for (const Load& load : {Load{40, 3, 150, true}, {40, 20, 150, true}, {40, 48, 150, true}, {250, 48, 50, true}, {40, 20, 150, false}}) {
    compute_.block = load.block;
    llm::Scheduler scheduler(model, compute_, {.running = 6, .tokens = 4 * load.longest, .each = 500, .sharing = load.sharing});
    std::map<std::vector<int>, std::vector<int>> known;
    std::list<std::tuple<std::vector<int>, std::size_t, std::shared_ptr<llm::Answer>>> open;
    for (std::size_t n = 0; n < load.requests; ++n) {
      std::vector<int> prompt = Text(static_cast<int>(pick(2)), 1 + pick(load.longest));
      for (int& token : prompt) token %= 41;
      if (pick(3) == 0) prompt[pick(prompt.size())] = static_cast<int>(pick(3));
      const std::size_t count = 1 + pick(24);
      open.emplace_back(prompt, count, scheduler.Start(prompt, count, never_ends));
      if (pick(5) == 0) open.erase(std::next(open.begin(), static_cast<std::ptrdiff_t>(pick(open.size()))));
      while (open.size() > pick(12)) {
        const auto& [text, size, answer] = open.front();
        std::vector<int>& expected = known[text];
        if (expected.empty()) expected = Alone(model, text, 24, {.workers = alone_});
        ASSERT_EQ(All(*answer), std::vector<int>(expected.begin(), expected.begin() + static_cast<std::ptrdiff_t>(size)));
        open.pop_front();
      }
    }
  }
}

const auto kFormats = testing::Values(llm::WeightBits::k32, llm::WeightBits::k8);
const auto name_of = [](const auto& info) { return info.param == llm::WeightBits::k32 ? "with32Bits" : "with8Bits"; };
INSTANTIATE_TEST_SUITE_P(Weights, SchedulerTest, kFormats, name_of);
INSTANTIATE_TEST_SUITE_P(Weights, SharingTest, kFormats, name_of);

}  // namespace

void* operator new(std::size_t size, std::align_val_t alignment) {
  const auto step = static_cast<std::size_t>(alignment);
  void* memory = std::aligned_alloc(step, (size + step - 1) / step * step);
  if (memory == nullptr) throw std::bad_alloc();
  if (!CountBlocks::Add(memory, size)) {
    std::free(memory);
    throw std::bad_alloc();
  }
  return memory;
}

void operator delete(void* memory, std::align_val_t /*alignment*/) noexcept {
  CountBlocks::Remove(memory);
  std::free(memory);
}
