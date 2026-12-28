#include "server/scheduler.h"

#include <gtest/gtest.h>

#include <chrono>
#include <ctime>
#include <functional>
#include <memory>
#include <optional>
#include <semaphore>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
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

class SchedulerTest : public testing::Test {
 protected:
  // Starts a request that notes `name` for each token it gets.
  std::shared_ptr<llm::Answer> Start(llm::Scheduler& scheduler, char name, std::size_t prompt, std::size_t count) {
    return scheduler.Start(std::vector<int>(prompt, 1), count, [this, name](int) {
      order_ += name;
      return false;
    });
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
  llm::Model model_ = llm::Model::Load(kTinyModel);
  llm::Workers workers_{2};
  llm::Workers alone_{1};  // The scheduler uses the others.
  llm::Compute compute_{.workers = workers_, .block = 4};
  std::binary_semaphore holding_{0}, go_on_{0};
  std::string order_;  // Who got a token, in order. Only the scheduler writes it, before it hands over the token.
};

TEST_F(SchedulerTest, GivesTheSameAnswersTogetherAsOneAtATime) {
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
TEST_F(SchedulerTest, KeepsAnsweringWhileItReadsANewPrompt) {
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
TEST_F(SchedulerTest, ReadsPromptsInTheOrderTheyArrive) {
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 5);
  const auto b = Start(scheduler, 'b', 5, 3);
  const auto c = Start(scheduler, 'c', 5, 1);
  go_on_.release();
  for (const auto& answer : {a, b, c}) All(*answer);
  EXPECT_EQ(order_, "a" "a" "ab" "ab" "abc");
}

// In passes with room for 4, the short prompt takes 2 passes, and the long one gets 2 tokens in each of them.
TEST_F(SchedulerTest, ReadsAShortPromptNextToALongOne) {
  compute_.block = 5;
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 12);
  const auto b = Start(scheduler, 'b', 40, 1);
  const auto c = Start(scheduler, 'c', 4, 1);
  go_on_.release();
  for (const auto& answer : {a, b, c}) All(*answer);
  EXPECT_EQ(order_, "a" "a" "ac" "aaaaaaaa" "ab");
}

TEST_F(SchedulerTest, ReadsSeveralPromptsInOnePassIfTheyFit) {
  compute_.block = 12;
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 3);
  const auto b = Start(scheduler, 'b', 5, 1), c = Start(scheduler, 'c', 2, 1), d = Start(scheduler, 'd', 3, 1);
  go_on_.release();
  for (const auto& answer : {a, b, c, d}) All(*answer);
  EXPECT_EQ(order_, "a" "acbd" "a");
}

// Nine prompts of different lengths don't show that sixteen fit, because the short ones are done too early.
TEST_F(SchedulerTest, SixteenAtOnceGetTheirOwnAnswers) {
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
TEST_F(SchedulerTest, AlwaysReadsSomeOfANewPrompt) {
  compute_.block = 1;
  llm::Scheduler scheduler(model_, compute_, {});
  const auto a = StartAndHold(scheduler, 'a', 6);
  const auto b = Start(scheduler, 'b', 1, 6);
  const auto c = Start(scheduler, 'c', 3, 1);
  go_on_.release();
  for (const auto& answer : {a, b, c}) All(*answer);
  EXPECT_EQ(order_, "a" "ab" "abc" "ab" "ab" "ab" "b");
}

TEST_F(SchedulerTest, StopsAfterTheTokenThatEndsTheAnswer) {
  const std::vector<int> expected = Alone(model_, {1, 2, 3}, 20, compute_);
  llm::Scheduler scheduler(model_, compute_, {.running = 1, .tokens = 0});
  int calls = 0;
  const auto answer = scheduler.Start({1, 2, 3}, 20, [&](int token) { return ++calls == 4 && token == expected[3]; });
  EXPECT_EQ(All(*answer), std::vector<int>(expected.begin(), expected.begin() + 4));
  EXPECT_EQ(answer->Next(always), std::nullopt);
  EXPECT_EQ(All(*scheduler.Start({1, 2, 3}, 20, never_ends)), expected);  // Its place is free again.
  EXPECT_EQ(calls, 4);
}

TEST_F(SchedulerTest, LimitsHowManyRun) {
  llm::Scheduler scheduler(model_, compute_, {.running = 2, .tokens = 1000});
  const auto a = StartAndHold(scheduler, 'a', 3);
  const auto b = Start(scheduler, 'b', 1, 3), c = Start(scheduler, 'c', 1, 2), d = Start(scheduler, 'd', 1, 1);
  go_on_.release();
  for (const auto& answer : {a, b, c, d}) All(*answer);
  EXPECT_EQ(order_, "a" "ab" "ab" "bc" "cd");
}

// What the owner decided, and memory for 16 prompts of 1,030 tokens with the longest answers by default.
TEST(SchedulerLimits, AreTheOnesWeChose) {
  EXPECT_EQ(llm::SchedulerLimits{}.running, 16u);
  EXPECT_EQ(llm::SchedulerLimits{}.tokens, 16u * (1030 + 1024));
}

TEST_F(SchedulerTest, SleepsWhenThereIsNothingToDo) {
  llm::Scheduler scheduler(model_, compute_, {});
  All(*Start(scheduler, 'a', 1, 1));
  std::this_thread::sleep_for(20ms);
  const std::clock_t before = std::clock();  // The processor time of the whole program.
  std::this_thread::sleep_for(200ms);
  EXPECT_LT(std::clock() - before, CLOCKS_PER_SEC / 10);
}

// Room for 64 tokens in total, which is as many as one request may need.
TEST_F(SchedulerTest, SetsAsideMemoryForTheWholeAnswer) {
  llm::Scheduler scheduler(model_, compute_, {.running = 16, .tokens = 10});
  const auto a = StartAndHold(scheduler, 'a', 3);                                              // Needs 4.
  const auto b = Start(scheduler, 'b', 4, 56);                                                 // Fits exactly.
  const auto c = Start(scheduler, 'c', 1, 63);                                                 // Has to wait for both,
  const auto d = Start(scheduler, 'd', 1, 1);  // and must not be overtaken by this one.
  go_on_.release();
  for (const auto& answer : {a, b, c, d}) All(*answer);
  EXPECT_EQ(order_, "aa" "ab" + std::string(55, 'b') + std::string(63, 'c') + "d");
}

TEST_F(SchedulerTest, FreesThePlaceOfAnAnswerNobodyWants) {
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

TEST_F(SchedulerTest, NoticesThatNobodyIsWaiting) {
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

TEST_F(SchedulerTest, BreaksOffEverythingWhenItStops) {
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
TEST_F(SchedulerTest, SurvivesAPassThatFails) {
  llm::Scheduler scheduler(model_, compute_, {.running = 1, .tokens = 0});
  for (int n = 0; n < 5; ++n) EXPECT_EQ(Problem(*scheduler.Start({41}, 1, never_ends)), "token 41 is not in the vocabulary");
  EXPECT_EQ(All(*scheduler.Start({1}, 63, never_ends)).size(), 63u);
  // It also frees the place of an answer that someone still holds.
  const auto failed = scheduler.Start({41}, 1, never_ends);
  EXPECT_EQ(Problem(*failed), "token 41 is not in the vocabulary");
  EXPECT_EQ(All(*scheduler.Start({1}, 63, never_ends)).size(), 63u);
}

TEST_F(SchedulerTest, RejectsLengthsTheModelCannotHandle) {
  llm::Scheduler scheduler(model_, compute_, {});
  EXPECT_THROW(scheduler.Start({}, 1, never_ends), std::invalid_argument);
  EXPECT_THROW(scheduler.Start({1}, 0, never_ends), std::invalid_argument);
  EXPECT_THROW(scheduler.Start({1}, 64, never_ends), std::invalid_argument);
  EXPECT_THROW(scheduler.Start({1}, static_cast<std::size_t>(-1), never_ends), std::invalid_argument);
}

}  // namespace
