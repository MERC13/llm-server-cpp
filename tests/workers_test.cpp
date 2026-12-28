#include "kernels/workers.h"

#include <gtest/gtest.h>
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <ctime>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

// Nothing here is locked on purpose: if two threads got the same item, ThreadSanitizer would see it.
TEST(Workers, DoEveryItemExactlyOnce) {
  for (const std::size_t threads : {1, 2, 3, 8}) {
    llm::Workers workers(threads);
    EXPECT_EQ(workers.size(), threads);
    for (std::size_t count = 0; count <= 20; ++count) {
      std::vector<int> done(count, 0);
      workers.ForEach(count, [&](std::size_t first, std::size_t last) {
        for (std::size_t i = first; i < last; ++i) ++done[i];
      });
      EXPECT_EQ(done, std::vector<int>(count, 1)) << count << " items on " << threads << " threads";
    }
  }
}

TEST(Workers, ShareTheItemsEvenly) {
  llm::Workers workers(4);
  std::mutex mutex;
  std::vector<std::size_t> sizes;
  std::set<std::thread::id> threads;
  workers.ForEach(10, [&](std::size_t first, std::size_t last) {
    const std::lock_guard lock(mutex);
    sizes.push_back(last - first);
    threads.insert(std::this_thread::get_id());
  });
  std::ranges::sort(sizes);
  EXPECT_EQ(sizes, (std::vector<std::size_t>{2, 2, 3, 3}));
  EXPECT_EQ(threads.size(), 4u);
  EXPECT_TRUE(threads.contains(std::this_thread::get_id()));  // The caller works too.
}

// The next step of the model reads what the last one wrote, with no other synchronization.
TEST(Workers, FinishBeforeForEachReturns) {
  llm::Workers workers(4);
  std::vector<int> values(64, 0);
  for (int round = 1; round <= 500; ++round) {
    workers.ForEach(values.size(), [&](std::size_t first, std::size_t last) {
      for (std::size_t i = first; i < last; ++i) ++values[i];
    });
    ASSERT_EQ(std::ranges::count(values, round), 64);
  }
}

double ProcessorMilliseconds(clockid_t clock) {
  timespec used{};
  clock_gettime(clock, &used);
  return static_cast<double>(used.tv_sec) * 1e3 + static_cast<double>(used.tv_nsec) / 1e6;
}

long TimesAsleep() {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  return usage.ru_nvcsw;
}

// Falling asleep and waking up takes longer than many steps of the model.
TEST(Workers, StayAwakeBetweenStepsThatFollowClosely) {
  constexpr int kSteps = 400;
  llm::Workers workers(2);
  const std::thread::id caller = std::this_thread::get_id();
  // Whichever thread is done first has to wait for the other one.
  for (const bool caller_is_busy : {true, false}) {
    const long before = TimesAsleep();
    for (int step = 0; step < kSteps; ++step) {
      workers.ForEach(2, [&](std::size_t, std::size_t) {
        if ((std::this_thread::get_id() == caller) != caller_is_busy) return;
        const auto end = std::chrono::steady_clock::now() + std::chrono::microseconds(200);
        while (std::chrono::steady_clock::now() < end) {
        }
      });
    }
    EXPECT_LT(TimesAsleep() - before, kSteps / 4) << (caller_is_busy ? "the worker" : "the caller") << " sleeps";
  }
}

// With more threads than cores, a thread that is waiting must not keep the core from one that has work.
TEST(Workers, GiveWayToEachOtherWhenTheyShareACore) {
  constexpr int kSteps = 200;
  cpu_set_t before{}, one_core{};
  ASSERT_EQ(sched_getaffinity(0, sizeof(before), &before), 0);
  CPU_SET(sched_getcpu(), &one_core);
  ASSERT_EQ(sched_setaffinity(0, sizeof(one_core), &one_core), 0);
  {
    llm::Workers workers(2);  // The new thread stays on the same core.
    const double start = ProcessorMilliseconds(CLOCK_PROCESS_CPUTIME_ID);
    for (int step = 0; step < kSteps; ++step) workers.ForEach(2, [](std::size_t, std::size_t) {});
    // Without giving way, each step takes a millisecond or more.
    EXPECT_LT(ProcessorMilliseconds(CLOCK_PROCESS_CPUTIME_ID) - start, kSteps / 4);
  }
  ASSERT_EQ(sched_setaffinity(0, sizeof(before), &before), 0);
}

TEST(Workers, StopUsingTheProcessorAfterAMillisecond) {
  constexpr int kPauses = 20;
  llm::Workers workers(2);
  clockid_t worker{};  // Counts only the time that the worker really runs, so a busy computer is no problem.
  const std::thread::id caller = std::this_thread::get_id();
  workers.ForEach(2, [&](std::size_t, std::size_t) {
    if (std::this_thread::get_id() != caller) pthread_getcpuclockid(pthread_self(), &worker);
  });
  const double before = ProcessorMilliseconds(worker);
  for (int pause = 0; pause < kPauses; ++pause) {
    workers.ForEach(2, [](std::size_t, std::size_t) {});
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_LT(ProcessorMilliseconds(worker) - before, 1.5 * kPauses);
}

TEST(Workers, NeedAtLeastOneThread) { EXPECT_THROW(llm::Workers(0), std::invalid_argument); }

}  // namespace
