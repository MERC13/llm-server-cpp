#include "server/shared.h"

#include <gtest/gtest.h>

#include <chrono>
#include <semaphore>
#include <stop_token>
#include <thread>
#include <vector>

#include "deadline.h"

namespace {

using namespace std::chrono_literals;

TEST(Shared, LetsOnlyOneThreadInAtATime) {
  llm::Shared<int> count;
  {
    std::vector<std::jthread> threads(4);
    for (std::jthread& thread : threads) {
      thread = std::jthread([&] {
        for (int n = 0; n < 50000; ++n) count.Use([](int& value) { ++value; });
      });
    }
  }
  EXPECT_EQ(count.Use([](int& value) { return value; }), 200000);
}

// The other thread changes the value after the first look, so only being woken up can end the wait.
TEST(Shared, WakesUpWhoeverWaits) {
  const Deadline deadline;
  for (const bool limited : {true, false}) {
    llm::Shared<bool> value;
    std::counting_semaphore<> looked{0};
    const std::jthread other([&] {
      looked.acquire();
      value.Use([](bool& now) { now = true; });
    });
    const auto ready = [&](bool now) {
      looked.release();
      return now;
    };
    if (limited) {
      EXPECT_TRUE(value.WaitFor(1h, ready));
    } else {
      value.Wait({}, ready);
    }
    EXPECT_TRUE(value.Use([](bool& now) { return now; }));
  }
}

TEST(Shared, DoesNotWaitForever) {
  const Deadline deadline;
  llm::Shared<int> value;
  const auto never = [](int) { return false; };
  const auto start = std::chrono::steady_clock::now();
  EXPECT_FALSE(value.WaitFor(100ms, never));
  EXPECT_GE(std::chrono::steady_clock::now() - start, 100ms);
  std::stop_source stop;
  std::counting_semaphore<> waiting{0};
  const std::jthread other([&] {
    waiting.acquire();
    stop.request_stop();
  });
  value.Wait(stop.get_token(), [&](int) {
    waiting.release();
    return false;
  });
}

}  // namespace
