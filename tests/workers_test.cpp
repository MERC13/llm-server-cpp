#include "kernels/workers.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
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
  for (int round = 1; round <= 2000; ++round) {
    workers.ForEach(values.size(), [&](std::size_t first, std::size_t last) {
      for (std::size_t i = first; i < last; ++i) ++values[i];
    });
    ASSERT_EQ(std::ranges::count(values, round), 64);
  }
}

TEST(Workers, NeedAtLeastOneThread) { EXPECT_THROW(llm::Workers(0), std::invalid_argument); }

}  // namespace
