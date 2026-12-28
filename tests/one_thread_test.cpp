#include "server/one_thread.h"

#include <gtest/gtest.h>

#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

TEST(OneThread, RunsEveryJobOnTheSameOtherThread) {
  llm::OneThread one;
  std::vector<std::vector<std::thread::id>> seen(4);
  {
    std::vector<std::jthread> callers;
    callers.reserve(seen.size());
    for (auto& ids : seen) {
      callers.emplace_back([&] {
        ids.reserve(50);
        for (int n = 0; n < 50; ++n) ids.push_back(one.Run([] { return std::this_thread::get_id(); }));
      });
    }
  }
  std::set<std::thread::id> all;
  for (const auto& ids : seen) {
    EXPECT_EQ(ids.size(), 50u);
    all.insert(ids.begin(), ids.end());
  }
  EXPECT_EQ(all.size(), 1u);
  EXPECT_FALSE(all.contains(std::this_thread::get_id()));
}

TEST(OneThread, PassesOnResultsAndErrors) {
  llm::OneThread one;
  EXPECT_EQ(one.Run([] { return std::string("result"); }), "result");
  EXPECT_THROW(one.Run([]() -> int { throw std::invalid_argument("wrong"); }), std::invalid_argument);
  EXPECT_EQ(one.Run([] { return 5; }), 5);  // Still works after an error.
}

}  // namespace
