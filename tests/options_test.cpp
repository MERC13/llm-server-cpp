#include "options.h"

#include <gtest/gtest.h>

namespace llm {
namespace {

TEST(DefaultThreads, UsesOneForEachCoreWithoutALimit) {
  EXPECT_EQ(DefaultThreads(32, "max 100000"), 16);
  EXPECT_EQ(DefaultThreads(32, ""), 16);  // Outside of a container, there's no file.
  EXPECT_EQ(DefaultThreads(1, ""), 1);
  EXPECT_EQ(DefaultThreads(0, ""), 1);  // The system doesn't know.
}

TEST(DefaultThreads, StaysWithinTheLimitOfAContainer) {
  EXPECT_EQ(DefaultThreads(32, "200000 100000"), 2);
  EXPECT_EQ(DefaultThreads(32, "250000 100000"), 2);  // A third one would be paused half of the time, and the others wait for it.
  EXPECT_EQ(DefaultThreads(32, "50000 100000"), 1);
  EXPECT_EQ(DefaultThreads(32, "3200000 100000"), 16);
  EXPECT_EQ(DefaultThreads(2, "400000 100000"), 1);
}

TEST(DefaultThreads, IgnoresALimitThatMakesNoSense) {
  for (const char* limit : {"200000", "200000 0", "0 0", "two 100000", "200000 often", "99999999999999999999999 100000", " "}) {
    EXPECT_EQ(DefaultThreads(32, limit), 16) << limit;
  }
}

}  // namespace
}  // namespace llm
