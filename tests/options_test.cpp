#include "options.h"

#include <gtest/gtest.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <string>

namespace llm {
namespace {

// The threads with this text in the file where Linux says how many processors a container may keep busy.
std::size_t ThreadsWith(std::size_t processors, const std::string& limit) {
  const auto file = std::filesystem::path(testing::TempDir()) / ("limit-" + std::to_string(::getpid()));
  std::ofstream(file) << limit << "\n";
  const std::size_t threads = DefaultThreads(processors, file);
  std::filesystem::remove(file);
  return threads;
}

TEST(DefaultThreads, UsesOneForEachCoreWithoutALimit) {
  EXPECT_EQ(ThreadsWith(32, "max 100000"), 16);
  EXPECT_EQ(DefaultThreads(32, "no/such/file"), 16);  // As it is outside of a container.
  EXPECT_EQ(ThreadsWith(1, ""), 1);
  EXPECT_EQ(ThreadsWith(0, ""), 1);  // The system doesn't know.
}

TEST(DefaultThreads, StaysWithinTheLimitOfAContainer) {
  EXPECT_EQ(ThreadsWith(32, "200000 100000"), 2);
  EXPECT_EQ(ThreadsWith(32, "250000 100000"), 2);  // A third one would be paused half of the time, and the others wait for it.
  EXPECT_EQ(ThreadsWith(32, "50000 100000"), 1);
  EXPECT_EQ(ThreadsWith(32, "3200000 100000"), 16);
  EXPECT_EQ(ThreadsWith(2, "400000 100000"), 1);
}

TEST(DefaultThreads, IgnoresALimitThatMakesNoSense) {
  for (const char* limit : {"200000", "200000 0", "0 0", "two 100000", "200000 often", "99999999999999999999999 100000", " "}) {
    EXPECT_EQ(ThreadsWith(32, limit), 16) << limit;
  }
}

}  // namespace
}  // namespace llm
