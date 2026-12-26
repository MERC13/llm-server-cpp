#include "model/mapped_file.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>

namespace {

namespace fs = std::filesystem;

static_assert(!std::is_copy_constructible_v<llm::MappedFile>,
              "MappedFile must not be copyable: two owners would both unmap the same memory");
static_assert(!std::is_copy_assignable_v<llm::MappedFile>,
              "MappedFile must not be copy-assignable, for the same reason");
static_assert(std::is_nothrow_move_constructible_v<llm::MappedFile>,
              "Moving only hands over a pointer and a size, so it should be noexcept");

// Longer than one 4096-byte page and not a multiple of it. Includes zero bytes.
std::string MakeContents() {
  std::string contents(5000, '\0');
  for (std::size_t i = 0; i < contents.size(); ++i) {
    contents[i] = static_cast<char>(i * 31 % 256);
  }
  return contents;
}

std::string ToString(std::span<const std::byte> bytes) {
  return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

// Sanitizers don't report a forgotten munmap, so ask the kernel what is still mapped.
bool IsMapped(const fs::path& path) {
  std::ifstream maps("/proc/self/maps");
  for (std::string line; std::getline(maps, line);) {
    if (line.find(path.string()) != std::string::npos) return true;
  }
  return false;
}

bool IsOpen(const fs::path& path) {
  for (const auto& entry : fs::directory_iterator("/proc/self/fd")) {
    std::error_code error;
    if (fs::read_symlink(entry.path(), error) == path) return true;
  }
  return false;
}

TEST(MappedFile, OwnsTheMappingAcrossAMove) {
  const std::string contents = MakeContents();
  const fs::path path = fs::canonical(testing::TempDir()) / "mapped_file_test.bin";
  std::ofstream(path, std::ios::binary) << contents;

  {
    std::optional<llm::MappedFile> first(std::in_place, path);
    ASSERT_TRUE(IsMapped(path)) << "the constructor did not mmap the file";
    ASSERT_EQ(first->bytes().size(), contents.size());
    EXPECT_TRUE(ToString(first->bytes()) == contents);

    const llm::MappedFile second = std::move(*first);
    first.reset();  // Destroys the moved-from object, which must not unmap the file.

    ASSERT_EQ(second.bytes().size(), contents.size());
    ASSERT_TRUE(IsMapped(path)) << "destroying the moved-from object unmapped the file";
    EXPECT_TRUE(ToString(second.bytes()) == contents);
  }

  EXPECT_FALSE(IsMapped(path)) << "the destructor did not call munmap";
  EXPECT_FALSE(IsOpen(path)) << "the file descriptor was never closed";
  fs::remove(path);
}

}  // namespace
