#include "model/mapped_file.h"

#include <gtest/gtest.h>
#include <unistd.h>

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
static_assert(std::is_nothrow_move_assignable_v<llm::MappedFile>,
              "Move assignment should be noexcept, for the same reason");

// A path no other test process uses, removed at the end even if the test stops early.
class TempPath {
 public:
  explicit TempPath(const std::string& name)
      : path_(fs::canonical(testing::TempDir()) / (std::to_string(getpid()) + "_" + name)) {}
  ~TempPath() {
    std::error_code error;
    fs::remove(path_, error);
  }
  TempPath(const TempPath&) = delete;
  TempPath& operator=(const TempPath&) = delete;

  const fs::path& get() const { return path_; }
  void Write(const std::string& contents) const {
    std::ofstream(path_, std::ios::binary) << contents;
  }

 private:
  fs::path path_;
};

// Longer than one 4096-byte page and not a multiple of it. Includes zero bytes.
std::string MakeContents(int seed = 31) {
  std::string contents(5000, '\0');
  for (std::size_t i = 0; i < contents.size(); ++i) {
    contents[i] = static_cast<char>(i * seed % 256);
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

// Opens a path that must fail and returns the error, or nothing if it didn't throw.
std::optional<std::system_error> OpenError(const fs::path& path) {
  try {
    llm::MappedFile file(path);
  } catch (const std::system_error& error) {
    return error;
  }
  return std::nullopt;
}

TEST(MappedFile, OwnsTheMappingAcrossAMove) {
  const std::string contents = MakeContents();
  const TempPath path("move");
  path.Write(contents);

  {
    std::optional<llm::MappedFile> first(std::in_place, path.get());
    ASSERT_TRUE(IsMapped(path.get())) << "the constructor did not mmap the file";
    ASSERT_EQ(first->bytes().size(), contents.size());
    EXPECT_TRUE(ToString(first->bytes()) == contents);

    const llm::MappedFile second = std::move(*first);
    first.reset();  // Destroys the moved-from object, which must not unmap the file.

    ASSERT_EQ(second.bytes().size(), contents.size());
    ASSERT_TRUE(IsMapped(path.get())) << "destroying the moved-from object unmapped the file";
    EXPECT_TRUE(ToString(second.bytes()) == contents);
  }

  EXPECT_FALSE(IsMapped(path.get())) << "the destructor did not call munmap";
  EXPECT_FALSE(IsOpen(path.get())) << "the file descriptor was never closed";
}

TEST(MappedFile, MoveAssignmentReleasesTheOldMapping) {
  const TempPath old_path("old");
  const TempPath new_path("new");
  const std::string new_contents = MakeContents(17);
  old_path.Write(MakeContents());
  new_path.Write(new_contents);

  {
    llm::MappedFile target(old_path.get());
    {
      llm::MappedFile source(new_path.get());
      target = std::move(source);
      EXPECT_FALSE(IsMapped(old_path.get())) << "the target's old mapping leaked";
    }  // Destroys the moved-from source, which must not unmap the new file.

    ASSERT_TRUE(IsMapped(new_path.get())) << "destroying the source unmapped the file";
    ASSERT_EQ(target.bytes().size(), new_contents.size());
    EXPECT_TRUE(ToString(target.bytes()) == new_contents);
  }

  EXPECT_FALSE(IsMapped(new_path.get())) << "the destructor did not call munmap";
}

TEST(MappedFile, MissingFileThrowsAndNamesThePath) {
  const TempPath path("missing");

  const auto error = OpenError(path.get());

  ASSERT_TRUE(error.has_value()) << "opening a missing file did not throw";
  EXPECT_EQ(error->code(), std::errc::no_such_file_or_directory);
  EXPECT_NE(std::string(error->what()).find(path.get().string()), std::string::npos)
      << error->what();
}

// open() accepts a directory, so this is a failure after the descriptor exists.
TEST(MappedFile, DirectoryThrowsAndClosesTheDescriptor) {
  const TempPath path("directory");
  fs::create_directory(path.get());

  const auto error = OpenError(path.get());

  ASSERT_TRUE(error.has_value()) << "opening a directory did not throw";
  EXPECT_EQ(error->code(), std::errc::is_a_directory) << error->what();
  EXPECT_FALSE(IsOpen(path.get())) << "the constructor threw without closing the descriptor";
}

// mmap rejects a length of zero, so this needs its own path.
TEST(MappedFile, EmptyFileHasNoBytes) {
  const TempPath path("empty");
  path.Write("");

  const llm::MappedFile file(path.get());

  EXPECT_TRUE(file.bytes().empty());
  EXPECT_FALSE(IsOpen(path.get())) << "the file descriptor was never closed";
}

}  // namespace
