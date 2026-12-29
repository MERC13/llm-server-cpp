#include "model/mapped_file.h"

#include <gtest/gtest.h>
#include <unistd.h>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <optional>
#include <span>
#include <sstream>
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

// The kernel's permissions for this file's mapping, such as "r--p", or "" if it isn't mapped.
// Sanitizers don't report a forgotten munmap, so the tests ask the kernel instead.
std::string MappingPermissions(const fs::path& path) {
  std::ifstream maps("/proc/self/maps");
  for (std::string line; std::getline(maps, line);) {
    if (line.find(path.string()) == std::string::npos) continue;
    std::istringstream fields(line);
    std::string addresses, permissions;
    fields >> addresses >> permissions;
    return permissions;
  }
  return "";
}

bool IsMapped(const fs::path& path) { return !MappingPermissions(path).empty(); }

bool IsOpen(const fs::path& path) {
  for (const auto& entry : fs::directory_iterator("/proc/self/fd")) {
    std::error_code error;
    if (fs::read_symlink(entry.path(), error) == path) return true;
  }
  return false;
}

// Opens a path that must fail and returns its error, which is empty if nothing was thrown. Every
// error must name the path.
std::error_code OpenError(const fs::path& path) {
  try {
    llm::MappedFile file(path);
  } catch (const std::system_error& error) {
    EXPECT_NE(std::string(error.what()).find(path.string()), std::string::npos) << error.what();
    return error.code();
  }
  return {};
}

TEST(MappedFile, OwnsTheMappingAcrossAMove) {
  const std::string contents = MakeContents();
  const TempPath path("move");
  path.Write(contents);

  {
    std::optional<llm::MappedFile> first(std::in_place, path.get());
    ASSERT_TRUE(IsMapped(path.get())) << "the constructor did not mmap the file";
    EXPECT_EQ(MappingPermissions(path.get()), "r--p") << "the mapping should be read-only";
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

TEST(MappedFile, MissingFileThrows) {
  const TempPath path("missing");

  const std::error_code error = OpenError(path.get());

  EXPECT_EQ(error, std::errc::no_such_file_or_directory);
}

// open() accepts a directory, so this is a failure after the descriptor exists.
TEST(MappedFile, DirectoryThrowsAndClosesTheDescriptor) {
  const TempPath path("directory");
  fs::create_directory(path.get());

  const std::error_code error = OpenError(path.get());

  EXPECT_EQ(error, std::errc::is_a_directory);
  EXPECT_FALSE(IsOpen(path.get())) << "the constructor threw without closing the descriptor";
}

// A pipe reports a size of zero even when it holds data, so it must not look like an empty file.
TEST(MappedFile, PipeThrows) {
  int ends[2];
  ASSERT_EQ(pipe(ends), 0);
  ASSERT_EQ(write(ends[1], "data", 4), 4);

  const std::error_code error = OpenError("/proc/self/fd/" + std::to_string(ends[0]));
  close(ends[0]);
  close(ends[1]);

  EXPECT_EQ(error, std::errc::no_such_device) << "a pipe must not look like an empty file";
}

// A sysfs file opens and reports a size, but the kernel refuses to map it.
TEST(MappedFile, FailedMmapThrowsAndClosesTheDescriptor) {
  const fs::path path = "/sys/devices/system/cpu/online";
  ASSERT_GT(fs::file_size(path), 0u) << "this test needs a file that opens but can't be mapped";

  const std::error_code error = OpenError(path);

  EXPECT_EQ(error, std::errc::no_such_device);
  EXPECT_FALSE(IsOpen(path)) << "the constructor threw without closing the descriptor";
}

// With standard input closed, as in many background servers, open() returns descriptor 0.
TEST(MappedFile, WorksWhenTheDescriptorIsZero) {
  const TempPath path("zero");
  path.Write("weights");
  const int saved_stdin = dup(STDIN_FILENO);
  close(STDIN_FILENO);

  std::string contents;
  EXPECT_NO_THROW(contents = ToString(llm::MappedFile(path.get()).bytes()));
  const bool left_open = IsOpen(path.get());
  if (saved_stdin >= 0) {
    dup2(saved_stdin, STDIN_FILENO);
    close(saved_stdin);
  }

  EXPECT_EQ(contents, "weights");
  EXPECT_FALSE(left_open) << "descriptor 0 was never closed";
}

// mmap rejects a length of zero, so this needs its own path.
TEST(MappedFile, EmptyFileHasNoBytes) {
  const TempPath path("empty");
  path.Write("");

  const llm::MappedFile file(path.get());

  EXPECT_TRUE(file.bytes().empty());
  EXPECT_FALSE(IsOpen(path.get())) << "the file descriptor was never closed";
}

// How much of the file's mapping is in memory, in bytes.
std::size_t InMemory(const fs::path& path) {
  std::ifstream maps("/proc/self/smaps");
  bool found = false;
  for (std::string line; std::getline(maps, line);) {
    if (line.find(path.string()) != std::string::npos) found = true;
    if (found && line.starts_with("Rss:")) return std::stoul(line.substr(4)) * 1024;
  }
  return 0;
}

TEST(MappedFile, GivesBackMemoryButCanStillBeRead) {
  const TempPath path("forget");
  std::string contents;
  for (int n = 0; n < 40; ++n) contents += MakeContents(n);
  path.Write(contents);
  // When memory is short, the system also takes pages back on its own. So if less is in memory than expected, try
  // again. More than expected is always a mistake.
  std::vector<std::size_t> found;
  const std::size_t pages = (contents.size() + 4095) / 4096;
  const std::vector<std::size_t> expected = {pages * 4096, (pages - 26) * 4096, 0};
  for (int attempt = 0; attempt < 50 && found != expected; ++attempt) {
    const llm::MappedFile file(path.get());
    ASSERT_EQ(ToString(file.bytes()), contents);
    found = {InMemory(path.get())};

    // Starts near the end of page 12 and ends in page 37. Nothing may be read before measuring, because
    // the system would bring in neighbouring pages too.
    file.Forget(file.bytes().subspan(53000, 100000));
    found.push_back(InMemory(path.get()));
    ASSERT_EQ(ToString(file.bytes()), contents);

    file.Forget(file.bytes());
    found.push_back(InMemory(path.get()));
    for (std::size_t i = 0; i < expected.size(); ++i) ASSERT_LE(found[i], expected[i]) << i;
  }
  EXPECT_EQ(found, expected);
}

}  // namespace
