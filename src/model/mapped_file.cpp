#include "model/mapped_file.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <string>
#include <system_error>
#include <utility>

namespace llm {
namespace {

[[noreturn]] void ThrowError(int error, const char* action, const std::filesystem::path& path) {
  throw std::system_error(error, std::generic_category(),
                          std::string("cannot ") + action + " " + path.string());
}

// Closes the descriptor on every way out of the constructor. If the constructor throws,
// ~MappedFile doesn't run, but the destructors of finished local objects do.
class ScopedFd {
 public:
  explicit ScopedFd(int fd) : fd_(fd) {}
  ~ScopedFd() {
    if (fd_ >= 0) ::close(fd_);
  }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;

  int get() const { return fd_; }

 private:
  int fd_;
};

}  // namespace

MappedFile::MappedFile(const std::filesystem::path& path) {
  const ScopedFd fd(::open(path.c_str(), O_RDONLY));
  if (fd.get() < 0) ThrowError(errno, "open", path);

  struct stat info {};
  if (::fstat(fd.get(), &info) != 0) ThrowError(errno, "stat", path);
  // open() accepts directories and pipes. A pipe's size is always 0, so without this check a pipe
  // full of data would look like an empty file.
  if (S_ISDIR(info.st_mode)) ThrowError(EISDIR, "map", path);
  if (!S_ISREG(info.st_mode)) ThrowError(ENODEV, "map", path);

  const auto size = static_cast<std::size_t>(info.st_size);
  if (size == 0) return;  // mmap rejects a length of zero.

  void* address = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd.get(), 0);
  if (address == MAP_FAILED) ThrowError(errno, "map", path);
  bytes_ = {static_cast<const std::byte*>(address), size};
}

MappedFile::~MappedFile() {
  if (!bytes_.empty()) ::munmap(const_cast<std::byte*>(bytes_.data()), bytes_.size());
}

void MappedFile::Forget(std::span<const std::byte> part) const noexcept {
  // This works on whole pages. The mapping starts on one, so count from there.
  const auto offset = static_cast<std::size_t>(part.data() - bytes_.data());
  const std::size_t into_page = offset % static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  ::madvise(const_cast<std::byte*>(part.data() - into_page), part.size() + into_page, MADV_DONTNEED);
}

MappedFile::MappedFile(MappedFile&& other) noexcept : bytes_(std::exchange(other.bytes_, {})) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  // `taken` ends up holding this object's old mapping and unmaps it on return.
  MappedFile taken(std::move(other));
  std::swap(bytes_, taken.bytes_);
  return *this;
}

}  // namespace llm
