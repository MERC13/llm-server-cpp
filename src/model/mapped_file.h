#pragma once

#include <cstddef>
#include <filesystem>
#include <span>

namespace llm {

// Owns a read-only memory mapping of a whole file.
//
// The file must not change while it is mapped. If it shrinks, bytes past its new end read as zero
// up to the end of that page, and reading any later page raises SIGBUS.
class MappedFile {
 public:
  // Throws std::system_error if the file can't be opened or mapped.
  explicit MappedFile(const std::filesystem::path& path);
  ~MappedFile();

  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;

  // Empty for an empty file. The span stays valid when this object is moved from, because the
  // mapping keeps its address. It dangles once the object that owns the mapping is destroyed or
  // assigned a different file.
  std::span<const std::byte> bytes() const noexcept { return bytes_; }

  // Gives back the memory that reading `part` of bytes() took up. It can still be read, which gets it
  // from the file again.
  void Forget(std::span<const std::byte> part) const noexcept;

 private:
  std::span<const std::byte> bytes_;
};

}  // namespace llm
