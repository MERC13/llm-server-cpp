#pragma once

#include <cstddef>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace llm {

// One tensor inside a weight file, still in the file's BF16 format. Points into the file.
struct FileTensor {
  std::vector<std::size_t> shape;
  std::span<const std::byte> bytes;
};

// Finds every tensor in a safetensors file. Throws std::runtime_error if the file breaks the
// format's rules or has a tensor that isn't BF16, so callers can trust every shape and size.
std::map<std::string, FileTensor> ParseSafetensors(std::span<const std::byte> file);

}  // namespace llm
