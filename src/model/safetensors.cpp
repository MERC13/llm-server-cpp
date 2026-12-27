#include "model/safetensors.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>

namespace llm {
namespace {

using nlohmann::json;

// The real model's header is 32 KB. Parsing damaged JSON can take 77 times its size in memory.
constexpr std::size_t kMaxHeaderSize = 1'000'000;

[[noreturn]] void Fail(const std::string& problem) {
  throw std::runtime_error("bad weight file: " + problem);
}

// Reads a list of whole numbers that aren't negative. Anything else is an error.
std::vector<std::size_t> ReadSizes(const json& list) {
  if (!list.is_array()) throw std::runtime_error("expected a list of sizes");
  std::vector<std::size_t> sizes;
  for (const json& item : list) {
    if (!item.is_number_unsigned()) throw std::runtime_error("sizes must be whole numbers");
    sizes.push_back(item.get<std::size_t>());
  }
  return sizes;
}

// The bytes a BF16 tensor of this shape needs. Throws if that doesn't fit in 64 bits.
std::size_t ByteSize(const std::vector<std::size_t>& shape) {
  std::size_t bytes = 2;
  for (const std::size_t size : shape) {
    if (__builtin_mul_overflow(bytes, size, &bytes)) throw std::runtime_error("the shape is too large");
  }
  return bytes;
}

struct Entry {
  std::size_t begin;
  std::size_t end;
  std::string name;
  std::vector<std::size_t> shape;
};

Entry ReadEntry(const std::string& name, const json& fields) {
  if (fields.at("dtype") != "BF16") throw std::runtime_error("only BF16 tensors are supported");
  const std::vector<std::size_t> offsets = ReadSizes(fields.at("data_offsets"));
  if (offsets.size() != 2) throw std::runtime_error("data_offsets needs a begin and an end");
  Entry entry{offsets[0], offsets[1], name, ReadSizes(fields.at("shape"))};
  if (entry.end < entry.begin || entry.end - entry.begin != ByteSize(entry.shape)) {
    throw std::runtime_error("the shape and data_offsets disagree");
  }
  return entry;
}

}  // namespace

std::map<std::string, FileTensor> ParseSafetensors(std::span<const std::byte> file) {
  std::uint64_t header_size{};
  if (file.size() < sizeof(header_size)) Fail("it is too short to be a safetensors file");
  std::memcpy(&header_size, file.data(), sizeof(header_size));
  file = file.subspan(sizeof(header_size));
  if (header_size > file.size()) Fail("its header is longer than the file");
  if (header_size > kMaxHeaderSize) Fail("its header is over 1 MB");

  const std::string_view text(reinterpret_cast<const char*>(file.data()), header_size);
  const std::span<const std::byte> data = file.subspan(header_size);
  const json header = json::parse(text, nullptr, /*allow_exceptions=*/false);
  if (header.is_discarded()) Fail("its header is not valid JSON");
  if (!header.is_object()) Fail("its header is not a JSON object");

  std::vector<Entry> entries;
  for (const auto& [name, fields] : header.items()) {
    if (name == "__metadata__") continue;
    try {
      entries.push_back(ReadEntry(name, fields));
    } catch (const std::exception& error) {
      Fail(name + ": " + error.what());
    }
  }

  // The format allows no gaps or overlaps, so in file order each tensor starts where the last ended.
  std::ranges::sort(entries, {}, [](const Entry& entry) { return std::pair(entry.begin, entry.end); });
  std::map<std::string, FileTensor> tensors;
  std::size_t position = 0;
  for (Entry& entry : entries) {
    if (entry.begin != position) Fail(entry.name + ": its data leaves a gap or overlaps another tensor");
    if (entry.end > data.size()) Fail(entry.name + ": its data runs past the end of the file");
    position = entry.end;
    tensors[entry.name] = {std::move(entry.shape), data.subspan(entry.begin, entry.end - entry.begin)};
  }
  if (position != data.size()) Fail(std::to_string(data.size() - position) + " bytes belong to no tensor");
  return tensors;
}

}  // namespace llm
