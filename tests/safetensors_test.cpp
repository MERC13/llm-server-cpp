#include "model/safetensors.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "tiny_model.h"

namespace {

std::span<const std::byte> Bytes(const std::string& text) {
  return std::as_bytes(std::span(text));
}

// The error for a file that must be rejected, or "" if it was accepted.
std::string ParseError(const std::string& file) {
  try {
    llm::ParseSafetensors(Bytes(file));
  } catch (const std::runtime_error& error) {
    return error.what();
  }
  return "";
}

std::string Entry(const std::string& shape, const std::string& offsets) {
  return R"({"dtype":"BF16","shape":)" + shape + R"(,"data_offsets":)" + offsets + "}";
}

TEST(Safetensors, FindsEachTensor) {
  // The names sort in a different order from the data, and the header has metadata and the space
  // padding the format allows.
  const std::string file = WeightFile(R"({"__metadata__":{"format":"pt"},"a":)" + Entry("[3]", "[8,14]") +
                                          R"(,"b":)" + Entry("[2,2]", "[0,8]") + R"(,"empty":)" +
                                          Entry("[0,5]", "[14,14]") + "}   ",
                                      14);

  const auto tensors = llm::ParseSafetensors(Bytes(file));

  ASSERT_EQ(tensors.size(), 3u);
  EXPECT_EQ(tensors.at("b").shape, (std::vector<std::size_t>{2, 2}));
  EXPECT_EQ(tensors.at("b").bytes.size(), 8u);
  EXPECT_EQ(tensors.at("b").bytes.data(), Bytes(file).data() + file.size() - 14);
  EXPECT_EQ(tensors.at("a").bytes.size(), 6u);
  EXPECT_EQ(tensors.at("a").bytes.data(), Bytes(file).data() + file.size() - 6);
  EXPECT_TRUE(tensors.at("empty").bytes.empty());
}

TEST(Safetensors, RejectsABadHeaderLength) {
  EXPECT_NE(ParseError("").find("too short"), std::string::npos);
  EXPECT_NE(ParseError(std::string(7, '\0')).find("too short"), std::string::npos);
  EXPECT_NE(ParseError(std::string(8, '\0')).find("not valid JSON"), std::string::npos);
  const std::string good = WeightFile("{}", 0);
  EXPECT_EQ(ParseError(good), "");
  EXPECT_NE(ParseError(good.substr(0, good.size() - 1)).find("longer than the file"), std::string::npos);
  EXPECT_NE(ParseError(std::string(16, '\xff')).find("longer than the file"), std::string::npos);
}

TEST(Safetensors, LimitsTheHeaderSize) {
  EXPECT_EQ(ParseError(WeightFile("{}" + std::string(999'998, ' '), 0)), "");
  EXPECT_NE(ParseError(WeightFile("{}" + std::string(999'999, ' '), 0)).find("over 1 MB"), std::string::npos);
}

struct BadHeader {
  std::string header;
  std::size_t data_size;
  std::string error;
};

TEST(Safetensors, RejectsDamagedHeaders) {
  const std::vector<BadHeader> cases = {
      {R"({"a":)", 0, "not valid JSON"},
      {"[]", 0, "not a JSON object"},
      {R"({"a":5})", 0, "a: "},
      {R"({"a":{"dtype":"BF16","shape":[1]}})", 2, "a: "},
      {R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})", 4, "a: only BF16"},
      {R"({"a":{"dtype":7,"shape":[1],"data_offsets":[0,2]}})", 2, "a: "},
      {R"({"a":)" + Entry("[-1]", "[0,2]") + "}", 2, "a: "},
      {R"({"a":)" + Entry("[1.5]", "[0,2]") + "}", 2, "a: "},
      {R"({"a":)" + Entry("3", "[0,6]") + "}", 6, "a: "},
      {R"({"a":)" + Entry("[1]", "[0]") + "}", 2, "a: "},
      {R"({"a":)" + Entry("[1]", "[0,2,4]") + "}", 2, "a: "},
      {R"({"a":)" + Entry("[1]", "[-2,0]") + "}", 2, "a: "},
      // The shape and the offsets disagree about the size, in both directions.
      {R"({"a":)" + Entry("[2]", "[0,2]") + "}", 2, "a: "},
      {R"({"a":)" + Entry("[1]", "[0,4]") + "}", 4, "a: "},
      // Sizes chosen to wrap around to 0 or 2 bytes in 64-bit math.
      {R"({"a":)" + Entry("[4294967296,4294967296]", "[0,0]") + "}", 0, "a: "},
      {R"({"a":)" + Entry("[9223372036854775809]", "[0,2]") + "}", 2, "a: "},
      // Data past the end of the file, backwards, with a gap, overlapping, or left over.
      {R"({"a":)" + Entry("[2]", "[0,4]") + "}", 2, "a: "},
      {R"({"a":)" + Entry("[1]", "[2,0]") + "}", 2, "a: "},
      {R"({"a":)" + Entry("[1]", "[2,4]") + "}", 4, "a: "},
      {R"({"a":)" + Entry("[2]", "[0,4]") + R"(,"b":)" + Entry("[2]", "[2,6]") + "}", 6, "b: "},
      {R"({"a":)" + Entry("[1]", "[0,2]") + "}", 4, "2 bytes"},
      // From 2 back to 0 is as far as 2^64 - 2 bytes ahead, which is what this shape needs.
      {R"({"a":)" + Entry("[9223372036854775807]", "[2,0]") + R"(,"b":)" + Entry("[1]", "[0,2]") + "}", 2, "a: the shape"},
  };
  for (const BadHeader& bad : cases) {
    const std::string error = ParseError(WeightFile(bad.header, bad.data_size));
    EXPECT_NE(error.find(bad.error), std::string::npos) << bad.header << "\n gave: " << error;
  }
}

}  // namespace
