#include "server/tokenizer.h"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "tiny_model.h"

namespace {

llm::Tokenizer TinyTokenizer() { return llm::Tokenizer(ReadFile(kTinyModel / "tokenizer.json")); }

TEST(Tokenizer, MatchesHuggingFace) {
  const llm::Tokenizer tokenizer = TinyTokenizer();
  for (const auto& expected : ExpectedTexts()) {
    const auto text = expected["text"].get<std::string>();
    const std::vector<int> tokens = expected["tokens"];
    EXPECT_EQ(tokenizer.Encode(text), tokens) << text;
    EXPECT_EQ(tokenizer.Decode(tokens), expected["decoded"].get<std::string>()) << text;
  }
}

TEST(Tokenizer, KnowsItsSpecialTokensAndSize) {
  const llm::Tokenizer tokenizer = TinyTokenizer();
  EXPECT_EQ(tokenizer.size(), 41u);
  const int end = tokenizer.Special("<|im_end|>");
  EXPECT_GE(end, 38);
  EXPECT_LT(end, 41);
  EXPECT_NE(end, tokenizer.Special("<|im_start|>"));
  EXPECT_EQ(tokenizer.Decode(std::vector<int>{end}), "");
  EXPECT_THROW(tokenizer.Special("<|nothing|>"), std::runtime_error);
  EXPECT_EQ(tokenizer.Special(tokenizer.Decode(std::vector<int>{0})), 0);
}

TEST(Tokenizer, RejectsUnusableFiles) {
  for (const std::string json : {"", "{}", "not json", "{\"model\": {\"type\": \"BPE\"}}"}) {
    EXPECT_THROW(llm::Tokenizer{json}, std::runtime_error) << json;
  }
  const std::string whole = ReadFile(kTinyModel / "tokenizer.json");
  EXPECT_THROW(llm::Tokenizer{whole.substr(0, whole.size() / 2)}, std::runtime_error);
}

TEST(Tokenizer, RejectsTextThatIsNotUtf8) {
  const llm::Tokenizer tokenizer = TinyTokenizer();
  try {
    tokenizer.Encode("ab\xff");
    FAIL() << "accepted a broken character";
  } catch (const std::invalid_argument& problem) {
    EXPECT_NE(std::string(problem.what()).find("utf-8"), std::string::npos) << problem.what();
  }
}

// The real model's scores cover more numbers than there are tokens.
TEST(Tokenizer, SkipsNumbersThatAreNotTokens) {
  const llm::Tokenizer tokenizer = TinyTokenizer();
  EXPECT_EQ(tokenizer.Decode(std::vector<int>{41, 1000, -1}), "");
  EXPECT_EQ(tokenizer.Decode({}), "");
}

TEST(Tokenizer, CanBeSharedByThreads) {
  const llm::Tokenizer tokenizer = TinyTokenizer();
  const std::string text = "the cat, the hat.";
  const std::vector<int> expected = tokenizer.Encode(text);
  std::vector<std::vector<int>> found(4);
  {
    std::vector<std::jthread> threads;
    threads.reserve(found.size());
    for (auto& tokens : found) {
      threads.emplace_back([&] {
        for (int n = 0; n < 50; ++n) tokens = tokenizer.Encode(text);
      });
    }
  }
  for (const auto& tokens : found) EXPECT_EQ(tokens, expected);
}

TEST(TextStream, PiecesAddUpToTheWholeText) {
  const llm::Tokenizer tokenizer = TinyTokenizer();
  for (const auto& expected : ExpectedChats()) {
    if (!expected.contains("tokens")) continue;
    llm::TextStream stream(tokenizer);
    std::string text;
    for (const int token : expected["tokens"]) text += stream.Add(token);
    EXPECT_EQ(text + stream.Finish(), expected["text"].get<std::string>());
  }
}

TEST(TextStream, HoldsBackUnfinishedCharacters) {
  const llm::Tokenizer tokenizer = TinyTokenizer();
  const std::vector<int> smile = tokenizer.Encode("😀");
  ASSERT_EQ(smile.size(), 4u);
  llm::TextStream stream(tokenizer);
  EXPECT_EQ(stream.Add(tokenizer.Encode("a")[0]), "a");
  for (int n = 0; n < 3; ++n) EXPECT_EQ(stream.Add(smile[static_cast<std::size_t>(n)]), "");
  EXPECT_EQ(stream.Add(smile[3]), "😀");
  EXPECT_EQ(stream.Finish(), "");

  EXPECT_EQ(stream.Add(smile[0]), "");
  EXPECT_EQ(stream.Add(tokenizer.Encode("b")[0]), "\uFFFDb");
  EXPECT_EQ(stream.Add(smile[0]), "");
  EXPECT_EQ(stream.Finish(), "\uFFFD");
  EXPECT_EQ(stream.Finish(), "");
}

}  // namespace
