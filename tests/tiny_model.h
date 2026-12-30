#pragma once

#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <string>

// A random model with 2 layers, and Hugging Face's answers for it. See scripts/export_reference.py.
inline const std::filesystem::path kTinyModel = LLM_TEST_DATA "/tiny";

inline std::string ReadFile(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(file), {}};
}

inline nlohmann::json ExpectedAnswers() {
  return nlohmann::json::parse(ReadFile(kTinyModel / "expected.json"));
}

// The answers to the same questions when the weights are rounded to 8 bits.
inline nlohmann::json ExpectedEightBitAnswers() {
  return nlohmann::json::parse(ReadFile(kTinyModel / "eight_bit.json"));
}

// The same with the layers rounded to 4 bits and the table of words to 8.
inline nlohmann::json ExpectedFourBitAnswers() {
  return nlohmann::json::parse(ReadFile(kTinyModel / "four_bit.json"));
}

// Hugging Face's tokens for some texts, and its answers to some chats. Some chats have no answer because
// their prompt already fills all the space.
inline nlohmann::json ExpectedTexts() { return nlohmann::json::parse(ReadFile(kTinyModel / "chats.json"))["texts"]; }
inline nlohmann::json ExpectedChats() { return nlohmann::json::parse(ReadFile(kTinyModel / "chats.json"))["chats"]; }

// Builds a safetensors file from a header and as many zero bytes of tensor data as asked for.
inline std::string WeightFile(const std::string& header, std::size_t data_size) {
  const std::uint64_t size = header.size();
  std::string file(sizeof(size), '\0');
  std::memcpy(file.data(), &size, sizeof(size));
  return file + header + std::string(data_size, '\0');
}
