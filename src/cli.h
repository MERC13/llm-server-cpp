#pragma once

#include <iosfwd>
#include <span>

namespace llm {

// Reads one prompt of token IDs per line from `in` and writes one line of new token IDs for each.
// Prompts run one after another, each on all the threads. The arguments start with the program name,
// as in main(). --scores saves the scores of prompt N to prefix + N as 32-bit floats, and --stats
// reports times on `error`. With "likelihood" instead of a number of tokens, it writes how likely the model finds
// each token of a prompt after the first, as natural logarithms of probabilities. Returns the exit code.
int RunCli(std::span<const char* const> arguments, std::istream& in, std::ostream& out, std::ostream& error);

}  // namespace llm
