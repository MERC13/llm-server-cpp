#pragma once

#include <iosfwd>
#include <span>

namespace llm {

// Reads one prompt of token IDs per line from `in` and writes one line of new token IDs for each.
// Every prompt runs on its own thread, and all of them share one model. The arguments start with the
// program name, as in main(). With a prefix for score files, prompt N's scores go to prefix + N.
// Returns the exit code.
int RunCli(std::span<const char* const> arguments, std::istream& in, std::ostream& out, std::ostream& error);

}  // namespace llm
