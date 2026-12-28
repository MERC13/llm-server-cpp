#pragma once

#include <iosfwd>
#include <span>

namespace llm {

// Runs the server until the calling thread gets SIGINT (Ctrl-C) or SIGTERM. Writes its address to `out`
// once it's ready. The arguments start with the program name, as in main(). Returns the exit code.
int RunServer(std::span<const char* const> arguments, std::ostream& out, std::ostream& error);

}  // namespace llm
