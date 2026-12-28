#pragma once

#include <unistd.h>

// Ends the program after a minute, for tests that would wait forever if the code is wrong.
struct Deadline {
  Deadline() { alarm(60); }
  ~Deadline() { alarm(0); }
  Deadline(const Deadline&) = delete;
  Deadline& operator=(const Deadline&) = delete;
};
