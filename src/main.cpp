#include <iostream>
#include <span>

#include "cli.h"

int main(int argc, char** argv) { return llm::RunCli(std::span(argv, argc), std::cin, std::cout, std::cerr); }
