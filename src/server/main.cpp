#include "server/program.h"

#include <iostream>

int main(int argc, char** argv) { return llm::RunServer(std::span(argv, argc), std::cout, std::cerr); }
