cmake_minimum_required(VERSION 3.28)
project(llm_server LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(LLM_SANITIZE "" CACHE STRING "Sanitizers to build with, such as address,undefined")
option(LLM_FUZZ "Build the fuzz target instead of the tests. Needs clang." OFF)
if(LLM_SANITIZE)
  add_compile_options(-fsanitize=${LLM_SANITIZE} -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=${LLM_SANITIZE})
  # Makes the standard library check indexes and sizes, such as a span that runs past its end.
  add_compile_definitions(_GLIBCXX_ASSERTIONS)
endif()

include(FetchContent)
FetchContent_Declare(
  json
  URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
  URL_HASH SHA256=42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
  SYSTEM
)
FetchContent_MakeAvailable(json)
find_package(Threads REQUIRED)

# Every .cpp under src/ joins the library, so adding a file needs no change here.
# CONFIGURE_DEPENDS makes each build check for new files.
file(GLOB_RECURSE LLM_SOURCES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/src/*.cpp")
list(REMOVE_ITEM LLM_SOURCES "${PROJECT_SOURCE_DIR}/src/main.cpp")
add_library(llm STATIC ${LLM_SOURCES})
target_include_directories(llm PUBLIC src)
target_compile_options(llm PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
target_link_libraries(llm PUBLIC Threads::Threads PRIVATE nlohmann_json::nlohmann_json)

if(LLM_FUZZ)
  add_executable(load_model_fuzz tests/fuzz/load_model_fuzz.cpp)
  target_link_libraries(load_model_fuzz PRIVATE llm)
  target_link_options(load_model_fuzz PRIVATE -fsanitize=fuzzer)
  return()
endif()

add_executable(llm_program src/main.cpp)
set_target_properties(llm_program PROPERTIES OUTPUT_NAME llm)
target_link_libraries(llm_program PRIVATE llm)

enable_testing()
add_subdirectory(tests)
