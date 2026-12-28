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

# Every .cpp under src/ joins one of the two libraries, so adding a file needs no change here.
# CONFIGURE_DEPENDS makes each build check for new files.
file(GLOB_RECURSE LLM_SOURCES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/src/*.cpp")
list(FILTER LLM_SOURCES EXCLUDE REGEX "/main\\.cpp$")
set(SERVER_SOURCES ${LLM_SOURCES})
list(FILTER LLM_SOURCES EXCLUDE REGEX "/src/server/")
list(FILTER SERVER_SOURCES INCLUDE REGEX "/src/server/")
add_library(llm STATIC ${LLM_SOURCES})
target_include_directories(llm PUBLIC src)
target_compile_options(llm PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
target_link_libraries(llm PUBLIC Threads::Threads PRIVATE nlohmann_json::nlohmann_json)

# The server also needs an HTTP library and Hugging Face's tokenizer, which is written in Rust.
FetchContent_Declare(
  httplib
  URL https://github.com/yhirose/cpp-httplib/archive/refs/tags/v0.70.0.tar.gz
  URL_HASH SHA256=8692d235059c79e96967688f172e9db0ae3a3aebceeeadbe8606f28418775a48
  SOURCE_SUBDIR none  # It's one header. Its own build files would look for libraries we don't need.
)
FetchContent_MakeAvailable(httplib)
find_program(CARGO cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
get_filename_component(CARGO_BIN "${CARGO}" DIRECTORY)
set(TOKENIZER_CRATE "${PROJECT_SOURCE_DIR}/src/server/tokenizer")
set(TOKENIZER_BUILD "${PROJECT_SOURCE_DIR}/build/cargo")  # The same for every preset.
set(TOKENIZER_LIBRARY "${TOKENIZER_BUILD}/release/libllm_tokenizer.a")
add_custom_command(
  OUTPUT "${TOKENIZER_LIBRARY}"
  COMMAND "${CMAKE_COMMAND}" -E env "RUSTC=${CARGO_BIN}/rustc" "${CARGO}" build --release --locked --quiet
          --manifest-path "${TOKENIZER_CRATE}/Cargo.toml" --target-dir "${TOKENIZER_BUILD}"
  COMMAND "${CMAKE_COMMAND}" -E touch "${TOKENIZER_LIBRARY}"
  DEPENDS "${TOKENIZER_CRATE}/Cargo.toml" "${TOKENIZER_CRATE}/Cargo.lock" "${TOKENIZER_CRATE}/src/lib.rs"
  VERBATIM
)
add_custom_target(tokenizer_library DEPENDS "${TOKENIZER_LIBRARY}")

add_library(llm_server STATIC ${SERVER_SOURCES})
add_dependencies(llm_server tokenizer_library)
target_include_directories(llm_server SYSTEM PUBLIC "${httplib_SOURCE_DIR}")
target_compile_options(llm_server PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
target_link_libraries(llm_server PUBLIC llm "${TOKENIZER_LIBRARY}" ${CMAKE_DL_LIBS} PRIVATE nlohmann_json::nlohmann_json)

if(LLM_FUZZ)
  foreach(target load_model_fuzz chat_request_fuzz)
    add_executable(${target} tests/fuzz/${target}.cpp)
    target_link_libraries(${target} PRIVATE llm_server)
    target_link_options(${target} PRIVATE -fsanitize=fuzzer)
    target_compile_definitions(${target} PRIVATE LLM_TEST_DATA="${PROJECT_SOURCE_DIR}/tests/data")
  endforeach()
  return()
endif()

add_executable(llm_program src/main.cpp)
set_target_properties(llm_program PROPERTIES OUTPUT_NAME llm)
target_link_libraries(llm_program PRIVATE llm)
add_executable(server_program src/server/main.cpp)
set_target_properties(server_program PROPERTIES OUTPUT_NAME llm-server)
target_link_libraries(server_program PRIVATE llm_server)

enable_testing()
add_subdirectory(tests)
