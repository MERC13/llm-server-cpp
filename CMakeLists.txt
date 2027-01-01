cmake_minimum_required(VERSION 3.28)
project(llm_server LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Without this, the compiler turns a multiplication and an addition into one step with one rounding, but only on
# processors that can do that. With 8-bit weights, such a tiny difference can change an answer, so the same question
# would get different answers on different computers. Where one step matters, the code asks for it with std::fma.
add_compile_options(-ffp-contract=off)

set(LLM_SANITIZE "" CACHE STRING "Sanitizers to build with, such as address,undefined")
option(LLM_FUZZ "Build the fuzz target instead of the tests. Needs clang." OFF)
option(LLM_IMAGE "Build only the server, with all but its main file in a shared library. See the Dockerfile." OFF)
if(LLM_IMAGE)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  set(SERVER_LIBRARY SHARED)
else()
  set(SERVER_LIBRARY STATIC)
endif()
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
# The header holds the whole library, which takes 1 GB of memory and 19 seconds to compile. The
# library's own script moves most of it to a source file, so only that one is slow.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(HTTPLIB_SPLIT "${CMAKE_BINARY_DIR}/httplib")
execute_process(COMMAND "${Python3_EXECUTABLE}" "${httplib_SOURCE_DIR}/split.py" --out "${HTTPLIB_SPLIT}"
                COMMAND_ERROR_IS_FATAL ANY OUTPUT_QUIET)
add_library(httplib STATIC "${HTTPLIB_SPLIT}/httplib.cc")
target_include_directories(httplib SYSTEM PUBLIC "${HTTPLIB_SPLIT}")
target_link_libraries(httplib PUBLIC Threads::Threads)
# How many new connections wait until the server accepts them. When there are more, the system ignores their
# clients for a second or longer. This is the most that Linux allows by default.
target_compile_definitions(httplib PUBLIC CPPHTTPLIB_LISTEN_BACKLOG=4096)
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

add_library(llm_server ${SERVER_LIBRARY} ${SERVER_SOURCES})
add_dependencies(llm_server tokenizer_library)
target_compile_options(llm_server PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
target_link_libraries(llm_server PUBLIC llm httplib "${TOKENIZER_LIBRARY}" ${CMAKE_DL_LIBS} PRIVATE nlohmann_json::nlohmann_json)

if(LLM_FUZZ)
  foreach(target load_model_fuzz chat_request_fuzz)
    add_executable(${target} tests/fuzz/${target}.cpp)
    target_link_libraries(${target} PRIVATE llm_server)
    target_link_options(${target} PRIVATE -fsanitize=fuzzer)
    target_compile_definitions(${target} PRIVATE LLM_TEST_DATA="${PROJECT_SOURCE_DIR}/tests/data")
  endforeach()
  return()
endif()

add_executable(server_program src/server/main.cpp)
set_target_properties(server_program PROPERTIES OUTPUT_NAME llm-server)
target_link_libraries(server_program PRIVATE llm_server)
if(LLM_IMAGE)
  return()
endif()
add_executable(llm_program src/main.cpp)
set_target_properties(llm_program PROPERTIES OUTPUT_NAME llm)
target_link_libraries(llm_program PRIVATE llm)

enable_testing()
add_subdirectory(tests)
