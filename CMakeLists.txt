cmake_minimum_required(VERSION 3.28)
project(llm_server LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(LLM_SANITIZE "" CACHE STRING "Sanitizers to build with, such as address,undefined")
if(LLM_SANITIZE)
  add_compile_options(-fsanitize=${LLM_SANITIZE} -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=${LLM_SANITIZE})
endif()

# Every .cpp under src/ joins the library, so adding a file needs no change here.
# CONFIGURE_DEPENDS makes each build check for new files.
file(GLOB_RECURSE LLM_SOURCES CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/src/*.cpp")
list(REMOVE_ITEM LLM_SOURCES "${PROJECT_SOURCE_DIR}/src/main.cpp")

if(LLM_SOURCES)
  add_library(llm STATIC ${LLM_SOURCES})
  target_include_directories(llm PUBLIC src)
  target_compile_options(llm PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
else()
  # CMake rejects a library with no sources, so use a header-only one until src/ has a .cpp.
  add_library(llm INTERFACE)
  target_include_directories(llm INTERFACE src)
endif()

enable_testing()
add_subdirectory(tests)
