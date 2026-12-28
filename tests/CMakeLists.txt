FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/releases/download/v1.18.0/googletest-1.18.0.tar.gz
  URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)
include(GoogleTest)

# Every test file joins, so none can be left out by accident.
file(GLOB LLM_TESTS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*_test.cpp")
add_executable(llm_tests ${LLM_TESTS})
target_link_libraries(llm_tests PRIVATE llm_server nlohmann_json::nlohmann_json GTest::gtest_main)
target_compile_definitions(llm_tests PRIVATE LLM_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
gtest_discover_tests(llm_tests)

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME GetModel COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/get_model_test.py")
