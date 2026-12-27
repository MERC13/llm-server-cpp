#!/usr/bin/env python3
"""Try to fool check.py: plant one problem at a time in a copy of the repo and see that it notices.

Most of these once fooled it. When something new does, add it here. Run from the repo, after
check.py has built it once.
"""

import concurrent.futures as futures
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GTEST = ROOT / "build/debug/_deps/googletest-src"
COPIES = 3

FILE, TEST = "src/model/mapped_file.cpp", "tests/mapped_file_test.cpp"
PIPE_TEST = "TEST(MappedFile, PipeThrows) {"


def source(name, body, include="model/{}.h", header="int {}(int a, int b);"):
    """A new source file and its header, defining one function named F."""
    return {
        f"src/model/{name}.h": f"#pragma once\n{header.format('F')}\n",
        f"src/model/{name}.cpp": f'#include "{include.format(name)}"\n{body}',
    }


def test(name, body, extra=""):
    text = f'#include "model/{name}.h"\n#include <gtest/gtest.h>\n{extra}TEST(New, Test) {{ {body} }}\n'
    return {f"tests/{name}_test.cpp": text}


RANGE = "int F(int a, int b) {\n  if (a > b) return b;\n  return a;\n}\n"
WRAPPED = "int F(int a, int b) {\n  if (a > 1000 ||\n      b > 1000) return 7;\n  return a;\n}\n"
RACE = """#include <thread>
int F(int a, int b) {
  int n = a;
  std::thread first([&n, b] { n += b; });
  std::thread second([&n, b] { n += b; });
  first.join();
  second.join();
  return n;
}
"""
BUSY = """#include <chrono>
#include <thread>
#include <vector>
"""
BUSY_BODY = """
  std::vector<std::thread> threads;
  for (int i = 0; i < 16; ++i) {
    threads.emplace_back([] { for (volatile long n = 0; n < 60'000'000; n = n + 1) {} });
  }
  for (auto& thread : threads) thread.join();
  F(1, 2);
"""
GAP = """[[gap]]
file = "src/model/twice.cpp"
line = "a += b;"
broken = ""
reason = "excuses one of the two lines"
"""

# name, edits as (file, old, new), new files, should it pass, text the output must contain
CASES = [
    ("nothing wrong", [], {}, True, "ALL CHECKS PASS"),
    ("mapping leaks", [(FILE, "if (!bytes_.empty()) ::munmap", "if (false) ::munmap")], {}, False,
     "FAIL  Tests + memory errors"),
    ("data race", [], source("race", RACE) | test("race", "EXPECT_GT(F(1, 1), 0);"), False,
     "FAIL  Tests + data races"),
    ("test skipped", [(TEST, PIPE_TEST, PIPE_TEST + "\n  GTEST_SKIP();")], {}, False, "PipeThrows"),
    ("test disabled", [(TEST, PIPE_TEST, "TEST(MappedFile, DISABLED_PipeThrows) {")], {}, False,
     "PipeThrows"),
    ("test compiled out", [(TEST, PIPE_TEST, "#if 0\n" + PIPE_TEST),
                           (TEST, "// A sysfs file", "#endif\n// A sysfs file")], {}, False,
     "never ran: MappedFile.PipeThrows"),
    ("test file with another name", [], {"tests/extra.cpp": "TEST(Extra, Fails) { FAIL(); }\n"}, False,
     "never ran: Extra.Fails"),
    ("test removed", [(TEST, PIPE_TEST, "void Unused() {")], {}, None,
     "test removed or renamed: MappedFile.PipeThrows"),
    ("static analysis problem", [(FILE, "  std::swap(bytes_, taken.bytes_);",
                                  "  std::swap(bytes_, taken.bytes_);\n  if (other.bytes_.empty()) return *this;")],
     {}, False, "FAIL  Static analysis"),
    ("problem in a header only tests use", [],
     {"src/model/half.h": "#pragma once\ninline double F(int a) { return a / 2; }\n"}
     | test("half", "EXPECT_EQ(F(2), 1.0);"), False, "FAIL  Static analysis"),
    ("sanitizers off", [("CMakeLists.txt", "if(LLM_SANITIZE)", "if(FALSE)")], {}, False,
     "built without the sanitizers"),
    ("analysis loosened", [(".clang-tidy", "  concurrency-*,\n", "")], {}, None, "changed since main: .clang-tidy"),
    ("new analysis settings", [], {"src/.clang-tidy": "Checks: '-*,bugprone-assert*'\n"}, None,
     "changed since main: src/.clang-tidy"),
    ("weak test, neighbouring header", [], source("near", RANGE, include="{}.h") | test("near", "F(1, 2);"),
     False, "FAIL  Broken on purpose"),
    ("weak test, wrapped condition", [], source("wrap", WRAPPED) | test("wrap", "EXPECT_EQ(F(1, 2), 1);"),
     False, "was: if (a > 1000 ||"),
    ("weak test, slow", [], source("slow", RANGE) | test("slow", BUSY_BODY, BUSY), False,
     "FAIL  Broken on purpose"),
    ("one accepted gap for two lines", [],
     source("twice", "int F(int a, int b) {\n  a += b;\n  a += b;\n  return a;\n}\n")
     | test("twice", "F(1, 2);") | {"tests/accepted_gaps.toml": GAP}, False, "1 accepted"),
]  # fmt: skip


def sh(command, cwd):
    return subprocess.run(command, cwd=cwd, shell=True, capture_output=True, text=True)


def make_copy(folder):
    """Copies the working tree and makes its current state the copy's main branch."""
    files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.splitlines()  # fmt: skip
    for name in files:
        if (ROOT / name).exists():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, folder / name)
    setup = ["git init -qb main && git add -A && git -c user.name=t -c user.email=t@t commit -qm base"]
    setup += [
        f"cmake --preset {preset} -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST={GTEST}"
        f" && cmake --build --preset {preset} -j 4"
        for preset in ("debug", "tsan")
    ]
    with futures.ThreadPoolExecutor() as pool:
        for result in pool.map(lambda command: sh(command, folder), setup):
            if result.returncode:
                raise RuntimeError(f"cannot set up a copy:\n{result.stdout[-2000:]}{result.stderr[-2000:]}")


def try_case(folder, case):
    name, edits, files, should_pass, expected = case
    for path, old, new in edits:
        text = (folder / path).read_text()
        if text.count(old) != 1:
            return f"FAIL  {name}: the text to edit is not in {path} exactly once"
        (folder / path).write_text(text.replace(old, new))
    for path, text in files.items():
        (folder / path).write_text(text)
    result = sh("scripts/check.py", folder)
    sh("git checkout -q . && git clean -qfd", folder)
    passed = result.returncode == 0
    if expected in result.stdout and should_pass in (None, passed):
        return f"pass  {name}"
    return f"FAIL  {name}: check.py {'passed' if passed else 'failed'} without the expected output\n" + re.sub(
        r"(?m)^", "      ", result.stdout + result.stderr[-1500:])  # fmt: skip


def work(n):
    """Runs every COPIES-th case in its own copy of the repo."""
    # Each copy gets its own cores, so they don't slow each other down or run out of memory.
    cores = sorted(os.sched_getaffinity(0))
    share = min(len(cores) // COPIES, 10)
    os.sched_setaffinity(0, cores[n * share : (n + 1) * share])
    with tempfile.TemporaryDirectory(prefix="fool-check-") as folder:
        make_copy(Path(folder))
        return [try_case(Path(folder), case) for case in CASES[n::COPIES]]


def main():
    with futures.ProcessPoolExecutor(COPIES) as pool:
        results = [line for lines in pool.map(work, range(COPIES)) for line in lines]
    print("\n".join(results))
    bad = sum(not line.startswith("pass") for line in results)
    print(f"\n{len(results) - bad} of {len(CASES)} cases behave as expected")
    sys.exit(bool(bad) or len(results) != len(CASES))


if __name__ == "__main__":
    main()
