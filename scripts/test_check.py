#!/usr/bin/env python3
"""Try to fool check.py: plant one problem at a time in a copy of the repo and see that it notices.

Most of these once fooled it. When something new does, add it here. Run from the repo, after
check.py has built it once.
"""

import concurrent.futures as futures
import contextlib
import multiprocessing
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT = 900  # Seconds for one case. The slowest took 577 with the processor's boost off.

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
PARTS = "int F(int a, int b) {\n  if (a > b && b > 5) return b;\n  return a;\n}\n"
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

MEMORY, RACES, ANALYSIS = "Tests + memory errors", "Tests + data races", "Static analysis"
DAMAGED, BROKEN, REAL = "Damaged files", "Broken on purpose", "Real model"


def fails(name):
    return f"FAIL  {name}"


# Without its middle line, this waits for a value that never comes. That once took check.py over an hour.
WAITS = """#include <future>
int F(int a, int b) {
  std::promise<int> sum;
  sum.set_value(a + b);
  return sum.get_future().get();
}
"""
# The compiler once found the unbroken header here, so breaking the 48 seemed to change nothing.
BESIDE = {
    "src/top.h": "#pragma once\nconstexpr int kTop = 48;\nint Top();\n",
    "src/top.cpp": '#include "top.h"\nint Top() { return kTop; }\n',
    "tests/top_test.cpp": '#include "top.h"\n#include <gtest/gtest.h>\nTEST(New, Top) { EXPECT_EQ(Top(), 48); }\n',
}
# Fails if another run of the tests is inside it at the same time.
CLASH = "#include <filesystem>\n#include <thread>\n"
CLASH_BODY = """
  EXPECT_EQ(F(1, 2), 1);
  EXPECT_EQ(F(2, 1), 1);
  EXPECT_TRUE(std::filesystem::create_directory("/tmp/fool-check-clash"));
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  std::filesystem::remove("/tmp/fool-check-clash");
"""

# name, checks to run, edits as (file, old, new), new files, should it pass, text it must print.
# Each group runs in its own copy, one case after another.
GROUPS = [
    [
        ("nothing wrong", [MEMORY, RACES, ANALYSIS, DAMAGED, BROKEN],
         [(FILE, "if (size == 0) return;", "if (size == 0) { return; }")], {}, True, "PARTIAL RUN"),
        ("static analysis problem", [ANALYSIS],
         [(FILE, "  std::swap(bytes_, taken.bytes_);",
           "  std::swap(bytes_, taken.bytes_);\n  if (other.bytes_.empty()) return *this;")],
         {}, False, fails(ANALYSIS)),
        ("problem in a header only tests use", [ANALYSIS], [],
         {"src/model/half.h": "#pragma once\ninline double F(int a) { return a / 2; }\n"}
         | test("half", "EXPECT_EQ(F(2), 1.0);"), False, fails(ANALYSIS)),
        ("real model not set up", [REAL], [], {}, False, "not run: set up"),
    ],
    [
        ("weak test, neighbouring header", [BROKEN], [],
         source("near", RANGE, include="{}.h") | test("near", "F(1, 2);"), False, fails(BROKEN)),
        ("weak test, wrapped condition", [BROKEN], [],
         source("wrap", WRAPPED) | test("wrap", "EXPECT_EQ(F(1, 2), 1);"), False, "was: if (a > 1000 ||"),
        # Eleven such versions once got past the tests, because the checker didn't try them.
        ("weak test, part of a condition", [BROKEN], [], source("part", PARTS) | test("part", "F(1, 2);"), False,
         "now: if (a > b) return b;", "now: if (b > 5) return b;"),
        ("weak test, slow", [BROKEN], [], source("slow", RANGE) | test("slow", BUSY_BODY, BUSY), False,
         fails(BROKEN)),
        ("broken version that waits forever", [BROKEN], [],
         source("wait", WAITS) | test("wait", "EXPECT_EQ(F(1, 2), 3);"), True, "PARTIAL RUN"),
        ("broken header next to the file that uses it", [BROKEN], [], BESIDE, True, "PARTIAL RUN"),
        ("tests that break each other", [BROKEN], [],
         source("clash", RANGE) | test("clash", CLASH_BODY, CLASH), False, "unbroken code fails",
         "[  FAILED  ] New.Test"),
        ("one accepted gap for two lines", [BROKEN], [],
         source("twice", "int F(int a, int b) {\n  a += b;\n  a += b;\n  return a;\n}\n")
         | test("twice", "F(1, 2);") | {"tests/accepted_gaps.toml": GAP}, False, "1 accepted"),
        ("loader trusts a damaged file", [DAMAGED],
         [("src/model/safetensors.cpp", "if (entry.end > data.size()) Fail(", "if (false) Fail(")], {}, False,
         "one of the damaged files caused a crash"),
    ],
    [
        ("mapping leaks", [MEMORY], [(FILE, "if (!bytes_.empty()) ::munmap", "if (false) ::munmap")], {}, False,
         fails(MEMORY)),
        ("data race", [RACES], [], source("race", RACE) | test("race", "EXPECT_GT(F(1, 1), 0);"), False,
         fails(RACES)),
        ("test skipped", [MEMORY], [(TEST, PIPE_TEST, PIPE_TEST + "\n  GTEST_SKIP();")], {}, False, "PipeThrows"),
        ("test disabled", [MEMORY], [(TEST, PIPE_TEST, "TEST(MappedFile, DISABLED_PipeThrows) {")], {}, False,
         "PipeThrows"),
        ("test compiled out", [MEMORY],
         [(TEST, PIPE_TEST, "#if 0\n" + PIPE_TEST), (TEST, "// A sysfs file", "#endif\n// A sysfs file")], {},
         False, "never ran: MappedFile.PipeThrows"),
        ("test file with another name", [MEMORY], [], {"tests/extra.cpp": "TEST(Extra, Fails) { FAIL(); }\n"},
         False, "never ran: Extra.Fails"),
        ("test removed", [MEMORY], [(TEST, PIPE_TEST, "void Unused() {")], {}, None,
         "test removed or renamed: MappedFile.PipeThrows"),
        ("analysis loosened", [MEMORY], [(".clang-tidy", "  concurrency-*,\n", "")], {}, None,
         "changed since main: .clang-tidy"),
        ("new analysis settings", [MEMORY], [], {"src/.clang-tidy": "Checks: '-*,bugprone-assert*'\n"}, None,
         "changed since main: src/.clang-tidy"),
        # The Rust part has no broken versions of its own, so this also checks that a change to it counts.
        ("message pretends to be another", [DAMAGED],
         [("src/server/tokenizer/src/lib.rs", "encode_special_tokens(true)", "encode_special_tokens(false)")], {},
         False, "one of the damaged requests caused a crash"),
        # Once got past everything, because the check of 16 answers at once never had more than 11.
        ("thirteenth user gets someone else's answer", [MEMORY],
         [("src/server/scheduler.cpp", "Likeliest(scores.first(model_.config().vocab_size))",
           "Likeliest((scores.data() == scores_.data() + 12 * model_.config().vocab_size ? std::span<const float>(scores_) : "
           "scores).first(model_.config().vocab_size))")], {}, False, "SixteenAtOnceGetTheirOwnAnswers"),
        # Once passed, because everything is built at the start, so a mistake made after that wasn't tested.
        ("file changes during the checks", [MEMORY], [],
         source("late", RANGE) | test("late", """
  EXPECT_EQ(F(1, 2), 1);
  std::ofstream(__FILE__, std::ios::app) << "// Not tested.\\n";
""", "#include <fstream>\n"), False, "changed during the checks, so the results mean nothing: tests/late_test.cpp"),
        ("ours would be the first to stop", [MEMORY], [],
         source("first", RANGE) | test("first", """
  EXPECT_EQ(F(1, 2), 1);
  int priority = 0;
  std::ifstream("/proc/self/oom_score_adj") >> priority;
  EXPECT_EQ(priority, 1000);
""", "#include <fstream>\n"), True, "PARTIAL RUN"),
        ("sanitizers off", [MEMORY], [("CMakeLists.txt", "if(LLM_SANITIZE)", "if(FALSE)")], {}, False,
         "built without the sanitizers"),
    ],
]  # fmt: skip
# The slow server and the first bug of the other case once got past every check. These run alone, because the real
# model needs the memory. The slow server has a case of its own: with 8-bit weights, it's 50 times slower.
REAL_CASES = [
    ("server slow", [REAL], [("src/server/program.cpp", ".kernel = options.kernel", ".kernel = Kernel::kScalar")],
     {}, False, "FAIL  speed"),
    ("server leaking and blocking", [REAL],
     [("src/server/server.cpp", "tokens = Read([&] {", "tokens = std::invoke([&] {"),
      ("src/server/server.cpp", "http_.set_keep_alive_parking(true);", ""),
      ("src/server/server.cpp", "kMoreRequests = 128;", "kMoreRequests = 0;"),
      ("src/server/scheduler.cpp", "std::min(job->unread(), room)", "job->unread()")],
     {}, False, "FAIL  peak memory", "FAIL  no pauses", "FAIL  health in a crowd"),
    # Every other check passed when processors without AVX-512 gave other answers.
    ("answers that depend on the processor", [REAL], [("CMakeLists.txt", "add_compile_options(-ffp-contract=off)", "")],
     {}, False, "FAIL  portable code"),
]  # fmt: skip


def sh(command, cwd):
    return subprocess.run(command, cwd=cwd, shell=True, capture_output=True, text=True)


def in_copy(command, folder, real_model):
    """Runs a command where the copy appears at the repo's own path, so it can use the finished builds.

    With `real_model`, the copy also gets to read the repo's models and Python packages.

    Only this command sees that. It stops unless the copy's marker is there, so it can't touch the repo.
    """
    show = '''for name in $4; do
                mkdir "$1/$name" && mount --bind "$2/$name" "$1/$name" && mount -o remount,bind,ro "$1/$name" || exit 1
            done
            mount --rbind "$1" "$2" && cd "$2" && test -e build/this-is-a-copy && exec setpriv \\
            --ambient-caps=-all --inh-caps=-all sh -c "$3"'''
    program = subprocess.Popen(["unshare", "--map-current-user", "--keep-caps", "--mount", "sh", "-c", show, "_",
                                str(folder), str(ROOT), command, "models .venv" if real_model else ""], cwd="/",
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)  # fmt: skip
    try:
        output, errors = program.communicate(timeout=TIMEOUT)
        return program.returncode, output, errors
    finally:
        # After a timeout, also everything that it started, such as a server that needs 2 GB of memory.
        if program.returncode is None:
            os.killpg(program.pid, signal.SIGKILL)
            program.communicate()


def make_copy(folder):
    """Copies the working tree and its builds, and makes its current state the copy's main branch."""
    files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.splitlines()  # fmt: skip
    for name in files:
        if (ROOT / name).exists():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, folder / name)
    for build in ("debug", "tsan", "fuzz", "release", "cargo"):
        shutil.copytree(ROOT / "build" / build, folder / "build" / build, symlinks=True)
    (folder / "build/this-is-a-copy").touch()
    result = sh("git init -qb main && git add -A && git -c user.name=t -c user.email=t@t commit -qm base", folder)
    if result.returncode:
        raise RuntimeError(f"cannot set up a copy: {result.stderr[-2000:]}")


def try_case(folder, case):
    name, checks, edits, files, should_pass, *expected = case
    for path, old, new in edits:
        text = (folder / path).read_text()
        if text.count(old) != 1:
            return f"FAIL  {name}: the text to edit is not in {path} exactly once"
        (folder / path).write_text(text.replace(old, new))
    for path, text in files.items():
        (folder / path).write_text(text)
    only = " ".join(f"--only '{check}'" for check in checks)
    try:
        code, output, errors = in_copy(f"scripts/check.py {only}", folder, case in REAL_CASES)
    except subprocess.TimeoutExpired:
        return f"FAIL  {name}: check.py took longer than {TIMEOUT} s"
    finally:
        sh("git checkout -q . && git clean -qfd", folder)
    passed = code == 0
    if all(text in output for text in expected) and should_pass in (None, passed):
        return f"pass  {name}"
    return f"FAIL  {name}: check.py {'passed' if passed else 'failed'} without the expected output\n" + re.sub(
        r"(?m)^", "      ", output + errors[-1500:])  # fmt: skip


def timed(action, *args):
    began = time.time()
    result = action(*args)
    return result, f"{time.time() - began:.0f}s"


def work(n):
    """Runs one group of cases in its own copy of the repo."""
    # Each copy gets its own cores, so they don't slow each other down.
    cores = sorted(os.sched_getaffinity(0))
    share = min(len(cores) // len(GROUPS), 10)
    os.sched_setaffinity(0, cores[n * share : (n + 1) * share])
    with tempfile.TemporaryDirectory(prefix="fool-check-") as folder:
        _, seconds = timed(make_copy, Path(folder))
        print(f"      copy {n + 1} set up  [{seconds}]", flush=True)
        lines = []
        for case in GROUPS[n]:
            line, seconds = timed(try_case, Path(folder), case)
            first, *rest = line.split("\n")
            lines.append("\n".join([f"{first}  [{seconds}]", *rest]))
            print(lines[-1], flush=True)  # At once, so that a later problem can't lose it.
        return lines


def real_case(case):
    with tempfile.TemporaryDirectory(prefix="fool-check-") as folder:
        make_copy(Path(folder))
        line, seconds = timed(try_case, Path(folder), case)
        return f"{line}  [{seconds}]"


def paused_programs():
    """A healthy program that gets paused must not count as stuck, and one that waits forever must."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import check

    check.STUCK_SECONDS = 2
    busy = "import time\nend = time.process_time() + 3\nwhile time.process_time() < end: pass"
    with futures.ThreadPoolExecutor() as pool:
        waiting = pool.submit(check.run_unless_stuck, ["sleep", "60"], ROOT, 30)
        # Pauses the program from outside while the check watches it.
        script = Path(tempfile.mkdtemp(prefix="fool-check-")) / "busy.py"
        script.write_text(busy)
        healthy = pool.submit(check.run_unless_stuck, [sys.executable, str(script)], ROOT, 30)
        time.sleep(1)
        subprocess.run(["pkill", "-STOP", "-f", str(script)])
        time.sleep(4)
        subprocess.run(["pkill", "-CONT", "-f", str(script)])
        results = {"program that waits forever": waiting.result() == "stuck", "paused program": healthy.result() == 0}
    shutil.rmtree(script.parent)
    return [f"{'pass' if good else 'FAIL'}  {name}" for name, good in results.items()]


def low_memory():
    """Memory once ran out while check.py was running, and Linux stopped another program of the owner's. So ours must
    wait while others need the memory, and be the first to go."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import check

    results = {}
    # Its own memory, and as much of a file, which the system still counts as available.
    big = ("import mmap, tempfile; x = b'x' * 200_000_000; f = tempfile.TemporaryFile(); f.write(x); f.flush(); "
           "m = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ); s = sum(m[::4096]); print(flush=True); input()")  # fmt: skip
    with subprocess.Popen(["sh", "-c", f'{sys.executable} -c "{big}"; true'], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        child.stdout.readline()
        results["memory of a program that ours started"] = 200 <= check.used_by_our_programs() < 300
        child.communicate(b"\n")

    free, used = [0], [0]  # Megabytes. Stands in for the real computer from here on.
    check.SPARE_MEMORY, check.available_memory, check.used_by_our_programs = 100, lambda: free[0], lambda: used[0]

    def starts(memory, megabytes, change=lambda: None):
        """Returns whether a program of this size starts before `change`, and whether it does after that."""
        started, done = threading.Event(), threading.Event()

        def program():
            with memory.reserve(megabytes):
                started.set()
                done.wait()

        threading.Thread(target=program, daemon=True).start()
        before = started.wait(1.5)
        change()
        after = started.wait(1.5)
        done.set()
        return before, after

    def set_free(megabytes):
        free[0] = megabytes

    set_free(699)
    results["no start while others have the memory"] = starts(check.Memory(), 600, lambda: set_free(700)) == (False, True)
    set_free(1200)
    memory = check.Memory()
    first = memory.reserve(600)
    first.__enter__()  # Has started, but doesn't use any memory yet.
    results["memory for a program that just started"] = starts(memory, 600, lambda: first.__exit__(None, None, None)) == (False, True)
    memory = check.Memory()
    with memory.reserve(600):
        set_free(700)
        used[0] = 500  # Now it does, so only 100 more are still to come.
        results["no memory counted twice"] = starts(memory, 500)[0] and not starts(memory, 501)[0]
    used[0] = 0
    set_free(1000)
    with check.Memory().reserve(200, 8) as many, check.Memory().reserve(200, 3) as three:
        results["as many as there is room for"] = (many, three) == (4, 3)
    check.MEMORY_PATIENCE = 1
    try:
        with check.Memory().reserve(901):
            results["gives up"] = False
    except RuntimeError as problem:
        results["gives up"] = "1000 MB of memory free" in str(problem)

    check.be_the_first_to_stop()
    results["first to stop"] = check.run(["cat", "/proc/self/oom_score_adj"]) == (0, "1000\n")
    stopped = iter([7, 7, 7, 8])
    check.programs_stopped = lambda: next(stopped)
    fails = type("Fails", (check.DebugBuild,), {"__init__": lambda _: None, "compile_and_run": lambda *_: "caught"})()
    results["a test that fails because Linux stopped something"] = [fails.test(), fails.test()] == ["caught", "killed"]
    return [f"{'pass' if good else 'FAIL'}  low memory: {name}" for name, good in results.items()]


def every_program_waits():
    """The cases above only show that waiting for memory works. This one shows that check.py does it for everything large,
    by noting whether memory was set aside whenever it starts a program."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import check

    large = ["--build", "ctest", "clang-tidy", "load_model_fuzz", "chat_request_fuzz", "check_docker.py", "check_server.py", "check_model.py"]
    waited, run, run_unless_stuck = {}, check.run, check.run_unless_stuck

    def note(name):
        waited[name] = waited.get(name, True) and check.MEMORY_FOR.expected > 0

    def pretend(command, *args, **kwargs):
        name = next((name for name in large if name in " ".join(map(str, command))), None)
        if name is None:
            return run(command, *args, **kwargs)
        note(name)
        return int(name not in large[-3:]), ""  # Nothing large really starts here. The last three pretend to work.

    def noted(name, action):
        def start(*args, **kwargs):
            note(name)
            return action(*args, **kwargs)

        return start

    check.run = pretend
    check.build.__wrapped__("debug")
    check.build = lambda preset: (0, "")
    check.check_tests("debug")
    check.check_damaged_files()
    check.check_real_model()
    with tempfile.TemporaryDirectory(prefix="fool-check-") as folder:
        for item in check.DEBUG.iterdir():  # Everything except for the list of files that were analyzed before.
            if item.name != "analyzed.json":
                (Path(folder) / item.name).symlink_to(item)
        real, check.DEBUG = check.DEBUG, Path(folder)
        check.check_static_analysis()
        check.DEBUG = real
    popen = subprocess.Popen

    def until_tests(command, *args, **kwargs):
        if not str(command[0]).endswith("llm_tests"):
            return popen(command, *args, **kwargs)
        note("unbroken tests")
        raise EOFError  # Seen enough of this check.

    with mock.patch("subprocess.Popen", until_tests), mock.patch.object(check, "DebugBuild"), contextlib.suppress(EOFError):
        check.check_broken_versions(False)
    everything = set(waited) == {*large, "unbroken tests"}
    # A copy of unbroken code, which really takes a compiler, the linker and the tests.
    check.run = run
    broken = check.DebugBuild()
    check.run, check.run_unless_stuck = noted("compiler or linker", run), noted("its tests", run_unless_stuck)
    path = ROOT / "src/kernels/workers.cpp"
    # As in check.py: 10 times what the tests need, because that depends on the computer and grows with them.
    before = sum(os.times()[2:4])  # The processor time of finished programs that this one started.
    subprocess.run([check.DEBUG / "tests/llm_tests"], cwd=check.DEBUG / "tests", check=True, capture_output=True)
    cpu = 5 + int(10 * (sum(os.times()[2:4]) - before))
    result = broken.test(path, path.read_text(), 10 * cpu, cpu)
    good = everything and result == "survived" and len(waited) == len(large) + 3 and all(waited.values())
    return [f"{'pass' if good else 'FAIL'}  low memory: every large program waits {waited}, and unbroken code {result} {broken.unbroken_failures or ''}"]


def main():
    # A new process for each of these, because some of them change what check.py sees.
    fresh = {"max_tasks_per_child": 1, "mp_context": multiprocessing.get_context("spawn")}
    with futures.ProcessPoolExecutor(len(GROUPS) + 3, **fresh) as pool:
        quick = [pool.submit(paused_programs), pool.submit(low_memory), pool.submit(every_program_waits)]
        results = [line for lines in pool.map(work, range(len(GROUPS))) for line in lines]
        more = [line for job in quick for line in job.result()]
        print("\n".join(more), flush=True)
    for case in REAL_CASES:
        more.append(real_case(case))
        print(more[-1], flush=True)
    results += more
    cases = sum(len(group) for group in GROUPS) + len(REAL_CASES) + 2 + 9  # Two paused programs, and low memory.
    good = sum(line.startswith("pass") for line in results)
    print(f"\n{good} of {cases} cases behave as expected")
    sys.exit(good != cases)


if __name__ == "__main__":
    main()
