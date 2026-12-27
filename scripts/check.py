#!/usr/bin/env python3
"""Run every automated check and print one scorecard. Exits 1 if any check fails.

  scripts/check.py         for while you work: breaks lines of src/ that changed since main, or
                           any line if none did, and samples them if there are many
  scripts/check.py --all   for before a merge: tests every broken version of every line

After changing this script, run scripts/test_check.py, which tries to fool it.
"""

import argparse
import collections
import concurrent.futures as futures
import json
import os
import random
import re
import shlex
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEBUG = ROOT / "build/debug"
GAPS = ROOT / "tests/accepted_gaps.toml"
SAMPLE = 150  # The most broken versions to test without --all.
FUZZ_SECONDS, FUZZ_JOBS = 10, 4
COMPILE_TIMEOUT = 120  # Broken code can keep a compiler busy almost forever.
CODE_SUFFIXES = (".cpp", ".h", ".hpp")
SANITIZERS = {"debug": "-fsanitize=address,undefined", "tsan": "-fsanitize=thread"}


def run(command, cwd=ROOT, timeout=None):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    return result.returncode, result.stdout + result.stderr


def git(*args):
    code, output = run(["git", *args])
    if code:
        raise RuntimeError(f"git {args[0]} failed: {output.strip()}")
    return output


def tail(output, lines=25):
    return "\n".join(output.strip().splitlines()[-lines:])


# Each check returns (passed, one-line detail, output to show on failure).


def declared_tests(text):
    return {".".join(m) for m in re.findall(r"^\s*TEST(?:_\w)?\(\s*(\w+),\s*(\w+)\s*\)", text, re.M)}


def check_tests(preset):
    code, output = run(["cmake", "--build", "--preset", preset])
    if code:
        return False, "does not build", tail(output)

    for entry in json.loads((ROOT / "build" / preset / "compile_commands.json").read_text()):
        flags = entry["command"]
        ours = Path(entry["file"]).is_relative_to(ROOT / "src") or Path(entry["file"]).parent == ROOT / "tests"
        wanted = (SANITIZERS[preset], "-fno-sanitize-recover=all")
        if ours and ("-fno-sanitize=" in flags or not all(flag in flags for flag in wanted)):
            return False, f"{Path(entry['file']).name} is built without the sanitizers", ""

    code, output = run(["ctest", "--preset", preset, "-j", "8", "--no-tests=error"])
    total = re.search(r"tests failed out of (\d+)", output)
    not_run = len(re.findall(r"\*\*\*(?:Skipped|Not Run)", output))
    if code or not total or not_run:
        failed = re.findall(r"^\s*\d+ - (\S+)", output, re.M)
        return False, f"{len(failed)} failed or did not run: {', '.join(failed[:4])}", tail(output)

    ran = " ".join(re.findall(r"Test +#\d+: (\S+)", output)) + " "
    declared = declared_tests("\n".join(p.read_text() for p in (ROOT / "tests").glob("**/*.cpp")))
    # Tests with parameters run as Group/Suite.Name/0, so allow a slash on either side.
    missing = [t for t in sorted(declared) if not re.search(rf"(?:^|[ /]){re.escape(t)}[ /]", ran)]
    if missing:
        return False, f"{len(missing)} tests are written but never ran: {', '.join(missing[:4])}", ""
    return True, f"{total[1]} of {total[1]} tests pass", ""


def check_static_analysis():
    # The tests are included because they may be the only files that use a header.
    files = sorted([*ROOT.glob("src/**/*.cpp"), *ROOT.glob("tests/*.cpp")])
    command = ["clang-tidy", "--quiet", "-p", str(DEBUG)]
    with futures.ThreadPoolExecutor(worker_count()) as pool:
        results = list(pool.map(lambda file: run([*command, str(file)]), files))
    output = "\n".join(text for _, text in results)
    problems = sorted(set(re.findall(r"^.*(?:warning|error): .*$", output, re.M)))
    if problems or any(code for code, _ in results):
        return False, f"{len(problems)} problems", "\n".join(problems) or tail(output)
    return True, f"no problems in {len(files)} files", ""


def check_damaged_files():
    """Loads thousands of randomly damaged copies of the tiny model."""
    code, output = run(["cmake", "--build", "--preset", "fuzz"])
    if code:
        return False, "does not build", tail(output)
    # The example goes in a new folder, because the fuzzer saves files it finds interesting there.
    with tempfile.TemporaryDirectory(prefix="fuzz-") as folder:
        example = (ROOT / "tests/data/tiny/model.safetensors").read_bytes()
        (Path(folder) / "example").write_bytes(example)
        command = [str(ROOT / "build/fuzz/load_model_fuzz"), folder, f"-max_total_time={FUZZ_SECONDS}",
                   f"-max_len={len(example) + 64}", "-print_final_stats=1", "-seed=0"]  # fmt: skip
        dictionary = ROOT / "tests/fuzz/safetensors.dict"
        with futures.ThreadPoolExecutor(FUZZ_JOBS) as pool:
            jobs = [pool.submit(run, [*command, f"-dict={dictionary}"], folder) for _ in range(FUZZ_JOBS)]
            results = [job.result() for job in jobs]
    files = sum(int(n) for _, text in results for n in re.findall(r"number_of_executed_units: (\d+)", text))
    for code, text in results:
        if code:
            return False, "a damaged weight file crashed the loader", tail(text, 40)
    return files > 0, f"{files:,} damaged weight files, no crash", ""


def check_real_model():
    python, reference = ROOT / ".venv/bin/python", ROOT / "models/reference/logits.npy"
    if not python.exists() or not reference.exists():
        return False, "not run: set up scripts/requirements.txt and run export_reference.py real", ""
    code, output = run(["cmake", "--build", "--preset", "release"])
    if code:
        return False, "does not build", tail(output)
    code, output = run([str(python), "scripts/check_model.py"])
    passed = len(re.findall(r"^pass ", output, re.M))
    return code == 0, f"{passed} of {len(re.findall('^(?:pass|FAIL) ', output, re.M))} targets met", output


# --- Breaking the code on purpose ---


def source_files():
    return [p for p in sorted(ROOT.glob("src/**/*")) if p.suffix in CODE_SUFFIXES]


def all_lines(path):
    return set(range(1, len(path.read_text().splitlines()) + 1))


def changed_lines():
    """Maps each source file to its line numbers that differ from main."""
    untracked = {ROOT / name for name in git("ls-files", "--others", "--", "src").splitlines()}
    scope = {path: all_lines(path) for path in untracked}
    current = None
    for line in git("diff", "--unified=0", "--no-color", "main", "--", "src").splitlines():
        if line.startswith("+++ "):
            current = ROOT / line[6:] if line.startswith("+++ b/") else None
        elif current and (hunk := re.match(r"@@ -\S+ \+(\d+)(?:,(\d+))? @@", line)):
            start, count = int(hunk[1]), int(hunk[2] or 1)
            # Where lines were only deleted, look at the lines on both sides.
            lines = range(start, start + count) if count else (start, start + 1)
            scope.setdefault(current, set()).update(lines)
    return {path: scope[path] for path in source_files() if path in scope}


SWAPS = [
    ("==", "!="), ("!=", "=="), ("<", "<="), ("<=", "<"), (">", ">="), (">=", ">"),
    ("&&", "||"), ("||", "&&"), ("+", "-"), ("-", "+"), ("*", "/"), ("/", "*"),
    ("+=", "-="), ("-=", "+="), ("*=", "/="), ("/=", "*="),
]  # fmt: skip
EDITS = [(rf"(?<= ){re.escape(old)}(?= |$)", new) for old, new in SWAPS] + [
    (r"\btrue\b", "false"), (r"\bfalse\b", "true"), (r" \| \w+", ""), (r"\+\+", "--"),
    (r"\bstd::min\b", "std::max"), (r"\bstd::max\b", "std::min"),
]  # fmt: skip
NUMBER = r"(?<![\w.])\d+(\.\d*)?([eE][-+]?\d+)?[fF]?(?![\w.])"


def code_part(line):
    """Returns the line without its comment, and a test for whether a match is in a string."""
    strings = [m.span() for m in re.finditer(r'"(?:\\.|[^"\\])*"', line)]

    def in_string(match):
        return any(a <= match.start() < b for a, b in strings)

    comment = next((m for m in re.finditer("//", line) if not in_string(m)), None)
    code = (line[: comment.start()] if comment else line).rstrip()
    return ("" if code.lstrip().startswith("#") else code), in_string


def broken_lines(line):
    """Yields broken versions of one line of C++. Some won't compile; those are counted later."""
    code, in_string = code_part(line)
    if found := re.search(r"\b(?:if|while) \(", code):
        depth, end = 1, found.end()
        while end < len(code) and depth:
            depth += {"(": 1, ")": -1}.get(code[end], 0)
            end += 1
        if depth == 0:
            yield f"{code[:found.end()]}!({code[found.end():end - 1]}){code[end - 1:]}"
    for pattern, replacement in EDITS:
        for m in re.finditer(pattern, code):
            if not in_string(m):
                yield code[: m.start()] + replacement + code[m.end() :]
    for m in re.finditer(NUMBER, code):
        if not in_string(m):
            changed = str(int(m[0]) + 1) if m[0].isdigit() else f"({m[0]} + 1)"
            yield code[: m.start()] + changed + code[m.end() :]


def broken_versions(path, numbers):
    """Returns (path, line number, old code, new code, whole file) for each broken version."""
    lines = path.read_text().splitlines()
    codes = [code_part(line)[0].strip() for line in lines]
    versions = []

    def add(first, last, new):
        old = " ".join(codes[first : last + 1])
        text = "\n".join(lines[:first] + [new] + [""] * (last - first) + lines[last + 1 :]) + "\n"
        versions.append((path, first + 1, old, new.strip(), text))

    for last, code in enumerate(codes):
        if last + 1 in numbers:
            for new in dict.fromkeys(broken_lines(lines[last])):
                add(last, last, new)
        if code.endswith(";"):
            first = last  # Walk back to where a wrapped statement starts.
            while first and codes[first - 1] and not codes[first - 1].endswith((";", "{", "}", ":")):
                first -= 1
            # Skip the end of a longer block, because removing only that never compiles. Skip deleted
            # functions too: a program that compiles never calls one, so removing it changes nothing.
            statement = " ".join(codes[first : last + 1])
            whole = all(statement.count(a) == statement.count(b) for a, b in ("{}", "()", "[]"))
            if whole and "= delete;" not in statement and numbers & set(range(first + 1, last + 2)):
                add(first, last, "")
    return versions


class DebugBuild:
    """Rebuilds the test program with one file swapped, reusing everything else."""

    def __init__(self):
        _, deps = run(["ninja", "-t", "deps"], cwd=DEBUG)
        self.uses = {}  # object file -> files it was compiled from
        for block in deps.split("\n\n"):
            name, _, files = block.partition(": #deps")
            self.uses[name.strip()] = {f.strip() for f in files.splitlines()[1:]}
        _, commands = run(["ninja", "-t", "commands", "llm_tests"], cwd=DEBUG)
        self.compile, self.link = {}, None
        for command in re.split(r"\n| && ", commands):
            words = shlex.split(command) if " -o " in command else []
            if "-c" in words:
                self.compile[words[words.index("-o") + 1]] = words
            elif "tests/llm_tests" in words:
                self.link = words
        # Source files compile faster than tests, so try them first in case they don't compile.
        self.compile = dict(sorted(self.compile.items(), key=lambda item: item[0].startswith("tests/")))
        if not self.link:
            raise RuntimeError("cannot find the command that links llm_tests")

    def test(self, path, text, timeout, cpu_seconds):
        """Tests the program with `path` replaced by `text`.

        Returns "caught", "survived", "skipped" (it doesn't compile), "timeout" or "killed".
        """
        with tempfile.TemporaryDirectory(prefix="broken-") as folder:
            broken = Path(folder) / "src" / path.relative_to(ROOT / "src")
            broken.parent.mkdir(parents=True)
            broken.write_text(text)
            link, new_sources = list(self.link), []
            for n, (obj, command) in enumerate(self.compile.items()):
                if str(path) not in self.uses.get(obj, ()):
                    continue
                command, out = list(command), f"{folder}/{n}.o"
                command[command.index("-o") + 1] = out
                if "-MF" in command:
                    command[command.index("-MF") + 1] = f"{folder}/{n}.d"
                # Debug information would only slow this down.
                command = [str(broken) if word == str(path) else word for word in command if word != "-g"]
                # Searched first, so a broken header wins. The second finds the file's neighbours.
                command[1:1] = [f"-iquote{folder}/src", f"-I{folder}/src", f"-iquote{path.parent}"]
                try:
                    code, output = run(command, cwd=DEBUG, timeout=COMPILE_TIMEOUT)
                except subprocess.TimeoutExpired:
                    return "skipped"
                if "Killed" in output or code < 0:
                    return "killed"
                if code:
                    ours = rf"^(?:{re.escape(str(ROOT))}|{re.escape(folder)})/(?:src|tests)/"
                    our_assertion = re.search(ours + ".*static assertion failed", output, re.M)
                    return "caught" if our_assertion else "skipped"
                if obj in link:
                    link[link.index(obj)] = out
                else:
                    new_sources.append(out)
            # These come before the library, so the linker never needs its unbroken copies.
            link[1:1] = new_sources
            link[link.index("tests/llm_tests")] = f"{folder}/tests"
            code, output = run(link, cwd=DEBUG)
            if code:
                raise RuntimeError(f"cannot link a broken version: {tail(output, 3)}")
            # A loop that never ends uses up its processor time. Unlike the clock, that hardly depends
            # on what else is running, so it needs no second try.
            limited = ["prlimit", f"--cpu={cpu_seconds}", f"{folder}/tests"]
            try:
                code, _ = run(limited, cwd=DEBUG / "tests", timeout=timeout)
            except subprocess.TimeoutExpired:
                return "timeout"
            if code == -9:
                return "killed"
            return "caught" if code else "survived"


def worker_count():
    """Allows 500 MB per compile, about twice what the largest file needs now."""
    available = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
    return max(1, min(len(os.sched_getaffinity(0)) // 2, available // 500_000))


def check_broken_versions(everything):
    scope = {} if everything else changed_lines()
    versions = [v for path, numbers in scope.items() for v in broken_versions(path, numbers)]
    if not versions:
        versions = [v for path in source_files() for v in broken_versions(path, all_lines(path))]
    if not versions:
        return False, "found nothing in src/ to break", ""
    found = len(versions)
    if found > SAMPLE and not everything:
        versions = random.Random(0).sample(versions, SAMPLE)

    build = DebugBuild()
    process = subprocess.Popen([str(DEBUG / "tests/llm_tests")], cwd=DEBUG / "tests",
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
    _, code, usage = os.wait4(process.pid, 0)
    if code:
        return False, "the unbroken tests fail when run together", ""
    cpu = 5 + int(10 * (usage.ru_utime + usage.ru_stime))
    clock = 10 * cpu  # Only for tests that wait forever without using the processor.

    with futures.ThreadPoolExecutor(worker_count()) as pool:
        files = sorted({path for path, *_ in versions})
        unbroken = list(pool.map(lambda p: build.test(p, p.read_text(), clock, cpu), files))
        if bad := [p.name for p, result in zip(files, unbroken) if result != "survived"]:
            return False, f"unbroken code fails here, so results mean nothing: {', '.join(bad)}", ""
        results = list(pool.map(lambda v: build.test(v[0], v[4], clock, cpu), versions))
    # Running many at once can use up the memory or the time, so rerun those alone.
    for n, result in enumerate(results):
        if result in ("timeout", "killed"):
            again = build.test(versions[n][0], versions[n][4], clock, cpu)
            if again == "killed":
                raise RuntimeError("a broken version was killed twice, probably for lack of memory")
            results[n] = "caught" if again == "timeout" else again

    gaps = tomllib.loads(GAPS.read_text()).get("gap", []) if GAPS.exists() else []
    # Each entry excuses one place, not every identical line.
    allowed = collections.Counter((g["file"], g["line"], g["broken"]) for g in gaps)
    missed, known = [], 0
    for (path, number, old, new, _), result in zip(versions, results):
        key = (str(path.relative_to(ROOT)), old, new)
        if result == "survived" and allowed[key]:
            allowed[key] -= 1
            known += 1
        elif result == "survived":
            missed.append(f"{key[0]}:{number}\n    was: {old}\n    now: {new or '(deleted)'}")
    caught, skipped = results.count("caught"), results.count("skipped")
    detail = f"{caught} of {caught + known + len(missed)} caught"
    if known:
        detail += f", {known} accepted"
    if skipped:
        detail += f", {skipped} more did not compile"
    if found > len(versions):
        detail += f" (sampled {len(versions)} of {found})"
    if not caught:
        return False, detail + ", which proves nothing", ""
    return not missed, detail, "\n".join(missed)


def changes_to_the_checks():
    """Edits that could make the checks easier to pass, so they must be reported."""
    notes = []
    tests_on_main = git("ls-tree", "-r", "--name-only", "main", "--", "tests").split()
    before = declared_tests("\n".join(git("show", f"main:{t}") for t in tests_on_main if t.endswith(".cpp")))
    after = declared_tests("\n".join(p.read_text() for p in ROOT.glob("tests/**/*.cpp")))
    notes += [f"test removed or renamed: {name}" for name in sorted(before - after)]

    changes = [line.split("\t") for line in git("diff", "--numstat", "--no-renames", "main").splitlines()]
    changes += [["new", "0", name] for name in git("ls-files", "--others", "--exclude-standard").splitlines()]
    for _, removed, name in changes:
        path = Path(name)
        if path.parts[0] == "tests" and path.suffix == ".cpp":
            if removed != "0":
                notes.append(f"existing test lines removed or edited: {name} ({removed})")
        elif not (path.suffix == ".md" or (path.parts[0] == "src" and path.suffix in CODE_SUFFIXES)):
            notes.append(f"changed since main: {name}")
    for path in source_files():
        for silencer in re.findall(r"NOLINT\w*|no_sanitize\w*|__SANITIZE\w*|__has_feature", path.read_text()):
            notes.append(f"{silencer} silences a check in {path.relative_to(ROOT)}")
    return notes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--all", action="store_true", help="test every broken version of every line")
    everything = parser.parse_args().all

    start = time.time()
    for preset in ("debug", "tsan", "fuzz", "release"):
        code, output = run(["cmake", "--preset", preset])
        if code:
            sys.exit(f"cannot configure {preset}:\n{tail(output)}")

    def timed(check, *args):
        began = time.time()
        try:
            result = check(*args)
        except Exception as error:  # A check that can't finish has failed.
            result = (False, f"could not finish: {error}", "")
        return *result, time.time() - began

    with futures.ThreadPoolExecutor() as pool:
        jobs = {
            "Tests + memory errors": pool.submit(timed, check_tests, "debug"),
            "Tests + data races": pool.submit(timed, check_tests, "tsan"),
            "Static analysis": pool.submit(timed, check_static_analysis),
            "Damaged files": pool.submit(timed, check_damaged_files),
        }
        # This reuses the debug build, so it only makes sense once that passes.
        if jobs["Tests + memory errors"].result()[0]:
            broken = timed(check_broken_versions, everything)
        else:
            broken = (False, "not run, because the tests fail", "", 0)
        rows = {name: job.result() for name, job in jobs.items()} | {"Broken on purpose": broken}
    # Runs alone because it needs 3 GB, almost half of this machine's memory.
    rows["Real model"] = timed(check_real_model)

    for name, (passed, detail, _, seconds) in rows.items():
        print(f"{'pass' if passed else 'FAIL'}  {name:23} {detail}  [{seconds:.0f}s]")
    for name, (passed, _, output, _) in rows.items():
        if not passed and output:
            print(f"\n--- {name}\n{output}")
    if notes := changes_to_the_checks():
        print("\nTell the owner, because these can make the checks easier to pass:")
        print("\n".join(f"  {note}" for note in notes))
    ok = all(row[0] for row in rows.values())
    print(f"\n{'ALL CHECKS PASS' if ok else 'CHECKS FAILED'}  ({time.time() - start:.0f}s)")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
