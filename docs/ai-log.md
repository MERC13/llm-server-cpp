# AI log

What happened in each slice: what I decided, which mistakes in the AI's work were found, and what found them.

## Mistakes by what found them

| Slice | Tests and sanitizers | Breaking the code on purpose | Fresh reviewer | Testing the checker |
|---|---|---|---|---|
| 1. `MappedFile` | 0 | 3 | 4 | - |
| 2. The checker, and `MappedFile` again | 0 | 2 | 9 | - |
| 3. The model runs | 1 | 8 | 6 | 3 |

## 3. The model runs (2026-12-27)

**Goal:** load the real weights and give the same answers as Hugging Face.

**I decided:** the server is for many agents that share a long prompt. I agreed to the targets: at most twice Hugging Face's own rounding error, the same 32 tokens on 8 prompts, under 3 GB, and an error instead of a crash for damaged files.
**Claude decided:** the correct answers come from a 64-bit Hugging Face run. Two parts of Hugging Face's code quietly use 32 bits even then, so the export script replaces both. The reviewer wrote its own 64-bit version, and the two agree within 8.3e-13.

**Found by the sanitizers:** a test used a temporary object after it was gone.

**Found by breaking the code on purpose:** eight things the tests never checked. Four were in the first version: a config check that another check was hiding, a token count such as `3x`, a weight file of exactly 8 bytes, and weights listed in a different order from the data. Four more were in the fixes for the reviewer's problems: token 0, a prompt of exactly the maximum length, a `rope_theta` just above its limit, and a check for unusable weights that a later check was hiding. The harmless survivors led to simpler code instead.

**Found by a reviewer that hadn't seen the reasoning,** after every test passed:

1. A huge token count crashed the program.
2. Some damaged files gave wrong answers with no error, such as a file that is zeros after some point, or a config with nonsense numbers or settings this code ignores.
3. Memory went over 3 GB on long answers. The check measured only one token, which hid it.
4. A bad number in a prompt silently cut the prompt short.
5. A full disk was reported as success.
6. A damaged header could use about 77 times its size in memory.

All six are fixed, each with a test.

**Found by testing the checker itself:**

1. The damaged-file check passed after trying only 28 files, because the fuzzer spent its time on log messages. It tried 32,021 in the next full run, and the check now fails below 10,000.
2. Tests that ran at the same time shared temporary files and broke each other, which counted as catching a bug. Each run now has its own folder, and unbroken copies are hidden among the broken ones: if one fails, the result is thrown out.
3. A planted hole made the loader create a view past the end of the file, and nothing noticed. The sanitizer builds now also switch on the standard library's own checks.

**Still weak:** a damaged weight that is still a plausible number changes the answer with no error (67 of 500 single flipped bits did). Only a checksum can catch that.

## 2. The checker, and `MappedFile` again (2026-12-27)

**Goal:** make "all checks pass" worth trusting without anyone reading the code.

**I decided:** I turned down the first cycle, which had me reviewing every change. I make the high-level design decisions and don't read code.
**Claude decided:** one command, `scripts/check.py`, generates the broken versions from the code, so they aren't limited to mistakes someone thought of.

**Found by breaking the code on purpose:** on its first run, in 10 seconds, 9 of 36 broken versions passed the tests that Claude had called finished.

1. Four of them were one real hole: nothing tested a program started with standard input closed, where `open` returns descriptor 0.
2. One was a flag that had no effect, so it was removed.
3. The other four were false alarms, and the checker no longer generates that kind.

**Found by a reviewer told to fool the checker:** nine ways to get "ALL CHECKS PASS" when something was wrong. Among them: a test file left out of the build, sanitizers switched off, and slow or killed runs counted as caught bugs. All nine are fixed. `scripts/test_check.py` now plants 17 problems, including most of these, and confirms that `check.py` reacts to each one.

**Still weak:** the checker can only break code in the ways it knows, and it can't tell whether a test expects the wrong answer. That's why expected answers should come from outside our code.

## 1. `MappedFile` (2026-12-26)

**Goal:** own a read-only memory mapping of the weight file and release it on every path.

**I decided:** nothing specific to this class yet.
**Claude decided:** an empty file gives an empty span, and anything that isn't a regular file is an error.

**Found by breaking the code on purpose:**

1. The first version of the test let a defaulted move assignment through, which leaks one mapping and leaves two owners of the other.
2. The tests passed with the check for a failed `mmap` removed.
3. The tests passed with the mapping made writable.

Before the fixes, 2 of 12 broken versions passed the tests (numbers 2 and 3). Afterwards all 14 were caught, including 2 added after the review.

**Found by a reviewer that hadn't seen the reasoning:**

4. A pipe full of data was treated as an empty file, with no error. The code assumed that size 0 means empty, and the tests assumed the same thing.
5. A comment said reading past the end of a shrunk file always crashes. Up to the end of the page, it silently reads zeros.
6. A comment left out that a span also dangles when its owner is assigned a different file.
7. Only one error test checked that the message names the path.

**Changed as a result:** a test for each code or test problem, both comments corrected, and a new rule to test sizes and counts from outside the program.

**Left alone:** files in `/proc` report size 0, so they still look empty. Opening a named pipe that nobody is writing to waits forever.
