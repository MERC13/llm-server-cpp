# AI log

What happened in each change: what I decided, which mistakes in the AI's work were found, and which step of the cycle in `CLAUDE.md` found them.

## Mistakes by the step that found them

| Change | Tests and sanitizers | Breaking the code on purpose | Fresh reviewer | My review |
|---|---|---|---|---|
| 1. `MappedFile` | 0 | 3 | 4 | not done yet |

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
