# This server next to llama.cpp

Measured on 2026-12-30 by `scripts/compare.py`. All numbers are medians of 5 rounds, unless they say otherwise.

- Speed and memory: `results/2026-12-30-1633-compare-speed-1689870.json`
- Accuracy and size: `results/2026-12-30-1323-compare-quality-2103eca.json`

In the speed run, llama.cpp's model ended one of 2,370 answers itself, after 115 tokens instead of 128. The script first rejected the run for that. I then allowed 1 in 1,000, knowing the result.

**Since then, our cache went from 32-bit to 16-bit numbers.** All numbers on this page are from before that, and llama.cpp wasn't measured again. Against our own older version, the new one needs 0.68 GB instead of 0.90 with 4 bits and 16 long answers, and 0.86 instead of 1.08 with 8 bits. One user's answer after a long prompt is written 14 to 15% faster, which is about the gap to llama.cpp below: `results/2027-01-01-0425-compare-change-01c7394.json`

## Setup

- llama.cpp release b13842 (`627e27c`), built with its default options (`-march=native`, so with AVX-512 and VNNI).
- Its model files are made with its own tools from the same weights that our server reads. The script works out how every weight has to be rounded and compares it.
- Both: 16 threads, 16 requests at a time, room for 33,024 tokens, always the most likely token, prompts shared between users.
- Every round starts all servers anew, and every other round goes in the opposite order.
- The processor's boost was off, so these numbers are lower than others in the README.
- Most other settings of llama.cpp made no clear difference. Two did: `--load-mode none` saves up to 200 MB and is always used here. 32 threads for prompts make it read long prompts faster and everything short slower. That isn't the same number of threads, so it has its own column.

## Results

| | Ours, 8 bits | llama.cpp | with 32 for prompts | Ours, 4 bits | llama.cpp | with 32 for prompts |
|---|---|---|---|---|---|---|
| Short chat, 1 user: tokens/s while writing | 62.5 | 67.3 | **69.4** | 88.3 | 97.6 | **97.9** |
| Same after a 1,040-token prompt | 50.7 | 57.6 | **59.3** | 66.0 | 78.0 | **78.5** |
| First token of that prompt | 1.19 s | 1.72 s | **1.17 s** | 1.17 s | 1.33 s | **0.97 s** |
| First token when the instructions are known | **0.064 s** | 0.080 s | 0.238 s | **0.062 s** | 0.070 s | 0.212 s |
| 16 short chats: tokens/s in total | **534** | 308 | 293 | **602** | 386 | 344 |
| 16 new agents with the same instructions: tokens/s in total | **284** | 190 | 221 | **305** | 223 | 250 |
| The last of them gets its first token after | 1.99 s | 2.30 s | **1.61 s** | 2.00 s | 1.82 s | **1.34 s** |
| Time between their tokens, p50 | **40 ms** | 67 ms | 50 ms | **37 ms** | 58 ms | 45 ms |
| Time between their tokens, p99 | 147 ms | **72 ms** | 179 ms | 151 ms | **68 ms** | 160 ms |
| 16 agents whose instructions are known: tokens/s in total | **353** | 218 | 246 | **389** | 254 | 260 |
| The last of them gets its first token after | **0.55 s** | 0.87 s | 0.77 s | **0.54 s** | 0.73 s | 0.64 s |
| Most memory, 16 agents with 1,024-token answers (one run) | 1.08 GB | 1.07 GB | | 0.90 GB | 0.89 GB | |
| Bits per weight | 9.00 | **8.50** | | 6.11 | **5.61** | |
| Perplexity on 38,250 tokens (32 bits: 14.651) | 14.706, +0.38% | 14.716, +0.44% | | 16.755, +14.4% | 16.770, +14.5% | |

## The gaps over 20%, and why

`scripts/compare.py --show <file>` prints all of them, about 130. They come down to these:

Where ours is better:

1. **Total speed with 16 users: 37 to 73% higher with equal threads, 22 to 82% against 32 threads for prompts.** Measured: most of it is in the math. Without its server, llama.cpp writes 375 tokens/s for 16 users with 8 bits, and 476 with 4 (`results/2026-12-30-llama-math-only.txt`). Ours writes 545 and 613 with the server included. Why its math gains less from more users is not measured.
2. **First token of 16 short chats, 4 to 5 times sooner, but only after other requests.** Measured: when the same chats come twice in a row, both need less than 0.1 s, and with 4 bits llama.cpp is sooner. llama.cpp remembers only the last prompt of each of its 16 places. Ours keeps all blocks until it needs the room.
3. **First token of known agents: up to 54% sooner with 16 users and equal threads.** Measured in part: llama.cpp read 396 tokens and ours 300. The rest is a guess: it reads prompts more slowly with 16 threads.
4. **First token of new agents with 8 bits, for 1 and 4 users: 29 to 31% sooner with equal threads.** With 32 threads for prompts, llama.cpp is as fast or faster. A guess: its source has special code for 4 bits on this kind of processor, but not for 8.

Where ours is worse:

5. **First token of new agents, against 32 threads for prompts: up to 49% later (the last of 16, with 4 bits).** Measured for llama.cpp: a second thread on each core makes it read faster. In a short test it helped ours too: 0.97 s instead of 1.2.
6. **The slowest pauses between tokens while 16 new agents arrive: about twice as long with equal threads.** Measured: all of our pauses over 100 ms fell in the time when other prompts were still being read.
7. **The longest pause with 4 known agents and 4 bits: 88 ms instead of 22.** A guess: the same reason as in 6.

Smaller, but steady: **a single user's answer is written 8 to 18% faster by llama.cpp.** Calculated: ours reads 6 to 12% more data for each token, because its scales and its cache use 32-bit numbers and llama.cpp's use 16. The rest is not measured.

## What these numbers don't say

- **Ours needed more memory once the cache was full of different texts.** Each token in our cache took 24 KB, and 12 in llama.cpp's. Since the change to 16 bits, it's 12 in both, and ours stays under 1.0 GB with 4 bits. Before, it needed 1.34 GB with 4 bits (`results/2026-12-29-2010-real-model-1775f0f.txt`). llama.cpp takes all of its memory at the start, so it stays at 0.89.
- One model, one laptop, one kind of question. llama.cpp also runs hundreds of other models and on graphics cards, which ours doesn't.
- Qwen's official files for llama.cpp aren't used, because their weights are not the same model (`results/2026-12-30-official-files.txt`). With them, llama.cpp loses 4.0% with 8 bits instead of 0.44%: `results/2026-12-30-1244-compare-quality-7d6e343.json`
- Three earlier speed runs are saved in `results/` too. `1304` used the official files, `1304` and `1344` ran next to a browser, and `1402` was before the review, without the two better settings.
