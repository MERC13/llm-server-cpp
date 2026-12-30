# This server next to llama.cpp

Measured on 2026-12-30 by `scripts/compare.py`. All numbers are medians of 5 rounds, unless they say otherwise.

- Speed and memory: `results/2026-12-30-1402-compare-speed-7ff023d.json`
- Accuracy and size: `results/2026-12-30-1323-compare-quality-2103eca.json`

## Setup

- llama.cpp release b13842 (`627e27c`), built with its default options (`-march=native`, so with AVX-512 and VNNI).
- Its model files are made with its own tools from the same weights that our server reads. The script compares every weight with the original.
- Both: 16 threads, 16 requests at a time, room for 33,024 tokens, always the most likely token, prompts shared between users.
- Every round starts both servers anew and swaps their order.
- The processor's boost was off for both, so these numbers are lower than others in the README.
- Ten other settings for llama.cpp were tried. None made it more than 2% faster with 16 users: `results/2026-12-30-llama-settings.txt`

## Results

| | Ours, 8 bits | llama.cpp, 8 bits | Ours, 4 bits | llama.cpp, 4 bits |
|---|---|---|---|---|
| Short chat, 1 user: tokens/s while writing | 64.1 | **68.5** | 88.6 | **97.4** |
| Same after a 1,040-token prompt | 52.2 | **59.4** | 66.3 | **78.5** |
| First token of that prompt | **1.18 s** | 1.72 s | **1.16 s** | 1.33 s |
| Short chats, 16 users: tokens/s in total | **548** | 312 | **602** | 388 |
| 16 new agents with the same instructions: tokens/s in total | **294** | 189 | **307** | 224 |
| The last of them gets its first token after | **1.97 s** | 2.32 s | 1.98 s | **1.83 s** |
| Time between their tokens, p50 and p99 | **40** and 145 ms | 67 and **79** ms | **37** and 147 ms | 58 and **68** ms |
| 16 agents whose instructions are known: tokens/s in total | **362** | 217 | **391** | 254 |
| The last of them gets its first token after | **0.54 s** | 0.87 s | **0.53 s** | 0.71 s |
| Most memory, 16 agents with long answers (one run) | **1.00 GB** | 1.07 GB | **0.89 GB** | 1.09 GB |
| Bits per weight | 9.00 | **8.50** | 6.11 | **5.61** |
| Perplexity on 38,250 tokens (32 bits: 14.651) | 14.706, +0.38% | 14.716, +0.44% | 16.755, +14.4% | 16.770, +14.5% |

## Every gap over 20%, and why

Where ours is better:

1. **Total speed with 16 users, 37 to 76% higher.** Measured: most of it is in the math. Without its server, llama.cpp writes 375 tokens/s for 16 users with 8 bits, and 476 with 4 (`results/2026-12-30-llama-math-only.txt`). Ours writes 558 and 613 with the server included. Why its math gains less from more users is not measured.
2. **First token of 16 short chats, 4 to 5 times sooner.** Measured: llama.cpp had to read 277 tokens for the 16 chats, ours 60. Its source shares a start between running users only from 256 tokens on. Ours shares every 16.
3. **First token of new agents with 8 bits, for 1 and 4 users, 27 to 31% sooner.** Measured: both read the same number of tokens, so it's the speed of the math for prompts. With 4 bits the gap is 10 to 13%. Why 8 bits is slower there is not measured.
4. **First token of known agents, 18 to 56% sooner.** Measured in part: with 16 users, llama.cpp read 396 tokens and ours 300. The rest is a guess: the same slower math as in 3.
5. **Memory with 4 bits, 18% less.** Measured: llama.cpp takes the memory for all 33,024 tokens when it starts, ours when it's needed.

Where ours is worse:

6. **The slowest pauses between tokens while 16 new agents arrive, about twice as long (p99).** Measured: all of our pauses over 100 ms fell in the time when other prompts were still being read. Ours lets the first agents write in between, and each waits while a block of someone else's prompt is read.
7. **The longest pause with 4 known agents and 8 bits, 90 ms instead of 30.** A guess: the same reason as in 6.

Smaller, but it's where llama.cpp wins most clearly: **a single user's answer is written 7 to 19% faster.** Calculated: ours reads 6 to 12% more data for each token, because its scales and its cache use 32-bit numbers and llama.cpp's use 16. The rest is not measured.

## What these numbers don't say

- When the cache is full, ours needs more memory: 1.34 GB with 4 bits (`results/2026-12-29-2010-real-model-1775f0f.txt`), against 1.09. Each token in our cache takes 24 KB, and 12 in llama.cpp's.
- One model, one laptop, one kind of question. llama.cpp also runs hundreds of other models and on graphics cards, which ours doesn't.
- Qwen's official files for llama.cpp aren't used, because their weights are not the same model (`results/2026-12-30-official-files.txt`). With them, llama.cpp loses 4.0% with 8 bits instead of 0.44%: `results/2026-12-30-1244-compare-quality-7d6e343.json`
- Two earlier speed runs are saved as well. One used those official files (`1304`), and during both a browser was open (`1304`, `1344`). The run used here was chosen before it started.
