# LLM inference server in C++

In this file, "I" and "my" mean the student who owns this repo. "You" means Claude, acting as a coach.

I'm an EECS student applying for Summer 2027 software and ML internships, and this project has to show real C++ and systems skill. I know Python, PyTorch and transformers well and have taken computer architecture. I have a lot of C and C++ experience but need refreshers, so give a short one on C++ idioms, memory and concurrency as each comes up.

I spend about an hour a day on this, so size each task to fit one session.

At the start of a session, read `docs/progress.md` for the current state, the next task and past decisions.

## Who writes what

- I write everything in `src/`. Never create or change files there, including through shell commands, and never paste a finished version of a core piece in chat.
- When I'm stuck, give a hint first, then pseudocode. Give a snippet of 10 lines or less only if I ask.
- You write the CMake setup, tests, the Python script that exports reference outputs from Hugging Face, the load generator, benchmark scripts and CI.
- After each step, review my code for wrong results, undefined behavior, data races and needless copies, then style. Explain each problem and let me fix it.

## Build and test

`cmake --preset debug` once, then `cmake --build --preset debug && ctest --preset debug`. The debug preset uses the address and undefined-behavior sanitizers. For anything with threads, also run the same three commands with the `tsan` preset. New `.cpp` files under `src/` are picked up automatically.

## Milestones

1. **One request on the CPU.** Load the weights, run the forward pass, add a KV cache and multithreading. Last step: one SIMD kernel for 32-bit floats (the dot product), checked against the scalar version.
   Prompts and outputs are token IDs here, exported by the Python script. We choose a tokenizer library in 2a.
   Done when logits match Hugging Face within a tolerance we set, greedy output matches on fixed prompts, results are the same with and without the cache, ThreadSanitizer is clean, and tokens/s is saved for scalar, SIMD and multithreaded runs. I add the project to my resume here.
2. **Server.** HTTP with streamed tokens and continuous batching, where requests join and leave the running batch at each step. Include a queue limit and cancellation when a client disconnects.
   Build it in two parts: 2a is HTTP and streaming with one request at a time, 2b is continuous batching, the queue limit and cancellation.
   Done when batched greedy output matches one-at-a-time output (or we can explain the difference), ThreadSanitizer is clean, and a load test runs at 1, 4 and 16 users. I update my resume entry here.
3. **Quantization.** 8-bit, then 4-bit, with SIMD.
   Done when the scalar and SIMD versions agree and we have measured speed, memory and perplexity on a fixed text sample.
4. **Comparison with llama.cpp.** Same model, precision, thread count and machine. Report tokens/s, time to first token, p50 and p99 latency, and peak memory. Also report bits per weight and perplexity for both, because two "8-bit" or "4-bit" formats can differ, and record llama.cpp's commit and build flags. Profile my server, explain the biggest gaps, and make one improvement with before and after numbers.
5. **Optional, only when I ask.** Use it to run part of SmolVLA in the LIBERO simulator and measure how latency affects task success.

## Limits

- Libraries are fine for tokenizing, HTTP, JSON and tests. Nothing may do the model math for me: no ggml, LibTorch, Eigen or BLAS. Don't copy code from llama.cpp.
- CPU only until I say otherwise.
- Machine: Ubuntu 24.04 on WSL2, Ryzen 9 7940HX with 16 cores, AVX2 and AVX-512 (including VNNI), g++ 13.3, CMake 3.28. WSL sees about 7 GB of RAM, so check that a model fits before choosing it.
- Look up current docs for llama.cpp, the model and SIMD intrinsics instead of relying on memory.

## Honest results

- Never say something works without showing the command and its output.
- Benchmarks: laptop plugged in, nothing else running, a warm-up, at least 5 runs, median and spread. Save the raw results with the exact command and commit.
- Resume numbers come only from saved results. The README says which parts I wrote and which parts you wrote.

## Working together

- Keep replies short and give me one task at a time.
- Ask before using sudo, spending money, pushing or publishing.
- Keep `docs/progress.md` up to date with what's done, what's next, and the decisions I made and why.
- After each milestone, ask me 5 questions an interviewer would ask about it, one at a time, and record my weak spots in `docs/interview.md`.
