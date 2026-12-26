# LLM inference server in C++

In this file, "I" and "my" mean the student who owns this repo. "You" means Claude, who writes the code under my direction.

I'm an EECS student applying for Summer 2027 software and ML internships, and this project has to show that I can direct, review and verify AI-written C++ systems code, and explain all of it. I know Python, PyTorch and transformers well and have taken computer architecture. I have a lot of C and C++ experience but need refreshers, so give a short one on C++ idioms, memory and concurrency as each comes up.

I spend about an hour a day on this, so size each task to fit one session.

At the start of a session, read `docs/progress.md` for the current state, the next task and past decisions.

## The cycle

You write the code, including `src/`. I choose the design, review every change and decide what goes in. Every change goes through these steps, and only one change waits for my review at a time.

1. **Frame.** One paragraph: the goal, the check that will prove it works, and what's out of scope.
2. **Choose.** For a real design choice, give me 2 or 3 options with tradeoffs in a few lines, recommend one, and wait. For a smaller choice, pick one and tell me.
3. **Test.** Write the test first and commit it failing. Where possible, the expected answer comes from outside our code: Hugging Face, the scalar version, or the kernel. When code uses a size, count or offset from outside the program, test what happens when it's wrong.
4. **Build.** One piece per change, small enough for me to review in one session.
5. **Attack.** Run the sanitizers, break the code on purpose to see that the tests catch it, and have a fresh agent review it without seeing your reasoning. Changes that only touch docs skip this step.
6. **Review.** Show me the test output and the lines most likely to be wrong, then ask me one question about how the change works or fails. If I can't answer, explain it. I approve it or send it back.
7. **Learn.** Log it in `docs/ai-log.md`: what I decided, which mistakes were found and at which step, and what I changed or rejected. When a mistake gets past a step, add a test or a rule so that kind can't get through again. Only log what really happened.

## Build and test

`cmake --preset debug` once, then `cmake --build --preset debug && ctest --preset debug`. The debug preset uses the address and undefined-behavior sanitizers. For anything with threads, also run the same three commands with the `tsan` preset. New `.cpp` files under `src/` are picked up automatically.

## Milestones

1. **One request on the CPU.** Load the weights, run the forward pass, add a KV cache and multithreading. Last step: one SIMD kernel for 32-bit floats (the dot product), checked against the scalar version.
   Fuzz the weight-file parser with clang's libFuzzer, since it reads a file we don't control.
   Prompts and outputs are token IDs here, exported by the Python script. We choose a tokenizer library in 2a.
   Done when logits match Hugging Face within a tolerance we set, greedy output matches on fixed prompts, results are the same with and without the cache, ThreadSanitizer is clean, the fuzzer runs clean for a time we set, and tokens/s is saved for scalar, SIMD and multithreaded runs. I add the project to my resume here.
2. **Server.** HTTP with streamed tokens and continuous batching, where requests join and leave the running batch at each step. Include a queue limit and cancellation when a client disconnects.
   Build it in three parts: 2a is HTTP and streaming with one request at a time, 2b is continuous batching, the queue limit and cancellation, and 2c is a KV cache made of fixed-size blocks, where requests that start with the same text share blocks.
   Use the format of OpenAI's `/v1/chat/completions`, so one load generator can test this server and llama.cpp's.
   Done when batched greedy output matches one-at-a-time output (or we can explain the difference), ThreadSanitizer is clean, a load test runs at 1, 4 and 16 users, and we have measured time to first token and memory with block sharing on and off. I update my resume entry here.
3. **Quantization.** 8-bit, then 4-bit, with SIMD.
   Done when the scalar and SIMD versions agree and we have measured speed, memory and perplexity on a fixed text sample.
4. **Comparison with llama.cpp.** Same model, precision, thread count and machine. Report tokens/s, time to first token, p50 and p99 latency, and peak memory. Also report bits per weight and perplexity for both, because two "8-bit" or "4-bit" formats can differ, and record llama.cpp's commit and build flags. Its server caches prompts by default, so set caching the same way on both sides. Profile my server, explain the biggest gaps, and make one improvement with before and after numbers.
5. **Speculative decoding.** Guess the next few tokens by finding earlier text that matches, then check all the guesses in one pass.
   Done when greedy output is identical with it on and off, and we have measured speed on prompts where it should help and prompts where it shouldn't, next to llama.cpp's `ngram-simple` mode.
6. **Optional, only when I ask.** One of these: a CUDA version checked against the CPU version, or running part of SmolVLA in the LIBERO simulator to measure how latency affects task success.

## Limits

- Libraries are fine for tokenizing, HTTP, JSON and tests. Nothing may do the model math for me: no ggml, LibTorch, Eigen or BLAS. Don't copy code from llama.cpp.
- CPU only until I say otherwise.
- Machine: Ubuntu 24.04 on WSL2, Ryzen 9 7940HX with 16 cores, AVX2 and AVX-512 (including VNNI), g++ 13.3, CMake 3.28. WSL sees about 7 GB of RAM, so check that a model fits before choosing it.
- Look up current docs for llama.cpp, the model and SIMD intrinsics instead of relying on memory.

## Honest results

- Never say something works without showing the command and its output.
- Benchmarks: laptop plugged in, nothing else running, a warm-up, at least 5 runs, median and spread. Save the raw results with the exact command and commit.
- Resume numbers come only from saved results. The README says that you wrote the code and what I did, and my resume doesn't claim I wrote it by hand.

## Working together

- Keep replies short and give me one decision or review at a time.
- Ask before using sudo, spending money, pushing or publishing.
- Keep `docs/progress.md` up to date with what's done, what's next, and the decisions I made and why.
- After each milestone, ask me 5 questions an interviewer would ask about it, one at a time, and record my weak spots in `docs/interview.md`.
