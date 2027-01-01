# LLM inference server in C++

In this file, "I" and "my" mean the student who owns this repo. "You" means Claude, who writes the code under my direction.

I'm an EECS student applying for Summer 2027 software and ML internships, and this project has to show that I can design a C++ system that AI writes, prove that it works, and explain every design decision. I know Python, PyTorch and transformers well and have taken computer architecture. I have a lot of C and C++ experience but am rusty. Explain a systems idea when one of my decisions depends on it.

I spend about an hour a day on this, so keep what I have to read and decide short.

The server is for many AI agents that start with the same long prompt, so a fast first token and little memory for each extra agent matter most.

At the start of a session, read `docs/progress.md` for the current state, the next task and past decisions.

## The cycle

I make the high-level design decisions and judge the results. I don't read code, so don't ask me to, and don't report by file and line. You write all of it and have to prove that it works.

Each cycle builds one slice: something new that works or a number that improves, not a single class. A cycle takes one message from you and one reply from me.

1. **Decide (me).** Your brief says what the slice will do, gives the one or two decisions that matter, with options, what each costs and your recommendation, and lists the targets that count as success.
2. **Build (you).** Write failing tests first, then the code. Make the smaller choices yourself and log them. Stop early only if a target can't be met, a decision of mine turns out wrong, or something under Limits is in the way.
3. **Check (you).** `scripts/check.py` has to pass. Then a fresh agent that hasn't seen your reasoning tries to prove the slice wrong. Fix what it finds and check again.
4. **Report (you).** Fit it on one screen: what works now, each target next to its result, what went wrong and what caught it, and what's still weak. End with the next brief, so one reply from me covers both.

What makes a pass worth trusting:

- Expected answers come from outside our code where possible: Hugging Face, the scalar version, or the kernel.
- When code uses a size, count or offset from outside the program, test what happens when it's wrong.
- Never make a check easier to pass without asking me. That covers tests, tolerances, targets, accepted gaps and `scripts/check.py` itself.
- When a mistake gets past a check, improve the check so that kind can't get past it again.
- Log each slice in `docs/ai-log.md`: what I decided, which mistakes were found, and what found them. Only log what really happened.

## Build and test

`scripts/check.py` runs everything and prints one scorecard: the tests with the address and undefined-behavior sanitizers (the `debug` preset), the tests with ThreadSanitizer (the `tsan` preset), static analysis, and the tests against versions of the code broken on purpose. By default it breaks only lines changed since `main`, and `--all` breaks every line. It also lists every edit that could make the checks easier to pass; include those in your report.

After changing `check.py`, run `scripts/test_check.py`, which tries to fool it. When something new fools it, add that case.

To run one part: `cmake --preset debug` once, then `cmake --build --preset debug && ctest --preset debug`. New `.cpp` files under `src/` are picked up automatically.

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
   The profile comes after milestone 6.
5. **Docker and AWS.** A Docker image that runs the server anywhere with the right processor, and Terraform files that create and remove everything it needs on AWS with one command.
   Done when the image passes the same checks of the real server as the program itself, the server answers over the internet on an AWS machine, we have measured its speed there, nothing is left on AWS after removing it, and the cost is written down.
6. **Kubernetes and a router.** Several copies of the server on my laptop, and a router that sends agents with the same prompt to the copy that already has it in memory.
   Done when answers are the same as from one server, we have measured the first token against a router that chooses at random, and a load test shows what users notice when one copy is killed.
7. **Speculative decoding.** Guess the next few tokens by finding earlier text that matches, then check all the guesses in one pass.
   Done when greedy output is identical with it on and off, and we have measured speed on prompts where it should help and prompts where it shouldn't, next to llama.cpp's `ngram-simple` mode.
8. **Optional, only when I ask.** One of these: a CUDA version checked against the CPU version, or running part of SmolVLA in the LIBERO simulator to measure how latency affects task success.

## Limits

- Libraries are fine for tokenizing, HTTP, JSON and tests. Nothing may do the model math for me: no ggml, LibTorch, Eigen or BLAS. Don't copy code from llama.cpp.
- CPU only until I say otherwise.
- Machine: Ubuntu 24.04 on WSL2, Ryzen 9 7940HX with 16 cores, AVX2 and AVX-512 (including VNNI), g++ 13.3, CMake 3.28. WSL sees about 7 GB of RAM, so check that a model fits before choosing it.
- Look up current docs for llama.cpp, the model and SIMD intrinsics instead of relying on memory.

## Honest results

- Never say something works without showing the command and its output.
- Benchmarks: laptop plugged in, nothing else running, a warm-up, at least 5 runs, median and spread. Save the raw results with the exact command and commit.
- Resume numbers come only from saved results. The README says that you wrote the code and that I made the design decisions and set the checks. My resume and interview answers don't claim I wrote or reviewed the code by hand.

## Working together

- Keep replies short.
- When a slice passes every check, merge it into `main` and push it to the GitHub repo without asking. The repo is public, so never commit keys, passwords, email addresses or anything else that could be misused. Put the results in the merge message.
- Ask before using sudo, spending money or publishing anything besides this repo.
- Keep `docs/progress.md` up to date with what's done, what's next, and the decisions I made and why.
- After each milestone, ask me 5 questions an interviewer would ask about its design and results, one at a time, and record my weak spots in `docs/interview.md`.
