# Progress

## Now

- Milestone: 2 (server). Milestone 1 is done. The second of its five interview questions is open.
- Next slice: 2c, requests that start with the same text share its memory. The brief is in the last report.

## Done

- 2026-12-28: many agents at once (2b). `scripts/load_test.py` measures 1, 4 and 16 users. Targets and results, in `results/2026-12-28-0501-load-95ce0a8.json` unless noted:
  - Answers: the same 16 at once as one at a time. Met, 16 of 16 on the real model, with all of them overlapping (`scripts/check_server.py`).
  - Speed: at least 150 tokens/s in total with 16 users. Met on short chats, 261 against 24 for one user. With 1,033-token prompts that arrive together it is 43, because everyone's instructions are read separately, and the last user waits 41 s for the first token.
  - Memory: under 3 GB with 16 users on 1,030-token prompts. Met, 2.62 GB with answers of up to 1,024 tokens.
  - Health check: within 0.1 s while 200 clients arrive. Met, about 0.03 s (`scripts/check_server.py`).
  - Load tests saved at 1, 4 and 16 users. Met.
- 2026-12-27: chats over HTTP (2a), and milestone 1 finished. `scripts/check_server.py` compares the server with Hugging Face and the command line. Targets and results:
  - Damaged files: one hour without a crash. Met, 55,209,035 files on the loader at `0607dba`: `results/2026-12-27-2058-fuzz-0607dba.json`. Since then the loader also gives memory back while loading, which only the shorter runs cover.
  - Tokens: the same as Hugging Face on a large mixed text. Met, 6.8 million tokens for 8.7 million characters.
  - Answers: the same over HTTP as on the command line. Met on 10 chats, whole and streamed.
  - Speed: at least 16 tokens/s after the first. Met, 22.2 on a 1,030-token prompt, with the first token after 1.87 s: `results/2026-12-27-2304-d96b343.json`
- 2026-12-26: rules saved to `CLAUDE.md`; model options and machine checked
- 2026-12-26: repo copied from `/mnt/c/Users/jonah/Code/llm-server-cpp` to `~/code/llm-server-cpp`.
- 2026-12-26: CMake, GoogleTest 1.18.0 and the first failing test added
- 2026-12-26: development cycle written into `CLAUDE.md`, and `MappedFile` built with it (see `docs/ai-log.md`)
- 2026-12-27: `scripts/check.py` added and used to redo `MappedFile`; `scripts/test_check.py` tries to fool it in 17 ways
- 2026-12-27: a fast first token. Prompts go through in blocks, on all cores, with an AVX-512 kernel. `scripts/benchmark.py` measures it, and `scripts/get_model.py` downloads the model and verifies it. Targets and results:
  - Speed: first token in under 5 s on a 1,030-token prompt. Result: 2.95 s.
  - Output: the same 32 tokens as Hugging Face on 8 prompts. Met, also on a ninth prompt of 1,030 tokens.
  - Accuracy: at most twice Hugging Face's own 32-bit rounding error. Met.
  - Memory: under 3 GB. Met, 2.97 GB while loading.
  - Tokens/s saved for the plain, SIMD and multithreaded versions: `results/2026-12-27-1425-cb8bfd8.json`
- 2026-12-27: the model runs. It loads the real weights and matches Hugging Face. `scripts/check_model.py` measures it against these targets:
  - Accuracy: at most twice Hugging Face's own 32-bit rounding error, both measured against a 64-bit run
  - Output: the same 32 tokens as Hugging Face on 8 prompts
  - Memory: under 3 GB
  - Bad files: a damaged weight file gives an error, never a crash. Not fully met: damage that leaves plausible numbers gives no error.
- 2026-12-26: `tsan` preset added and tried on a deliberate race, which it caught, and on a clean test, which passed

## Decisions made

| Date | Decision | Why |
|---|---|---|
| 2026-12-26 | Repo lives on the Linux filesystem | Reads were about 15 times faster in a quick test |
| 2026-12-26 | Model: Qwen2.5-0.5B-Instruct | Apache-2.0, fits in RAM, official GGUF files, and no warning against greedy decoding |
| 2026-12-26 | A. mmap the safetensors file, widen BF16 to F32 at load | Simple kernels; costs 1.98 GB of RAM |
| 2026-12-26 | B. Tensors are non-owning views with one owner | No hidden copies; a view must not outlive its owner |
| 2026-12-26 | C. Read-only model, cache passed in, one sequence for now | Threads can share the model; batching mostly changes attention |
| 2026-12-26 | The project goes on my resume after milestone 1, then the entry is updated after milestone 2 | I'm sending applications every day until about the end of February 2027 |
| 2026-12-26 | Claude writes the code, including `src/`. I choose the design, review and verify. This replaces the plan where I wrote `src/` by hand. | I think showing AI-assisted coding is worth more to me than writing it all myself |
| 2026-12-27 | I make the high-level design decisions and don't read code. `scripts/check.py` and a fresh agent take over the review. This replaces the cycle where I reviewed every change. | I want my time to go into design, with a short, clean cycle |
| 2026-12-27 | The server is for many AI agents that start with the same long prompt. We optimize for a fast first token and little memory for each extra agent. The alternatives were many unrelated users, or one person on a laptop. | Large, easy-to-explain gain: 16 agents sharing a 2,000-token prompt need 47 MiB of KV cache for it instead of 750 MiB (calculated) |
| 2026-12-27 | Claude merges to `main` and pushes to the private repo when a slice passes every check | Less waiting on me |
| 2026-12-27 | Process the prompt in blocks of tokens. The alternative was one token at a time with more threads. | Each token reads almost 2 GB of weights, so single tokens would soon wait on memory. Costs a second path through the model, checked against the first. |
| 2026-12-27 | Feed the file loader damaged files for one hour to finish milestone 1. The alternative was overnight. | It runs in the background and doesn't tie up the laptop for a night |
| 2026-12-27 | Use Hugging Face's own tokenizer library, which needs Rust to build. The alternative was a smaller C++ library or our own. | A tokenizer that is slightly wrong gives worse answers without any error. Costs a Rust toolchain and a small bridge that our strongest checks don't cover. |
| 2026-12-28 | Read a new prompt in pieces between the running answers' tokens. The alternative was to read it all first. | Everyone keeps moving. Costs a newcomer some time: about 2.6 to 2.9 s to its first token next to 15 others, instead of about 1.6 s alone (a rough check, 931-token prompt) |
| 2026-12-28 | Set aside memory for a whole answer before it starts. 16 run, 64 wait, and the rest are told that the server is busy. The alternative was to start everyone and pause someone when memory runs out. | Predictable: no answer that has started can run out of memory. Costs memory that is set aside but not used. |
| 2026-12-27 | Verify the weight file's checksum once, after download. The alternative was at every start. | Startup stays fast; damage that happens later goes unnoticed |

The model and A–C were Claude's recommendations, offered as defaults, and I didn't object.

## Open

- Speed after the first token is limited by memory for a single user: each token reads all 1.97 GB of weights. Going faster needs smaller weights (milestone 3). Several users share each read since 2b.
- A request that asks for a very long answer sets aside memory for all of it. One that fills the context takes all of it, and everyone else waits until it ends. Part of the 2c brief.
- The memory limit fits 16 prompts of exactly 1,030 tokens with answers of 1,024. With 1,033 tokens, 15 run and the 16th waits.
- The one-hour run was still finding new code near its end, slowly: the last 21 of 2,027 places took about 80% of the time. A longer run could still find something.
- While many clients send 1 MB each, a small request can wait up to 30 s, because requests are read one at a time.
- A client that sends extra bytes and then leaves without streaming isn't noticed, and its answer is finished for nobody. A client that closes only its sending side gets an error.
- 208 clients that each send one byte per second block everyone else.
- Idle connections rely on a feature that the HTTP library still calls experimental.
- The server doesn't support tool calls yet, which many agents need. It answers with an error instead of ignoring them.
- Attention takes a growing share of the time on longer prompts. The best layout for it depends on the shared cache blocks in 2c.
- Folder layout, proposed by Claude: `src/model/` (weights, forward pass, cache), `src/kernels/` (dot product and other math), `src/server/` (HTTP, scheduler) and `src/main.cpp`. Kernels get their own folder so the SIMD files can have their own compiler flags.

## Plan edits

Made by Claude on 2026-12-26 after I said it could use its judgment. I can undo any of them.

- Milestone 1 gains one float SIMD kernel and saved tokens/s. Why: load-testing a scalar server would be slow, and learning SIMD and quantization together in milestone 3 is harder to debug.
- Milestone 1 works on token IDs, and the tokenizer waits for 2a. Why: it keeps the first milestone about the model, and Hugging Face's tokenizer library is in Rust, which isn't installed here.
- Milestone 1 must also pass ThreadSanitizer. Why: that's where threads first appear.
- Milestone 2 is built in two parts, 2a (streaming) and 2b (batching). Why: a working demo sooner, and HTTP bugs stay separate from batching bugs.
- Scope grew after Claude took over writing the code: fuzzing the weight-file parser (1), a KV cache in shared blocks (2c) and speculative decoding (5). A CUDA version is optional (6). Why: each one has an exact check, such as identical output with it on and off, and an equivalent in llama.cpp to measure against. More models or a chat page would add code to review without showing much more.
- Milestone 2 uses OpenAI's chat format. Why: llama.cpp's server supports it too, so one load generator can test both.
- Milestone 4 also reports bits per weight, perplexity, and llama.cpp's commit and build flags. Why: "same precision" isn't a fair comparison without them.

## Facts checked

Model, from the `model.safetensors` header and `config.json` of `Qwen/Qwen2.5-0.5B-Instruct` (2026-12-26):

- Apache-2.0, 494,032,768 parameters, 290 tensors, all BF16, one 988 MB file
- 24 layers, hidden size 896, 14 query heads, 2 KV heads, head size 64, MLP size 4864, vocabulary 151,936
- No `lm_head` tensor: the output layer reuses `model.embed_tokens.weight`
- `q_proj`, `k_proj` and `v_proj` have biases and `o_proj` doesn't. `config.json` doesn't mention this.
- Tensor data starts 32,288 bytes into the file, which is 32 bytes off a 64-byte boundary
- Calculated memory: 1.98 GB of weights at F32, plus 24 KiB of KV cache per token at F32 (768 MiB for 16 users at 2,048 tokens each)

Speed before any optimization, one thread, release build, a rough check and not a benchmark (2026-12-27): loading takes about 1.3 s once the file is in memory. A 129-token prompt took 10.0 to 11.5 s in 3 runs, and a 1,030-token prompt took 89 s, or about 12 tokens/s. Peak memory was 2.97 GB in every run, because it peaks while loading.

llama.cpp at commit `a08d6ab7`: the `qwen2` architecture is registered in `src/llama-arch.cpp`. Qwen publishes official GGUF files, including Q8_0 and Q4_0.

Filesystem probe, one session, 512 MB file, 3 runs each (a rough check, not a benchmark):

| Location | Read | mmap, touching every page | Write and stat 1,000 small files |
|---|---|---|---|
| `/mnt/c` (Windows drive) | 254–257 MB/s | 192–213 MB/s | 3.23 s |
| Linux filesystem | 3,325–4,633 MB/s | 4,161–4,506 MB/s | 0.05 s |

ThreadSanitizer: a program built with g++ 13.3 and `-fsanitize=thread` crashed at startup in 5 of 5 runs (`unexpected memory mapping` in 4, a segfault in 1). Run through `setarch -R`, which turns off address randomization for that process, it worked in 5 of 5. The `tsan` preset does this for every test. CMake 3.29 and later have `CMAKE_TEST_LAUNCHER` for the same job.

llama.cpp's server docs at commit `a08d6ab7`: it has an OpenAI-compatible `/v1/chat/completions`, prompt caching is on by default (`--no-cache-prompt` turns it off), and `--spec-type ngram-simple` does speculative decoding from earlier text.

Hardware and tools: NVIDIA RTX 4070 Laptop GPU with 8 GB, visible from WSL. clang 18 with libFuzzer is installed. `nvcc` (needed for CUDA), `perf` and `valgrind` aren't. `perf` is needed for milestone 4 and installing it needs sudo.
