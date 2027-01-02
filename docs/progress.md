# Progress

## Now

- Milestone 2 (server) is done. The interview questions about milestone 1 are done, and two of the five about milestone 2.
- Milestone 3 (quantization) is done: 8-bit and 4-bit weights. It has five interview questions of its own, after milestone 2's.
- Milestone 4: the comparison with llama.cpp (4a) and the improvement, a cache of 16-bit numbers (4b), are done. The profile is still missing and comes after milestone 6.
- Milestone 5 is done: a Docker image (5a), and a machine on AWS that one command creates and another removes (5b). Its five interview questions are open.
- Next: Kubernetes and a router (6), then the profile that milestone 4 still needs, and speculative decoding (7).

## Done

- 2027-01-02: AWS (5b), and milestone 5 finished. `scripts/aws.py` creates and removes it, `scripts/check_aws.py` checks it. Targets and results:
  - Answers over the internet, the same as on my laptop. Met, 8 of 8.
  - In Docker at most 5% slower than without, on that machine. Met: between 0.3% slower and 1.2% faster, first tokens between 1.8% earlier and 1.8% later: `results/2027-01-02-0009-aws-docker-8ddd9ec.json`
  - Speed measured with 1, 4 and 16 users. Met. Over the internet, with 8 bits and short chats: 19, 64 and 173 tokens/s in total, first token after 0.21, 0.28 and 0.36 s, of which 0.08 s is the way there and back: `results/2027-01-01-2325-aws-internet-312081a.json`. On the machine, a new 1,040-token prompt takes 4.4 s until the first token, and 0.24 s if its start is known.
  - Nothing left on AWS. Met, asked from AWS itself. The machine also removed itself when its timer's action ran.
  - At most $5. Met, about $0.12 for 1.3 hours with four machines one after the other: $0.085 per hour for the machine, $0.005 for its address and $0.002 for its disk, from AWS's price list. The free plan can't charge me.
- 2027-01-01: a Docker image (5a). One command starts the server on any 64-bit Intel or AMD processor. Targets and results:
  - The same checks as the server without Docker. Met, 36 of 36 with 8 bits and 36 of 36 with 4 bits.
  - At most 5% slower than without Docker. **Missed on this laptop:** one short chat with 4 bits is 5.2% slower, and the first tokens of two kinds of short chats come 7 and 16 ms later. All other speeds are 0 to 3% lower: `results/2027-01-01-1303-compare-docker-f313c39.json`. Docker Desktop sends every token through Windows. Asked from inside the container instead, one chat starts as early as without Docker, and with 16 users, half of the delay is gone. The 5.2% didn't come back in that second measurement, where it was 0.7%: `results/2027-01-01-1420-docker-overhead-f313c39.txt`
  - At most 1.2 GB. Met, 1.10 GB unpacked, with the model.
  - The same answers on a simulated processor without AVX-512. Met, after a fix: 1 of 1 on a simulated processor from 2008, and 8 of 8 with the same code on this one.
  - No admin rights. Met.
  - The fix for the same answers changed the rounding in the normal build too. Perplexity is now 15.528 with 8 bits and 17.454 with 4, instead of 15.512 and 17.449, and the speed is the same within 2%.
- 2027-01-01: a cache of 16-bit numbers (4b). Targets and results, in `results/2027-01-01-0425-compare-change-01c7394.json` unless noted:
  - 12 KB for each token. Met, it was 24.
  - Memory with 16 long answers and 4 bits: at most 0.70 GB. Met, 0.68 instead of 0.90.
  - No speed more than 3% lower. Met: tokens per second are between 0.2% lower and 15% higher.
  - Perplexity within 0.1% of before. On 12,240 tokens: missed with 8 bits, 0.12% better, and met with 4 bits, 0.098% worse. On 38,250 tokens: met, 0.02% worse with both, with an uncertainty of 0.04%.
  - With 32-bit weights the cache keeps 32 bits, so the comparison with Hugging Face is as strict as before.
- 2026-12-30: comparison with llama.cpp (4a). Targets and results:
  - Speed, first token, p50 and p99, memory, size and accuracy for both servers. Met: `docs/llama-cpp.md`
  - At least 5 rounds. Met: `results/2026-12-30-1633-compare-speed-1689870.json`. I allowed 1 in 1,000 answers to end early, after one of 2,370 did.
  - A reason for every gap over 20%, measured or marked as a guess. Met for the groups that the gaps fall into, not for each of the 130 one by one.
- 2026-12-30: 4-bit weights (3b), and milestone 3 finished. 8 bits stays the default. Targets and results:
  - Speed: at least 80 tokens/s for one user on a 1,030-token prompt. Met, 90.6, against 64.1 with 8 bits in the same run: `results/2026-12-30-0303-8ea2b3f.json`
  - First token within 1 s on that prompt. Met, 0.63 s, in the same file.
  - Accuracy: perplexity at most 14% worse than with 32 bits, and in line with a separate version in Python. Met, 12.63% worse, 17.432 against 15.477: `results/2026-12-29-2010-real-model-1775f0f.txt`
  - The plain and the SIMD version: identical results. Met, 9.7 million scores, in the same file.
  - Memory in total: under 1.4 GB. Met, 1.34 GB, in the same file.
  - The 8-bit version: unchanged. Met, 87.5 million scores with 8 and 32 bits are the same as before, bit for bit.
  - A second speed test, with the processor's boost off, missed the two speed targets: 75.6 tokens/s and 1.10 s. The 8-bit version missed its own target there too. Its numbers can only be compared with each other: `results/2026-12-29-2328-ebf3880.json`
- 2026-12-29: 8-bit weights (3a). Targets and results:
  - Speed: at least 60 tokens/s for one user. Met, 68.9 after a 1,030-token prompt, against 22.0 with 32 bits: `results/2026-12-29-0521-3e07425.json`. Over HTTP it's 63.4.
  - Accuracy: perplexity on a fixed text at most 1% worse than with 32 bits. Met, 0.35% worse, 15.531 against 15.477 on 12,240 tokens: `results/2026-12-29-0556-real-model-a012aac.txt`
  - The plain and the SIMD version: identical results. Met, 9.7 million scores, in the same file.
  - Memory in total: under 1.7 GB. Met, 1.52 GB, in the same file.
  - Not a target, but better: the last of 16 new agents gets its first token after 1.15 s instead of 2.69, and 16 users on short chats get 714 tokens/s in total instead of 288: `results/2026-12-29-0528-load-5ce9454.json`
- 2026-12-28: shared prompts (2c), and milestone 2 finished. Targets and results, in `results/2026-12-28-1954-load-f4a3a44.json` unless noted:
  - Answers: exactly the same with sharing on and off. Met, 142 of 142 in the load test.
  - 16 new agents that arrive together: the last first token within 5 s. Met, 2.69 s with 1,039-token prompts, against 34.7 s with sharing off.
  - An agent whose instructions are already in memory: first token within 0.5 s. Met, 0.08 s, against 1.56 s with sharing off. When 16 of them come back at the same moment, the last one waits 0.73 s.
  - Memory: 16 prompts that arrive together take under 60 MB. Met, 53 MB (`scripts/check_server.py`). In the load test it was 44 MB, against 501 MB with sharing off.
  - Memory in total: under 3 GB, also with large requests and a full store of old text. Met, but only just: 2.94 GB (`scripts/check_server.py`).
  - Load tests saved with sharing on and off. Met.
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
| 2026-12-28 | Text stays in memory after an answer is done, until the space is needed. What wasn't used for the longest time goes first. The alternative was to forget it when the last agent that uses it is done. | An agent that comes back gets its next answer at once. Costs memory: the server stays near its limit even when nobody asks for anything. |
| 2026-12-28 | One request can use at most a quarter of the memory, 8,256 tokens for its prompt and answer. The alternative was all of it. | No single request can make everyone else wait until it's done. Costs the longest chats, which get an error. |
| 2026-12-28 | 8-bit weights: every 32 weights in a row share a scale. The alternative was one scale for a whole row. | More accurate, and close to llama.cpp's 8-bit format, so milestone 4 is a fair comparison. Costs 12% more memory for the scales. |
| 2026-12-28 | The word table is 8-bit too. The alternative was to keep it exact. | Every token reads all of it, and it's 28% of the weights. Costs some accuracy. |
| 2026-12-29 | 4-bit weights: one scale for every 32 weights. The alternatives were a scale and an offset for every 32, or a scale for every 16. | Smallest and simplest, and the same grouping as llama.cpp's Q4_0. Costs about 2 points of perplexity against the others in the trial. |
| 2026-12-29 | With 4-bit layers, the word table stays in 8 bits. The alternative was 4 bits for it too. | 12.7% worse perplexity instead of 17.6% in the trial. Costs 0.07 GB more to read for each token. |
| 2026-12-29 | `scripts/check.py` looks at the free memory before each program it starts, and its programs are the first to stop if memory runs out | It used up the memory twice, and once Linux stopped another program of mine. It checks as much as before, but can take longer. |
| 2026-12-30 | In the comparison, 1 in 1,000 answers may be shorter if the model ended it itself. The alternative was to measure again. | One of 2,370 answers of llama.cpp was 13 tokens shorter. Decided after seeing the result. |
| 2026-12-30 | Next improvement (4b): store the cache in 16-bit numbers. The alternative was 32 threads for long prompts. | Half the memory for each extra agent. Costs a tiny bit of accuracy. |
| 2026-12-30 | Compare with llama.cpp with the processor's boost off, and with its fastest build for this processor. | Steady numbers without the risk of a shutdown, and a fair opponent. Costs lower numbers than elsewhere in the README. |
| 2026-12-31 | New milestones: Docker and AWS with Terraform (5), then Kubernetes with several servers and a router (6). Speculative decoding moves from 5 to 7. | Experience with tools that companies use. The router extends the main idea: agents go to the server that already knows their prompt. |
| 2026-12-31 | No GitHub Actions, Prometheus or Grafana, and no tools for data warehouses. | I chose the first three. The server produces too little data for the rest. |
| 2026-12-31 | The repo is public, with its full history and my interview notes. The alternative was a new repo without the notes. | For my portfolio. A scan of every version found no keys, email addresses or phone numbers. |
| 2027-01-01 | The Docker image holds the model. | It starts without internet, and several copies on one machine share the file. The other option was to download it at the first start. |
| 2027-01-01 | The image runs on every 64-bit Intel and AMD processor, and uses the fast code where it can. | It should start anywhere. The other option was a version only for processors like mine, which crashes on others. |
| 2027-01-01 | Merge the Docker image although it misses its speed target on this laptop. The same limit, at most 5% slower, is measured again on AWS. | Part of the delay comes from Docker Desktop sending every token through Windows, which a Linux machine doesn't do. |
| 2027-01-01 | Two time limits in the checker's own tests go up: from 100 s of processor time to 10 times what the tests need, and from 450 to 900 s for one case. | The tests have grown, and take longer with boost off. The limits only stop tests that hang. |
| 2027-01-01 | On AWS, only my own internet address can reach the server, and only while we test. The alternative was a public demo. | A demo needs a password, encryption and limits against abuse, and costs about $65 a month. |
| 2027-01-01 | The AWS machine is a small one from the free plan, with 2 virtual processors. The alternative was a larger one. | It's paid from the free credit. Costs speed: it will be much slower than my laptop. |
| 2026-12-29 | The average token may be at most 0.0015 from the Python reference, with 4 bits too. The alternative was 0.003. | The lower limit caught a planted bug at 0.00164. Costs a possible false alarm: after a tiny change, the 4-bit reference is 0.00154 from itself. Ours is at 0.00087. |
| 2026-12-27 | Verify the weight file's checksum once, after download. The alternative was at every start. | Startup stays fast; damage that happens later goes unnoticed |

The model and A–C were Claude's recommendations, offered as defaults, and I didn't object.

## Open

- On AWS, "only my address" means everyone behind the same one, such as all of a campus network. And the way there isn't encrypted, so nothing secret should be sent.
- The checks of the AWS scripts (`scripts/test_aws.py`) aren't part of `scripts/check.py`. `scripts/aws.py up` runs the tests of the description itself.
- Speed after the first token is limited by memory for a single user: each token reads all the weights, 0.56 GB with 8 bits and 0.38 with 4. Several users share each read.
- With 4 bits, accuracy depends on the text: perplexity is 12.6% worse on the 12,240 tokens of the target and 14.4% worse on 38,250 tokens. llama.cpp's 4 bits lose 14.5% there.
- The laptop loses power without warning. Windows recorded it on 2026-12-29 at about 11:48, 11:50 and 12:24, and on 4 days between 2026-11-29 and 2026-12-23, before this project started. There is no crash code and no sign of the power button. Heat is a likely reason, but not proven: with boost on, a few busy cores are enough for 93 to 97 C. With boost off in Windows, three hours on all cores stayed under 70 C, but everything takes about twice as long. Claude asks before long runs.
- Two runs of `scripts/check.py` at the same time don't know about each other's memory.
- A weights file with very narrow rows (2 numbers) needs about 10 times its size in memory with 8 bits. The real model has none.
- The plain 8-bit version is over 50 times slower than the SIMD one for reading prompts, so a 1,030-token prompt would take about 35 s on a processor without AVX-512 VNNI.
- The one-hour run was still finding new code near its end, slowly: the last 21 of 2,027 places took about 80% of the time. A longer run could still find something.
- A client that sends extra bytes and then leaves without streaming isn't noticed, and its answer is finished for nobody. A client that closes only its sending side gets an error.
- A client can find out whether a text is in memory, and so whether someone else sent it, from how fast the first token comes. That's fine for one person's agents, not for a server that strangers share.
- The server keeps old text until it needs the space, so it uses up to 1.2 GB with 8 bits even when nobody asks for anything.
- Requests are read one at a time, so a small one can wait up to about 15 s behind many of the largest.
- When other programs keep all cores busy, the threads that compute together wait for each other, and everything gets many times slower. One test took 310 s instead of 1 s.
- One kind of planted mistake isn't caught by any test: block numbers of 32 bits, which would repeat after about a day. The real ones have 64.
- 208 clients that each send one byte per second block everyone else.
- Idle connections rely on a feature that the HTTP library still calls experimental.
- The server doesn't support tool calls yet, which many agents need. It answers with an error instead of ignoring them.
- Folder layout, proposed by Claude: `src/model/` (weights, forward pass, cache), `src/kernels/` (dot product and other math), `src/server/` (HTTP, scheduler) and `src/main.cpp`. Kernels get their own folder so the SIMD files can have their own compiler flags.

## Plan edits

Made by Claude on 2026-12-26 after I said it could use its judgment. I can undo any of them.

- Milestone 1 gains one float SIMD kernel and saved tokens/s. Why: load-testing a scalar server would be slow, and learning SIMD and quantization together in milestone 3 is harder to debug.
- Milestone 1 works on token IDs, and the tokenizer waits for 2a. Why: it keeps the first milestone about the model, and Hugging Face's tokenizer library is in Rust, which isn't installed here.
- Milestone 1 must also pass ThreadSanitizer. Why: that's where threads first appear.
- Milestone 2 is built in two parts, 2a (streaming) and 2b (batching). Why: a working demo sooner, and HTTP bugs stay separate from batching bugs.
- Scope grew after Claude took over writing the code: fuzzing the weight-file parser (1), a KV cache in shared blocks (2c) and speculative decoding (now 7). A CUDA version is optional (now 8). Why: each one has an exact check, such as identical output with it on and off, and an equivalent in llama.cpp to measure against. More models or a chat page would add code to review without showing much more.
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

4-bit formats, tried inside Hugging Face's own model on the text that `scripts/check_model.py` uses, with inputs rounded to 8 bits. A trial to prepare slice 3b, not a saved result (2026-12-29):

| Layers | Word table | Weights read per token | Perplexity, against 32 bits |
|---|---|---|---|
| 8 bits | 8 bits | 0.56 GB | 0.3% worse |
| 4 bits, one scale for every 32 | 8 bits | 0.38 GB | 12.7% worse |
| 4 bits, a scale and an offset for every 32 | 8 bits | 0.42 GB | 11.1% worse |
| 4 bits, one scale for every 16 | 8 bits | 0.42 GB | 10.4% worse, with the scale that rounds best |
| 4 bits, one scale for every 32 | 4 bits | 0.31 GB | 17.6% worse |

llama.cpp's Q4_0 also has 32 weights per scale, but stores the scale in 16 bits, so it needs 4.5 bits per weight. Ours has 32-bit scales and needs 5.0. It also rounds halves up, and ours go to the even number. Both matter for milestone 4.

Searching for the scale with the smallest rounding error didn't help: 14.5% worse instead of 12.7%. The official 4-bit file (`qwen2.5-0.5b-instruct-q4_0.gguf`) uses 4 bits for the layers and 8 bits for the table that scores the words, according to its header.

Filesystem probe, one session, 512 MB file, 3 runs each (a rough check, not a benchmark):

| Location | Read | mmap, touching every page | Write and stat 1,000 small files |
|---|---|---|---|
| `/mnt/c` (Windows drive) | 254–257 MB/s | 192–213 MB/s | 3.23 s |
| Linux filesystem | 3,325–4,633 MB/s | 4,161–4,506 MB/s | 0.05 s |

ThreadSanitizer: a program built with g++ 13.3 and `-fsanitize=thread` crashed at startup in 5 of 5 runs (`unexpected memory mapping` in 4, a segfault in 1). Run through `setarch -R`, which turns off address randomization for that process, it worked in 5 of 5. The `tsan` preset does this for every test. CMake 3.29 and later have `CMAKE_TEST_LAUNCHER` for the same job.

llama.cpp's server docs at commit `a08d6ab7`: it has an OpenAI-compatible `/v1/chat/completions`, prompt caching is on by default (`--no-cache-prompt` turns it off), and `--spec-type ngram-simple` does speculative decoding from earlier text.

Hardware and tools: NVIDIA RTX 4070 Laptop GPU with 8 GB, visible from WSL. clang 18 with libFuzzer is installed. `nvcc` (needed for CUDA), `perf` and `valgrind` aren't. `perf` is needed for milestone 4 and installing it needs sudo.
