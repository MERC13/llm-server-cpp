# LLM inference server in C++

Runs [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) on the CPU and answers chats over HTTP in OpenAI's format. It's built for many AI agents that start with the same long prompt, so a fast first token and little memory for each extra agent matter most.

The model's math is written from scratch in C++20: no ggml, LibTorch, Eigen or BLAS. Libraries handle HTTP ([cpp-httplib](https://github.com/yhirose/cpp-httplib)), JSON ([nlohmann/json](https://github.com/nlohmann/json)) and tokenizing ([Hugging Face tokenizers](https://github.com/huggingface/tokenizers)).

## Who did what

Claude wrote the code. I make the high-level design decisions, set the targets and decide which checks the code has to pass. [docs/progress.md](docs/progress.md) lists my decisions and why, and [docs/ai-log.md](docs/ai-log.md) records which mistakes were made and what caught them.

## Run it with Docker

Needs only Docker, on any 64-bit Intel or AMD processor. Building takes a few minutes and downloads the model.

```sh
docker build -t llm-server .
docker run --rm -p 127.0.0.1:8080:8080 llm-server      # options such as --bits 4 go at the end
```

The image holds the model, so it starts without internet, and the server doesn't run as an administrator. It's fast on processors with AVX-512 VNNI. All others give the same answers, but much more slowly. On Linux, Docker costs no measurable speed: [results/2027-01-02-0009-aws-docker-8ddd9ec.json](results/2027-01-02-0009-aws-docker-8ddd9ec.json). With Docker Desktop on Windows, most speeds are 0 to 3% lower, and at worst 5%: [results/2027-01-01-1303-compare-docker-f313c39.json](results/2027-01-01-1303-compare-docker-f313c39.json). The server has no passwords or encryption, so keep the `127.0.0.1` unless something in front of it takes care of that.

## Run it on AWS

[Terraform](https://developer.hashicorp.com/terraform) creates one small machine with the image on it. Needs Docker, Terraform, AWS's own program, and an account that `aws login` has signed in to.

```sh
scripts/aws.py plan     # shows what would be created
scripts/aws.py up       # creates it and prints the address; about 6 minutes, most of it for sending the image
.venv/bin/python scripts/check_aws.py    # the same answers as here, and who can do what
scripts/aws.py down     # removes everything, and asks AWS whether something is left
```

Only the internet address that ran `up` can reach the server. The machine costs $0.092 per hour in Ohio (2 virtual processors $0.085, its address $0.005, its disk $0.002) and deletes itself after 4 hours if nobody does. With 8-bit weights, one user gets 20 tokens/s over the internet and 16 users 173 in total, on a single processor core: [results/2027-01-01-2325-aws-internet-312081a.json](results/2027-01-01-2325-aws-internet-312081a.json).

## Run it without Docker

Needs Linux, an x86-64 processor (it's only fast on one with AVX-512 VNNI), g++ 13, CMake 3.28, Ninja and [Rust](https://rustup.rs) (for the tokenizer library), and about 2 GB of free memory.

```sh
scripts/get_model.py                                      # downloads 1 GB and verifies it
cmake --preset release && cmake --build --preset release
build/release/llm-server models/qwen2.5-0.5b-instruct     # listens on http://127.0.0.1:8080
```

```sh
curl -N localhost:8080/v1/chat/completions \
  -d '{"messages": [{"role": "user", "content": "Say hi."}], "stream": true}'
```

Up to 16 requests are answered at the same time, sharing every pass over the weights. Another 64 wait for their turn, and any more get a 503 right away. A new prompt is read in pieces between the others' tokens, which slows them down a little instead of stopping them.

Requests that start with the same text share the memory for it, and only the first one has to read it. The text stays in memory after an answer is done, so an agent that comes back gets its next answer quickly. When space runs out, the text that wasn't used for the longest time goes first. Answers are exactly the same as without sharing, which `--sharing off` turns off. One request can use up to 8,256 tokens for its prompt and answer together, a quarter of the memory.

While loading, the server rounds the weights to 8 bits, and every 32 neighbours share a scale. Each token then reads 3.5 times less memory, which is what limits the speed for a single user. `--bits 4` goes further: it's faster still, but noticeably less accurate. `--bits 32` keeps the original precision.

With 8-bit and 4-bit weights, the memory for the text so far (the KV cache) holds 16-bit numbers (bfloat16), 12 KB per token instead of 24. On 38,250 tokens of Wikipedia, perplexity changed by 0.02%, which is less than the uncertainty of the measurement.

It always picks the likeliest token. Options it doesn't support, such as `tools` or a `temperature` above 0, give an error instead of being ignored.

## What sharing does

16 agents that arrive together, each with the same 1,000 tokens of instructions and its own question, on a laptop with a Ryzen 9 7940HX (16 cores):

| | Sharing on | Sharing off |
|---|---|---|
| Last agent's first token | 1.1 s | 17.6 s |
| All answers together | 431 tokens/s | 100 tokens/s |
| Extra memory once all 16 prompts are read | 42 MB | 453 MB |
| First token for one agent whose instructions are already in memory | 0.04 s | 0.76 s |

Medians of 5 runs, except for the memory, which was measured once. All answers were the same with sharing on and off. Both sides were measured with the older 32-bit cache, which took twice the memory per token. Raw results: [results/2026-12-29-0528-load-5ce9454.json](results/2026-12-29-0528-load-5ce9454.json).

## What smaller weights do

One user with a 1,030-token prompt, on the same laptop:

| | 4 bits | 8 bits (default) | 32 bits |
|---|---|---|---|
| Tokens per second after the first | 90.6 | 64.1 | 22.3 |
| First token | 0.63 s | 0.69 s | 1.41 s |
| Weights read for each token (calculated) | 0.38 GB | 0.56 GB | 1.97 GB |
| Perplexity on 12,240 tokens of Wikipedia (lower is better) | 17.43 | 15.53 | 15.48 |

With `--bits 4`, the layers have 4 bits and the table of words keeps 8. Speeds are medians of 5 runs, all from one session: [results/2026-12-30-0303-8ea2b3f.json](results/2026-12-30-0303-8ea2b3f.json). Perplexity: [results/2026-12-29-2010-real-model-1775f0f.txt](results/2026-12-29-2010-real-model-1775f0f.txt).

## Next to llama.cpp

The same model, laptop, questions and cache size, with the processor's boost off for both, so these speeds are lower than the ones above:

| 4 bits | This server | llama.cpp | llama.cpp with 32 threads for prompts |
|---|---|---|---|
| 16 new agents with the same instructions, all answers together | **305 tokens/s** | 223 | 250 |
| 16 short chats, all answers together | **602 tokens/s** | 386 | 344 |
| 1 user, writing | 88 tokens/s | 98 | **98** |
| 1 new agent, first token | 1.17 s | 1.33 s | **0.97 s** |
| The last of 16 new agents, first token | 2.00 s | 1.82 s | **1.34 s** |
| Most memory, 16 agents with long answers | 0.90 GB | 0.89 GB | |
| Perplexity, compared with 32 bits | +14.4% | +14.5% | |

These numbers are from before the cache went from 32 to 16 bits. Measured against our own older version, that cut the memory with 16 long answers from 0.90 to 0.68 GB. Together with a fix for threads that waited for each other, it also made writing up to 15% faster: [results/2027-01-01-0425-compare-change-01c7394.json](results/2027-01-01-0425-compare-change-01c7394.json). llama.cpp wasn't measured again.

This server is faster with many agents at once. llama.cpp is faster for a single user and can start its answers sooner. The 8-bit numbers, all larger gaps and what is known about their reasons are in [docs/llama-cpp.md](docs/llama-cpp.md).

## How it's checked

`scripts/check.py` prints one scorecard:

- The tests, built once to detect memory errors and once to detect data races
- Static analysis
- Damaged weight files and requests, tried by the tens of thousands
- The tests against versions of the code that were broken on purpose, to prove that the tests notice
- The real model against Hugging Face: the same tokens for the same text, the same answers with 32-bit weights, and rounding error and memory within set limits
- The same answers one at a time, 16 at once and with shared memory, and exactly the same scores with plain C++ and with AVX-512
- With 8-bit and 4-bit weights, how likely the model finds a fixed text from Wikipedia, next to 32-bit weights and to a separate version of the format in Python
- 200 clients at once: who gets refused, and how fast the server still responds

`scripts/benchmark.py` measures the speed for one user, and `scripts/load_test.py` for 1, 4 and 16, with sharing on and off. Raw results are in [results/](results/).
