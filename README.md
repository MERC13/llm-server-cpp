# LLM inference server in C++

Runs [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) on the CPU and answers chats over HTTP in OpenAI's format. It's built for many AI agents that start with the same long prompt, so a fast first token and little memory for each extra agent matter most.

The model's math is written from scratch in C++20: no ggml, LibTorch, Eigen or BLAS. Libraries handle HTTP ([cpp-httplib](https://github.com/yhirose/cpp-httplib)), JSON ([nlohmann/json](https://github.com/nlohmann/json)) and tokenizing ([Hugging Face tokenizers](https://github.com/huggingface/tokenizers)).

## Who did what

Claude wrote the code. I make the high-level design decisions, set the targets and decide which checks the code has to pass. [docs/progress.md](docs/progress.md) lists my decisions and why, and [docs/ai-log.md](docs/ai-log.md) records which mistakes were made and what caught them.

## Run it

Needs Linux, an x86-64 processor, g++ 13, CMake 3.28, Ninja and [Rust](https://rustup.rs) (for the tokenizer library), and about 3 GB of free memory.

```sh
scripts/get_model.py                                      # downloads 1 GB and verifies it
cmake --preset release && cmake --build --preset release
build/release/llm-server models/qwen2.5-0.5b-instruct     # listens on http://127.0.0.1:8080
```

```sh
curl -N localhost:8080/v1/chat/completions \
  -d '{"messages": [{"role": "user", "content": "Say hi."}], "stream": true}'
```

It always picks the likeliest token and answers one request at a time. Options that would change the answer, such as `temperature` or `tools`, give an error instead of being ignored.

## How it's checked

`scripts/check.py` prints one scorecard:

- The tests, built once to detect memory errors and once to detect data races
- Static analysis
- Damaged weight files and requests, tried by the tens of thousands
- The tests against versions of the code that were broken on purpose, to prove that the tests notice
- The real model against Hugging Face: the same tokens for the same text, the same answers, and rounding error and memory within set limits

`scripts/benchmark.py` measures speed. Raw results are in [results/](results/).
