# Resume entry

Every number comes from a saved result and was recomputed from the raw file on 2026-12-31. They are for the version on `main` before the 16-bit cache (4b), so update them once 4b is merged and measured.

**LLM Inference Server** | C++20, AVX-512, CMake, Python | Dec 2026 – present

- Designed and directed the AI-assisted development of a C++ server that runs a 0.5B-parameter LLM on CPU for agents sharing a long prompt, with no ML libraries for the model math
- Cut the last of 16 agents' first token from 17.6 s to 1.1 s and prompt memory from 453 MB to 42 MB by sharing KV-cache blocks across requests, with identical outputs
- Tripled single-user speed (22 to 69 tokens/s) with 8-bit quantization and AVX-512 kernels, for a 0.35% increase in perplexity
- Served 16 concurrent users at 37–73% higher total throughput than llama.cpp in a like-for-like benchmark (same weights, bit widths and thread count)
- Set the acceptance criteria for AI-written code: outputs matched to Hugging Face, mutation testing, ThreadSanitizer, and fuzzing with 55M malformed files and no crash

## Where the numbers come from

| Claim | Source |
|---|---|
| 17.6 to 1.1 s, 453 to 42 MB, identical outputs (142 of 142) | `results/2026-12-29-0528-load-5ce9454.json` |
| 22 to 69 tokens/s on a 1,030-token prompt | `results/2026-12-29-0521-3e07425.json` |
| 0.35% (15.477 to 15.531 on 12,240 tokens) | `results/2026-12-29-0556-real-model-a012aac.txt` |
| 37–73% over llama.cpp, 16 threads each, both formats, four workloads | `results/2026-12-30-1633-compare-speed-1689870.json` |
| 55,209,035 files in one hour | `results/2026-12-27-2058-fuzz-0607dba.json` |

## Be ready to say

- **llama.cpp:** it writes 8 to 18% faster for a single user. If it uses 32 threads to read prompts, our lead with 16 users is 22 to 82%, and it gives new agents their first token sooner. One model, one laptop.
- **17.6 s:** that is our own server with sharing switched off, not another program.
- **My part:** AI wrote the code. I chose who the server is for, made the design decisions and set the checks.
