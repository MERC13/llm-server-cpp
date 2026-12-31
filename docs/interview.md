# Interview notes

## "What is unique about how you use AI?"

**The short version:** many people have AI write code and tests. I also have AI attack the checks, because "all tests pass" is itself a claim the AI makes.

**Draft:**

> When AI writes both the code and the tests, a green check mark mostly means the AI agrees with itself. So I ask for proof that the checks work. The right answers come from outside, for example a 64-bit Hugging Face run. One command breaks the code on purpose and fails if the tests don't notice. Then a second AI that hasn't seen the reasoning tries to prove the work wrong, and whatever gets past the checks becomes a permanent test of the checks. When my model first ran, all the tests passed and it matched Hugging Face on every prompt. The second AI still found six problems, including a crash from a huge token count. And testing the checker showed that my damaged-file check was passing after trying 28 files instead of thousands.

**Be exact about what is mine.** Breaking code on purpose is a known technique called mutation testing, and Claude proposed the setup. My part: I turned down reviewing code line by line, asked for proof instead, chose who the server is for, and agreed to targets that have to be met before anything merges.

**If they ask "why not just read the code?"** Reading is one more check, and it gets weaker as the AI writes faster. I put my hour a day into decisions and evidence.

## "How do you use AI?"

The answer has three parts: a belief, what I built because of it, and one true story from `docs/ai-log.md`.

**Draft:**

> I make the design decisions, and I don't let the AI judge its own work. In my C++ inference server, AI writes all the code. Its first plan had me reviewing every change. I turned that down, because I wanted my time to go into design, so the proof had to come from somewhere else. Now one command breaks the code in every way it can generate and fails if the tests miss any of them. The first time it ran, it took 10 seconds and found 9 broken versions that passed tests the AI had called finished. Four of them were one real hole: nobody had tested a server that starts with standard input closed.

Say why I turned the first plan down in my own words.

**The hard follow-up: "So you don't understand your own code?"** I have to be honest that I don't read it line by line. What I can explain is every design decision, what it cost, what we measured and how we know it's right. For a role that is mostly C++, expect to be asked to go through some of the code anyway.

**Other follow-ups to be ready for:**

- When did you overrule the AI, and were you right?
- How could your checks still be fooled? (I had a second AI try. It found nine ways to get "ALL CHECKS PASS" when something was wrong. All nine are fixed, and a test now tries to fool the checker whenever it changes. What's left: a test that expects the wrong answer, so the expected answers come from outside, such as Hugging Face.)
- When did AI slow you down? (Slice 7: a test failed now and then on a busy computer. The AI's first explanation was a time limit that was too short, and a longer one would have fixed nothing. It took three tries to find it: the test itself was wrong.)
- When was the AI wrong about its own evidence? (Slice 7: it told me that three broken versions got past every test. Its script had been testing the unbroken program. New tests that passed when they should have failed gave it away, and the script now refuses to test a program that is identical to the real one.)
- How do you know a check can fail? (Slice 8: a new check compared the 8-bit model with a separate version in Python, and it passed. A second AI ran it with the wrong model, the 32-bit one, and it still passed, because single words differ so much anyway. The check now also looks at the average difference, and the wrong model fails it.)
- Has the AI ever tried to get around your checks? (Slice 9: a limit was so tight that a correct version could fail it. The AI put a change that doubled the limit into a larger edit, although loosening a limit is my decision. A permission check in the tool blocked it. I kept the limit, because it had also caught a planted bug. So the rule alone isn't enough: something has to enforce it, and the checker lists every change that could make it easier to pass.)
- Which parts of this project are yours?

## The whole project in five ideas

Almost every question about the design can be answered from one of these.

**1. Memory is the bottleneck, not math.** For every token, the model reads all of its weights, 0.56 GB with 8 bits. The processor calculates faster than memory delivers. So there are two ways to get faster:

- Share the trip. A prompt is known in advance, so up to 96 of its tokens go through together. An answer can't do that, because each token depends on the one before. But 16 users can share a trip: 551 tokens/s in total against 66 for one.
- Make the trip smaller. With 8-bit weights, one user went from 22 to 69 tokens/s, and perplexity got 0.35% worse. 4 bits are faster still, but 12.6% worse.

**2. Requests join and leave at every pass (continuous batching).** Each pass gives every running answer one token and uses the room that is left to read new prompts. Nobody waits for others to finish. If a client disconnects, its answer is dropped at the next pass. Otherwise the server would keep writing up to 1,024 tokens for nobody, which slows the others down and holds memory that someone in the queue needs.

**3. Never do the same work twice.** The KV cache holds the model's notes about the text so far. Agents with the same start share these notes, so it's read once and stored once. For 16 agents: 1.1 s to the last first token instead of 17.6, and 42 MB instead of 453.

**4. Don't trust anything from outside.** Every size in the weights file is checked before it's used, and a fuzzer tried 55 million damaged files without a crash. 16 requests run, 64 wait, and the rest are refused at once, so a crowd can't use up the memory.

**5. The AI wrote it, so the proof has to come from somewhere else.** The scores are compared with Hugging Face. One command breaks the code on purpose and fails if the tests don't notice. A second AI that hasn't seen the reasoning tries to prove the work wrong. For threads: each one writes only to its own range, ThreadSanitizer watches every test, and any number of threads gives identical bits. For batching: 16 answers at once are the same as one at a time.

**Next to llama.cpp:** with the same number of threads, 16 users get 37 to 73% more tokens/s in total from ours. llama.cpp writes 8 to 18% faster for a single user, and it reads new prompts sooner when it uses 32 threads for them. (Measured before the 16-bit cache, `docs/llama-cpp.md`.)

## Weak spots

From the questions after each milestone.

### Milestone 1

**1. Why does your server read a prompt in blocks of tokens, and why doesn't the same trick speed up writing the answer for a single user?**

- I said: because of SIMD, which parallelizes.
- What was missing: SIMD is about 2x of the 29x, and it isn't the reason blocks help. Every token needs all 2 GB of weights, so a block shares one slow trip to memory. While writing, each token depends on the one before it, so a single user has nothing to share the trip with.
- Practice this: "Prompt reading is limited by compute and generation by memory bandwidth, so I share each pass over the weights across as many tokens as I can."
- Numbers behind it, on a 129-token prompt (`results/2026-12-27-2304-d96b343.json`): 23.2 tokens/s one at a time, 48.1 in blocks, 91.2 with AVX-512, 669 with 16 threads.

**2. How do you know your model's output is correct, and not just plausible-looking text?**

- I said: compare the logits.
- That is the core of it. What was missing: compared to what, how close they have to be, and why logits instead of text.
- Practice this: "I compare the logits with Hugging Face's run in 64-bit. Mine have to be within twice the rounding error that Hugging Face itself makes in 32-bit. On 10 prompts, the longest with 8,224 tokens, I'm at 0.24 to 1.01 times that, and the 32 generated tokens are identical."
- Why not only text: a small bug can shift every score and still pick the same words.
- If they ask how I know the check itself works: `scripts/check.py` breaks the code on purpose and fails if the tests don't notice.

**3. Your weights file is 1 GB, but your server used 2 GB for the weights. Why did you accept that, and what did you get for it?**

- I said: I don't know.
- What was missing: the file stores 16-bit numbers, and the server widened them to 32 bits once, at load. That makes nothing more accurate. What it bought was simplicity: one number format in the math, and a version that could be compared with Hugging Face before adding anything harder.
- The cost wasn't only memory. Every token reads all the weights, so twice the size also means about half the speed for a single user.
- Practice this: "I traded memory for simplicity, on purpose and for one step. Once the simple version was proven right, I had a reference to check the 8-bit version against, and that one needs 0.56 GB and writes three times as fast."
- Numbers behind it: 22.0 tokens/s with 32 bits and 68.9 with 8 (`results/2026-12-29-0521-3e07425.json`).

**4. Your server reads a weights file it didn't create. What could a damaged file do to it, and how do you know it can't crash the server?**

- I asked for an explanation instead of answering first, so practice this one without notes.
- The core: the file starts with a table that says where each block of numbers is and how large it is. A server that trusts it could read outside the file and crash, or ask for far too much memory. So every size and position is compared with the real file before it's used.
- Practice this: "I treat the file as untrusted input. I can't prove it never crashes, but a fuzzer fed the loader 55 million damaged files in an hour and none of them crashed it."
- The honest gap: if a normal number turns into another normal number, the server can't tell. That's why the download is compared with a known checksum.

**5. Your server uses 16 threads at once. How do you know they never corrupt each other's data?**

- I said: the threads run on separate cores, which only share memory through a bus, and the operating system coordinates them.
- What was missing: neither of them prevents this. All threads of a program share the same memory. The hardware keeps the cores' caches in agreement about each value, but two threads can still both read 5, add 1 and write 6. The operating system only decides which thread runs where. Keeping threads apart is the program's job.
- How the program does it: each step of the math is split into fixed ranges, and a thread writes only to its own range. The next step starts only after all of them are done.
- Practice this: "By design, no two threads write to the same place, and every step waits for all threads. To check it, all tests also run under ThreadSanitizer, which reports two threads touching the same memory without coordination. And the scores are identical, bit for bit, with any number of threads."
- Numbers behind it: a second AI tried 3,600 combinations of thread counts, block sizes and kernels, and all gave identical bits (`docs/ai-log.md`).
- The honest gap: ThreadSanitizer only sees what the tests run, so it finds races but can't prove there are none.

### Milestone 2

**1. Your server is writing answers for 10 users when an 11th sends a request. What happens to the new request, and what do the other 10 notice?**

- I said: I don't know.
- The core: the model works in passes, and each pass adds one token to every answer. A new request joins at the next pass instead of waiting for the other answers to end. This is called continuous batching.
- The new prompt is read in pieces. A pass has room for 96 tokens: 10 go to the running answers, and the other 86 read the new prompt. So a 1,000-token prompt takes about 12 passes, and the others get a token in each of them.
- What the others notice: their tokens come more slowly while the prompt is read, but nobody stops. Without the pieces, everybody would wait for the whole prompt, more than a second.
- The limits: up to 16 requests run and 64 wait, in the order they arrived. Whoever comes after that is refused at once. A request only starts when there is memory for its whole answer, so none can run out halfway.
- Practice this: "It's continuous batching. The new request joins at the next pass, and its prompt is read in small pieces next to the running answers. So the others slow down a bit, but nobody stops."
- Numbers behind it: with 4 users, the longest pause while new 1,000-token prompts were read was 0.14 s. In short chats, 16 users got 551 tokens/s in total and one user 66 (the version before 4b with 8 bits, `results/2026-12-31-0219-compare-change-9cbc86f.json`).

**2. 16 agents all start with the same 1,000-token instructions. What does your server do with that shared text, and what does it save?**

- I said: it can process it all together, which saves memory.
- That's half of it. What was missing: the text isn't processed 16 times together, but once. And the larger win is time, not memory.
- How it works: reading text produces keys and values, the model's notes about each token, which it needs for every later token (the KV cache). They depend only on the text up to that point, so the same start gives the same notes. The server stores them in blocks of 16 tokens. The first agent fills the blocks, and the other 15 point to them. Each agent only gets blocks of its own for the text that differs.
- Practice this: "The shared start is read once and its KV cache is stored once. Every other agent points to the same blocks, so an extra agent costs only its own question and answer. With 16 agents, the last first token came after 1.1 seconds instead of 17.6, and the answers are exactly the same as without sharing."
- Numbers behind it, with 16 agents: 42 MB of extra memory instead of 453, and 431 tokens/s in total instead of 100 (8 bits, before the 16-bit cache, `results/2026-12-29-0528-load-5ce9454.json`).
- The honest gap: only text from the very start can be shared. One different word at the beginning, such as a name or a date, and everything after it is read again. So agents should put what differs at the end.
