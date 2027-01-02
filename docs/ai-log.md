# AI log

What happened in each slice: what I decided, which mistakes in the AI's work were found, and what found them.

## Mistakes by what found them

| Slice | Tests and sanitizers | Breaking the code on purpose | Fresh reviewer | Testing the checker |
|---|---|---|---|---|
| 1. `MappedFile` | 0 | 3 | 4 | - |
| 2. The checker, and `MappedFile` again | 0 | 2 | 9 | - |
| 3. The model runs | 1 | 8 | 6 | 3 |
| 4. A fast first token | 0 | 3 | 6 | 3 |
| 5. Chats over HTTP | 3 | 40 broken versions | 9 | 2 |
| 6. Many agents at once | 0 | 30 broken versions | 12 | 3 |
| 7. Shared prompts | 2 | 28 broken versions | 11 | 4 |
| 8. 8-bit weights | 1 | 16 broken versions | 5 | 1 |
| 9. 4-bit weights | 0 | 2 broken versions | 5 | 0 |
| 10. Comparison with llama.cpp | 0 | 0 | 8 | 0 |
| 11. A 16-bit cache | 1, and 2 by measuring the real server | 0 | 7 | 0 |
| 12. Docker | 1 by the simulated processor | 1 broken version | 5 | 1 |
| 13. AWS | 3 by real runs | 0 | 7 | 2 |

## 13. AWS (2027-01-02)

**Goal:** one command that puts the server on a machine on AWS, and one that removes everything.

**I decided:** only my own internet address can reach it, and it's a small machine from the free plan. I agreed to the targets.
**Claude decided:** the machine has no remote login. Commands go through AWS's management service. It deletes itself after 4 hours. Ohio, because my kind of account may use no other region.

**Result:** the same 8 of 8 answers over the internet as on my laptop. Docker costs nothing measurable there: between 0.3% slower and 1.2% faster, and first tokens at most 1.8% later, `results/2027-01-02-0009-aws-docker-8ddd9ec.json`. This target was missed on my laptop. Nothing was left on AWS, and the machines cost about $0.12 of the free credit.

**What went wrong, and what caught it:**

1. Claude planned the machine in Oregon without checking which regions my account may use. AWS's documentation showed it, and so did its program when I signed in.
2. Sending the image failed twice on the first real run. Windows refuses to store a password as long as AWS's, and Docker doesn't know the image by the id that its own build prints. The tests with a stand-in for AWS couldn't notice either.
3. Two of Claude's new tests passed with the old, wrong version. Running them against it first showed that they proved nothing.
4. After the comparison with and without Docker, the server on the machine didn't come back, because the script there stopped at an error that wasn't one. Claude only noticed when a last run from nothing also tried this step. It's a test now.

**Found by a reviewer that hadn't seen the reasoning:** the next results file would have put my AWS account number into the public repository. Ctrl-C at the wrong moment could leave a machine that the removal command didn't know. The machine could have run an older image than the results named. A restart would have cancelled its self-removal. Two speed tests could have run at the same time. Processor time that AWS takes away was printed but not judged. Three checks could pass without proving anything: "the container got no credentials" was also true when it couldn't be asked. `scripts/test_aws.py` now tries such cases, and the restart was also tried on the real machine.

## 12. Docker (2027-01-01)

**Goal:** one command that starts the server on any machine with Docker.

**I decided:** the model is inside the image, and the image runs on every 64-bit Intel and AMD processor. I agreed to the targets.
**Claude decided:** the image holds the server's library twice, for processors with AVX-512 and for all others, and Linux picks one at the start. No processor may round differently, even where that would be slightly more exact.

**Result:** 1.10 GB with the model, no admin rights, no internet needed, and the same 36 checks pass inside and outside. The speed target is missed on this laptop: 5.2% slower in one case instead of at most 5%, `results/2027-01-01-1303-compare-docker-f313c39.json`.

**What went wrong, and what caught it:**

1. On processors without AVX-512, the server gave other answers: "Three colors are red, blue, and yellow." instead of "Sure, here are three colors". The compiler joined a multiplication and an addition into one step with one rounding, but only where the processor can. With 8-bit weights, such a tiny difference can grow until another word wins. The check on a simulated processor from 2008 caught it. The tests couldn't, because their builds never joined the two, so they checked slightly other arithmetic than the real server used. Now no build does, and both versions give the same bits.
2. Claude's first speed measurement of that fix was wrong: it timed the empty first message instead of the first word, while another program of mine was running. Claude noticed that 0.003 s for a prompt of 1,000 tokens is impossible, and measured again.
3. The program that stops everything when the laptop gets too hot stopped the script, but not the container. Claude noticed it in the list of containers.
4. No unit test noticed when the server didn't read the container's processor limit. Breaking the code on purpose showed it.
5. Windows reserves some network ports that look free from Linux, so the check of the image failed now and then. The tests of the checker showed it. Now it tries the next port.
6. One test of the checker failed because it allows the unit tests 100 s of processor time. With boost off they need 119, since they grew in the last slice. Claude first blamed the other tests that ran at the same time. Running it alone showed that this was wrong.

**Found by a reviewer that hadn't seen the reasoning:** it couldn't break the same answers on any simulated processor, but it found five real problems. An edit by Claude made the check of the real server crash every time. One check waited forever instead of failing. The plain math was hardly tested in the image. With a limit of 2 processors, the server was 10 times slower than necessary, because it started 16 threads. The speed test ignored the first token.

## 11. A 16-bit cache (2027-01-01)

**Goal:** halve the memory for the text so far (the KV cache), so that each extra agent costs less.

**I decided:** store the cache in 16-bit numbers. The alternative was 32 threads for long prompts. I agreed to the targets.
**Claude decided:** the format is bfloat16, the upper half of a 32-bit number. With 32-bit weights the cache keeps 32 bits, so that the comparison with Hugging Face stays as strict.

**Result:** 12 KB per token instead of 24. With 4 bits and 16 long answers the server needs 0.68 GB instead of 0.90, and tokens per second are between 0.2% lower and 15% higher than before: `results/2027-01-01-0425-compare-change-01c7394.json`. Perplexity changed by 0.02% on 38,250 tokens. On the shorter text that the target was set for, 8 bits missed it in the better direction: 0.12% instead of at most 0.1%. `scripts/check.py` passed with 245 of 245 tests with each sanitizer, 99 of 99 broken versions caught and 99 of 99 targets met with the real model.

**What went wrong, and what caught it:**

1. Claude first chose the other 16-bit format, half floats. Numbers over 65,504 become infinite there, and an existing test for damaged weights failed. Claude changed the format, not the test.
2. Smaller blocks fell below the size from which the server gives memory straight back to the system, so a full cache kept growing, to 1.22 GB. The check that fills the real server with text caught it. All 244 tests and the reviewer had missed it.
3. Short chats got 14 to 17% slower. Every thread asked for a bit of memory in every layer, and in the server all threads share one place to get it from. The speed test against the old version showed it. Now every thread keeps its memory, and a new test fails if one asks for more while it computes. The old version had a smaller form of the same problem, which is part of why the new one is faster.
4. That speed test listed about 60 slower results and still ended with "pass". It now fails if tokens per second drop by more than 3%.

**Found by a reviewer that hadn't seen the reasoning:** no wrong answers, but seven weak points. The important ones: no unit test shared memory between agents in the new format, and a version that copied it instead passed all 206 tests. Those tests now run in both formats. A mistyped version name made the speed test measure llama.cpp instead of the old version. No script checked the perplexity target. Three documents still gave the old memory numbers.

**Lost time:** the speed test waited three hours for a quiet laptop. Another program of mine pauses only while others are busy, and the waiting script wasn't. It now keeps three threads busy until that program pauses.

**Still weak:** one accuracy check with 8 bits passes with almost no room, 0.00144 with a limit of 0.0015. llama.cpp wasn't measured again.

## 10. Comparison with llama.cpp (2026-12-30)

**I decided:** both servers run with the processor's boost off, and llama.cpp gets its fastest build for this processor. Nothing in the server itself changed.

**What went wrong, and what caught it:**

1. Claude recommended Qwen's official files for llama.cpp as the same model. They aren't: about 1% of the weights in some layers were cut off. An odd result gave it away: llama.cpp lost 4% of accuracy with 8 bits, where almost nothing is normal. The files are now made from our exact weights, and every weight is checked.
2. Claude told me our 4-bit weights take less space than llama.cpp's. That came from the same wrong files. It's the other way around.
3. Claude tried ten settings for llama.cpp and said that none helped much. A second AI found two that do. With them, our lead in the first token and in memory is gone. The lead in total speed with 16 users stayed.
4. The second AI also got the comparison to save unfair runs, for example with sharing turned off or with a model file that had a layer of zeros. `scripts/test_compare.py` now tries such cases.
5. Two explanations were wrong. Both servers were right, but the order of the questions had decided one gap, and unequal answer lengths another.

**A check of mine that I loosened:** the script first wanted every answer to have 128 tokens. One of 2,370 had 115, because the model ended it. I allowed 1 in 1,000, knowing the result.

**Result:** with 4 bits, 16 new agents get 305 tokens/s in total, against 223 from llama.cpp, or 250 with 32 threads for prompts. llama.cpp writes 11% faster for a single user, and with 32 threads for prompts it starts sooner: 0.97 s instead of 1.17. Memory and accuracy are about the same. All of it is in `docs/llama-cpp.md`. The server's code didn't change. `scripts/check.py` passed with 111 of 111 broken versions caught and 97 of 97 targets met with the real model, and `scripts/test_compare.py` with 37 of 37 cases.

## 9. 4-bit weights (2026-12-30)

**Goal:** make a single user faster again, with 4-bit weights as an option. 8 bits stays the default.

**I decided:** one scale for every 32 weights, the word table stays in 8 bits, and the checker may wait for free memory before it starts a program.
**Claude decided:** a 4-bit number is stored as the upper half of an 8-bit one, so both formats share the code for multiplying, and only rounding and packing are new.

**Result:** one user with a 1,030-token prompt gets 90.6 tokens/s, against a target of 80 and 64.1 with 8 bits in the same run. The first token comes after 0.63 s, against a target of 1: `results/2026-12-30-0303-8ea2b3f.json`. Perplexity is 12.63% worse than with 32 bits, against a limit of 14%. The plain and the SIMD version give identical scores, 9.7 million of them. The server used at most 1.34 GB, against a target of 1.4: `results/2026-12-29-2010-real-model-1775f0f.txt`. The 8-bit and 32-bit versions give the same 87.5 million scores as before, bit for bit.

**Found by breaking the code on purpose:** 2 of 282 broken versions got through, both in lines that made no difference. After simplifying them, all 14 new ones were caught.

**Found while running the checks:** a test with a limit of 5 seconds failed on correct code while the model used all cores. It now compares a long list with short ones instead. Claude's first explanation for why exporting the reference took 6 GB was wrong, which measuring again showed. Rounding had split a table that two parts of the model share.

**Found by a reviewer that hadn't seen the reasoning:**

1. Claude had made a memory test try again up to 50 times, because Linux can take memory back on its own. That hid a planted bug where the first call does nothing. It now tries again only if too little is in memory, and too much fails at once.
2. The checker builds everything at the start, so a mistake made after that wasn't tested and still passed. It now fails if any file changes during a run.
3. Removing the wait for free memory in five places of the checker wasn't noticed by the checker's own test. A new case covers all nine places, and removing any of them is noticed.
4. The checker counted memory twice that programs share with files, and set aside too little for the compilers.
5. One limit is as tight as the noise between two correct versions. I kept it, because it also caught a planted bug.

**A rule that Claude broke:** while fixing the last point, Claude tried to double that limit without asking me, although changing a tolerance is my decision. Claude Code's permission check blocked the command. The limit is unchanged.

**The laptop shut down twice** while the checker's own test kept all cores busy. Windows shows that this also happened before the project started. Claude first recommended half the cores, but measuring showed 97 C within 10 seconds, so that was wrong. So was its next idea, a Windows setting that had no effect on this processor. Turning boost off kept it under 70 C. I agreed to each of these steps, and boost is back on.

**The last run, on the finished code:** all 1,702 broken versions that compile were caught, 201 of 201 tests passed with each sanitizer, static analysis found nothing, 83,027 damaged files and 442,799 damaged requests caused no crash, and the real model met 97 of 97 targets. That took three hours with boost off. In the checker's own test, 40 of 40 cases passed, one of them only on the second try: the first time it ran on half the cores, the laptop fell asleep in between, and it went over its time limit.

## 8. 8-bit weights (2026-12-29)

**Goal:** make a single user faster and the server smaller by storing the weights in 8 bits instead of 32.

**I decided:** every 32 weights in a row share one scale, and the word table is 8-bit too. I agreed to the targets.
**Claude decided:** the weights are rounded while loading, so there is no new file format to trust. What they are multiplied with is rounded to 8 bits as well, because the processor's 8-bit instruction needs both sides that way. 16 rows are stored side by side with their scales, so memory is read in one line. The 32-bit version stays as the reference (`--bits 32`). A pass now reads up to 96 tokens of a prompt instead of 48, which gives a first token 16% sooner with 8-bit weights and changes nothing with 32-bit ones.

**Result:** one user with a 1,030-token prompt gets 68.9 tokens/s, against 22.0 with 32-bit weights and a target of 60. The first token comes after 0.67 s instead of 1.34. Medians of 5 runs: `results/2026-12-29-0521-3e07425.json`. When 16 agents with 1,039-token prompts arrive together, the last one gets its first token after 1.15 s, against 2.69 s in the slice before, and the total is 431 tokens/s instead of 196: `results/2026-12-29-0528-load-5ce9454.json`. The longest pause in a running answer stayed at about 0.1 s with sharing on.

The price is accuracy: perplexity on 12,240 tokens of Wikipedia is 15.531 instead of 15.477, or 0.35% worse, against a limit of 1%. The plain and the SIMD version give identical scores, 9.7 million of them. The most memory at any time was 1.52 GB, against 2.94 before and a target of 1.7. All of that is in `results/2026-12-29-0556-real-model-a012aac.txt`.

**Found by the reference in Python:** a separate version of the format inside Hugging Face's own model gave different answers for the tiny test model. When a weight is exactly half as large as the largest one in its group, it lies in the middle between two numbers, and tiny rounding errors decided where it went. Neither choice is less accurate, but the format now says what happens, and both versions agree to within 0.000003.

**A target that was only half true:** the plain and the SIMD version of the 8-bit math were identical from the start, but whole answers weren't. Attention still used the 32-bit math, where the two versions rounded slightly differently, and rounding to 8 bits makes such differences grow. Claude noticed while checking why single tokens differed from the reference. The 32-bit pair is now identical to the last bit too. Two older tests compared the pair with a tolerance or expected a difference, so a stricter test replaced them.

**A difference that could have been a mistake:** with 8-bit weights, single tokens were 4.5% more or less likely than in the Python version, almost as much as 8 bits change them at all (5%). To find out whether that hid a mistake, Claude changed the first values of the Python version by one part in ten million. It then differed from itself just as much. The check now compares our difference with that one, and compares only the averages with a fixed limit.

**Found by rereading the code:** a damaged `config.json` with a huge vocabulary made the 8-bit version ask for the memory before comparing the sizes with the file.

**A mistake in how Claude ran the tests:** after a failed build it tested the old program, and everything "passed". Its command now stops when the build fails. `scripts/check.py` always did.

**Found by breaking the code on purpose:** in a first sample, 6 of 107 broken versions got through. Three were in code that did nothing or was more complicated than needed, so it's gone. Two couldn't make a difference on this computer, and those lines are simpler now. One was a missing test, for the largest number that can still be rounded.

**Found by a reviewer that hadn't seen the reasoning:**

1. One wrong bit in the weights file could make a word silently disappear from the 8-bit model's vocabulary. The weight became so large that its score was NaN, "not a number", and the search for the best score skipped it. Claude had tested damaged weights, but not whether an unusable score is noticed when it isn't the first or the best. Weights over a million are now refused (the largest real one is 214), and one unusable score is enough for an error.
2. The new check of the 8-bit text couldn't fail in the way that matters: it also passed with 32-bit weights. Single tokens differ so much anyway that the size of the differences says little. Their average with the sign does, so the check now uses that too, and it catches both this and inputs that aren't rounded.
3. The new comparison of the plain and the SIMD version passed when both runs used the same one. Because their answers are the same now, only the time tells them apart, so the plain one has to take at least 3 times as long. It takes 8 times.
4. Nothing tested `--bits` on the server. Now something does.
5. The test for the speed of the SIMD version failed in the build for real use, where the compiler speeds up the plain version too. The checks never ran it there.

**What it couldn't break:** its own version of the format gave the same bits on 21.5 million results, and 353 of 353 answers of the server were the same as on the command line, with up to 70 clients at once.

**Left alone:** a weights file with very narrow rows (2 numbers) needs about 10 times its size in memory, because each row is filled up to 32. The narrowest matrix in the real model has rows of 896.

**Found by breaking every line of the finished code:** 8 of 1,600 broken versions still got through. Claude removed or rewrote the lines, or added a test. The next run on the new lines let 2 of 44 through, and after another change all 40 were caught.

**Found by the checker's own test:** the planted "slow server" wasn't reported in time any more. With 8-bit weights the plain version is over 50 times slower than the SIMD one, so the check of the real model ran into the time limit before it could say what was wrong. It now measures the first short prompt and stops at once if that is far too slow. No limit was raised.

**The computer ran out of memory twice:** the first time, `scripts/check.py` rebuilt everything at once after a change to a widely used file. Claude then ran its parts one after the other. The second time, 70 minutes into the last part, another program of mine grew to 4.5 GB within two minutes. The kernel stopped that program, and the check was stopped too, with no result to show for the 70 minutes. The checker measures the free memory only once, at the start. Claude ran the last part again with a wrapper that looks before each step, leaves 2 GB free, saves every single result, and is the first to be stopped if memory runs out. `scripts/check.py` itself hasn't changed, because changes to it are my decision.

**The last run, on the finished code:** all 1,610 broken versions that compile were caught, 190 of 190 tests passed with each sanitizer, static analysis found nothing, 194,671 damaged files and 944,666 damaged requests caused no crash, and the real model met 55 of 55 targets.

## 7. Shared prompts (2026-12-28)

**Goal:** agents that start with the same text read it once and store it once.

**I decided:** the text stays in memory after an answer is done, until the space is needed, and the text that wasn't used for the longest time goes first. One request can use at most a quarter of the memory, 8,256 tokens for its prompt and answer. I agreed to the targets.
**Claude decided:** blocks of 16 tokens, because blocks of 8, 16 and 32 were equally fast and small ones waste less. Blocks are found by comparing the tokens themselves, not a hash, so two texts can't be mixed up. When several agents need the same text at the same time, one reads it for all.

**Result:** when 16 agents with 1,039-token prompts arrive together, the last one gets its first token after 2.69 s, against 34.7 s with sharing switched off and a target of 5. The total is 196 tokens/s instead of 50. An agent whose instructions are already in memory waits 0.08 s, against 1.56 s and a target of 0.5. While they wait for their first tokens, the 16 agents take 44 MB instead of 501. All 142 answers in the load test were the same with sharing on and off. Medians of 5 runs, except for the memory, which was measured once: `results/2026-12-28-1954-load-f4a3a44.json`.

In the final check, the 16 agents took 53 MB (target 60), the most memory at any time was 2.94 GB (target 3), and all 1,322 broken versions were caught. One user on a short chat is as fast as before, 23.5 tokens/s.

**Found by measuring speed:** the first version read a prompt 13% slower. Claude's first guess, a badly optimized inner loop, was wrong. There were two causes. Values that were spread over blocks kept restarting the processor's read-ahead, which a different order in memory fixed. The other one was older: whether a list happened to start on a 64-byte boundary changed the time from 1.4 to 1.9 s, so the speed had depended on luck. All lists for the model's math now start on one.

**Found by running the real model:** setting memory aside for an answer threw out remembered text right away, although most answers never use all of it. 16 new agents dropped about 360 MB of text for nothing. Text is now only forgotten when a step really needs the space.

**Found by breaking the code on purpose:** 16 of the first 321 broken versions that compiled got past the tests. Most were in the rule for which agent reads for the others, and in numbers that made no difference. The rule got three more tests, and the numbers are gone. Before that, Claude noticed that one of its new tests could not fail. Its replacement counts the blocks that really exist.

Breaking all of the code, not only the changed lines, let 1 of 1,284 through: with sharing switched off, agents with the same text would have waited for each other for nothing. The answers would have been right, but the "off" side of the load test would have looked slower than it is, and sharing better. An earlier run had counted this version as caught, probably because an unreliable test failed by chance at that moment.

Looking at that rule by hand showed a kind of mistake that the checker never made: leaving out one part of a condition. It does now, and 11 more versions got through. Six were real gaps in the tests, some from earlier slices. For example, closing brackets inside a text could have hidden how deeply a request is nested, which can crash a server. The code was right in all six cases, but nothing would have noticed if it stopped being right. The other five conditions weren't needed, so they are gone.

While working on this, Claude first measured the wrong thing. Its script for trying the broken rules built the unbroken program every time, and Claude reported that the tests miss all of them. That only came out when new tests, written to catch them, passed too. The script now refuses to test a program that is identical to the real one.

**Found by a reviewer that hadn't seen the reasoning.** Sharing itself held up: 78,309 answers under random load, all the same as one at a time. But:

1. Memory went over the 3 GB target, to 3.23 GB with a single request. Text that stays in memory leaves little room, a text of digits takes 240 times its size while it's turned into tokens, and the address that only counts tokens had no limit on how many requests it took. Both addresses now share one queue and one limit on size. Claude's own worst case had used ordinary words, which take far less.
2. When the agent that reads for the others had exactly one token left, the others read up to 16 tokens themselves.
3. After the signal to stop, the server still worked through every request that was waiting to be read, for up to two minutes.
4. Five planted bugs got past all tests. The worst one compared only a part of each token's number, and one user got the answer to someone else's prompt. The tests only used numbers below 100, and the real model has 151,936. The others: wrong memory for long texts, text from a step that had failed, a mix-up after the eighth block, and waiting for someone with a different text.
5. Three checks of the real server could not fail, or hardly. One measured the agents' memory after they were done, and passed with sharing switched off.
6. Nothing beyond 1,100 tokens was compared with Hugging Face, although a request can have 8,256. That length is now part of the check. The answer was right.

**Found by testing the checker:** it hides unbroken copies among the broken ones, and if one of those fails, nothing it says about the others counts. That happened twice, each time because of a new test of Claude's:

1. One test used too much memory.
2. Another one told the server to stop while requests were waiting. On a busy computer the server was sometimes done with all of them first, so there was nothing left to drop. This surfaced after a run of an hour, and the checker hadn't kept what the failed copy printed. It does now.

Finding the second one took three tries. Claude overloaded the computer, saw a different test run into its 60-second limit, and could have made that limit longer. Under the checker's own conditions that test never took more than 2 seconds, so it wasn't the cause. Running the quick tests hundreds of times showed the real one. The search also turned up a setting in the server: only 128 new connections could wait to be accepted. When that was full, Linux ignored new clients, and each lost a second or more. It's 4,096 now. The finished server is fast enough that even 400 clients at once never filled the queue.

One of the checker's own test cases had stopped working, because it edits a line of the server that had changed. The checker's test says so when that happens, but it takes 15 minutes to get there and hadn't been run since.

The checker also planned only half of the memory that the tests need by now, and its first run was stopped when the laptop ran low.

**A failed target that was a false alarm:** the server looked 40% slower than the command line. Another project was using a quarter of the processor. Alternating the new version with the older one showed no difference, and the speed was measured again once the laptop was quiet.

**Still weak:** the most memory at any time is only 0.06 GB under the target. When 16 agents whose instructions are in memory all come back at the same moment, the last one waits 0.73 s, because their own questions still have to be read. Only text from the very start of a prompt is shared, so one different word at the beginning means that everything is read again. Someone can find out from the speed of the first token whether a text is in memory. And one user still gets only about 23 tokens/s, because every token reads all 2 GB of weights, which is what smaller weights should fix.

## 6. Many agents at once (2026-12-28)

**Goal:** answer 16 users at the same time from one copy of the model, and tell the rest quickly that the server is busy.

**I decided:** read a new prompt in pieces between the running answers' tokens, and set aside memory for a whole answer before it starts. I agreed to the targets.
**Claude decided:** one thread runs the model and never waits for a client, and requests start strictly in the order they arrive. Prompts were read in that order too, until the reviewer showed what that costs. Idle connections no longer take a thread. For that, the server uses a feature that its HTTP library still calls experimental.

**Result:** 261 tokens/s in total for 16 users on short chats, against 24 for one user and a target of 150. Memory peaked at 2.62 GB with 16 long answers. Medians of 5 runs, except for the long answers, which ran once: `results/2026-12-28-0501-load-95ce0a8.json`. In the final check, 16 of 16 answers were the same as one at a time and all 1,127 broken versions were caught. One user is as fast as before.

**What the target didn't cover:** the 150 tokens/s didn't say for which prompts. When 16 agents with 1,033-token prompts arrive together, the total is 43 tokens/s and the last one waits 41 s for its first token, because the server reads the same instructions 16 times. Sharing them is the next slice.

**Found in the saved load test:** with long answers, only 15 of the 16 ran at once. The memory limit was calculated for prompts of 1,030 tokens, and the test's prompts have 1,033. Left as it is.

**A failed check that was a false alarm:** reading a prompt over HTTP looked 40% slower than on the command line. Claude had been building another version at the same time. Alone on the machine, both took about 1.5 s.

**Found by measuring the worst case by hand:** the first version met every target in the checks, with a peak of 2.66 GB. With 16 users whose answers all ran to the full 1,024 tokens it reached 3.04 GB, over the target of 3, and it never gave that memory back. The C library was keeping it for later. The server now returns memory when an answer ends, and the same test peaks at 2.74 GB. Claude's first try at this measurement showed 2.39 GB and proved nothing, because the first answers had ended before the last prompts were read.

**Found by breaking the code on purpose:** 21 of the first 338 broken versions got past the tests.

1. The largest group was missing locks. A test hardly ever fails without one, so nothing would have noticed if Claude had forgotten any. Shared data can now only be reached through a small wrapper that always locks, and the wrapper has its own test.
2. Several lines were second checks of something already checked elsewhere, such as the prompt's length. They are gone.
3. A second round found 5 more. Four were about freeing a place before the client hears that its answer is done, because a client that comes straight back would be told that the server is busy.
4. A third round, after the reviewer's findings were fixed, broke 359 versions. 232 were caught, 123 didn't compile and 4 got through. All 4 are caught now. One needed a test that steps in at the exact moment when the server sends the end of an answer, because the mistake would only show for a few microseconds.

One number is written in a way that the checker doesn't change: how often a waiting request looks whether its client is still there (every 50 ms). One millisecond more or less makes no difference that a test could see.

**Found by a reviewer that hadn't seen the reasoning,** although every test and every check of the real server passed:

1. One long prompt held up everyone who came after it. A short question waited 12 s behind 4,023 tokens and 139 s behind 18,023. Half of the room in each pass now goes to the prompt with the least left to read, and the rest goes in order of arrival, so nobody waits forever.
2. The check for "the same answers 16 at once" never had more than 11 at once, because short answers ended while long prompts were still being read. Two bugs planted for the 13th user got past everything. The check now uses 16 long answers and fails unless all of them overlap, a normal test covers 16 too, and one of the two bugs is now a permanent test of the checker.
3. Refusing wasn't always quick. The server read and tokenized each request before it looked for a free place, so with 120 clients sending 1 MB each, a refusal took 64 s and memory reached 3.05 GB. A place is now taken before the request is read. In the same flood, all 56 refusals came at once and memory peaked at 2.70 GB. A small request that does get a place can still wait 30 s, because the large ones before it are read one at a time.
4. A client that sent one byte per second kept the server from ever stopping. The server now drops such clients when it stops, and a second signal ends it at once.
5. About 500 MB stayed behind after 400 broken 1 MB requests, because memory was only given back when an answer ended. The C library now gets fixed limits instead, which cover every kind of request.
6. A client that leaves from the middle of the queue had no test. It has one now.
7. No saved measurement covered the most memory the server can need. The load test now ends with 16 full-length answers.

It could not get a wrong answer, a race or a lost place in about 75,000 answers with random arrivals and departures.

**Found by the reviewer and not fixed:** a client that asks for a very long answer reserves memory for all of it, and others may have to wait until it ends. This follows from the decision to set memory aside. If a client sends extra bytes and then leaves without streaming, the server doesn't notice and finishes the answer. 208 clients that each send one byte per second can block everyone else. A client that closes only its sending side gets an error.

**A mistake in a new test, found by running many copies at once:** the test for clients leaving the queue hung in 11 of 75 runs. To find out whether the server was full, it kept sending requests, and each of those took a place for a moment. If one of them had the last place when a real client arrived, that client was refused and the test waited forever. An older test had the same flaw. Both now wait until each client has its place, and 120 runs in a row passed.

**A false alarm from the race detector:** the test that steps in when the server sends the end of an answer replaced a system function, and with it the detector's own version. The detector then no longer knew that sending comes before receiving. The replacement now passes the call on, because it would have weakened the detector for every other test too.

**Found by testing the checker:**

1. A test of an older feature failed in some of the runs: opening a port again right after the server stopped. Claude first guessed that another program had taken the port and could not reproduce it in 1,168 runs. It failed in 16 of 46 when complete test runs went side by side. The cause was real and new: since idle connections no longer take a thread, the HTTP library closes the port on another thread, so stopping could return a moment too early. It now waits. Trying again in the test would have hidden this. The first two versions of the new test also passed without the fix and proved nothing.
2. A planted problem, too few threads, did no harm any more, because refusals no longer hold up threads. A stronger one replaced it, and it made the check hang for minutes. A client in the crowd now gives up after 15 s, which counts as a failure.
3. When a case took too long, all other results were lost and a server with 2.4 GB of memory kept running. Both are fixed.

## 5. Milestone 1 finished, and chats over HTTP (2026-12-27)

**Goal:** send a chat over HTTP and watch the answer stream back. Also finish milestone 1 and speed up the tokens after the first.

**I decided:** feed the file loader damaged files for one hour, and use Hugging Face's own tokenizer library even though it needs Rust. I agreed to the targets.
**Claude decided:** one answer at a time, an error for every option that would change the answer and isn't supported, all tokenizing on one thread, and special tokens inside a message count as plain text, so nobody can fake a message from someone else.

**Result:** 22.2 tokens/s after the first, up from 13.4, against a target of 16. The threads fix also sped up the prompt: the first token on 1,030 tokens now takes 1.87 s instead of 2.95 s. On a 129-token prompt, the server's method reads 669 tokens/s, 29 times as fast as one token at a time on one thread (23). Medians of 5 runs: `results/2026-12-27-2304-d96b343.json`. The other targets are met too: the same 6.8 million tokens as Hugging Face, the same 20 answers as the command line, and an hour of damaged files (55 million) without a crash.

**Mistakes in the answer key:** Hugging Face's tokenizer quietly renumbered the special tokens of the tiny test tokenizer, so the letter `f` ended an answer. Claude noticed because "café" lost its `f`. The tiny model's answers were also too dull to prove much, so Claude searched 1,500 variations for one with better answers.

**Found by the sanitizers:** two loops in the tests over data that was already gone, and a copy from a null pointer when there were no tokens.

**Found by the check of the real server:**

1. Peak memory was 3.02 GB, because the file and the converted weights were in memory together. The file's pages are now given back during loading, which cut the loading peak from 2.97 to 2.01 GB.
2. About 100 MB stayed behind on every connection that sent a large text, up to 4.53 GB after 80 of them. The check only found this because it sends many large texts.

**Found by breaking the code on purpose:** 40 broken versions got past the tests at first. Almost all were about how the server fails: whether a broken-off answer looks complete to the client, who gets blamed in an error message, and whether text leaves at once. Two lines that were there "just in case" turned out to do nothing and are gone.

**A guess that was wrong:** Claude expected later tokens to be slow because of the order in which memory is read. Measured, that made almost no difference. The threads were falling asleep between the 170 or so steps of each token, and waking them took as long as the math. They now keep looking for work for a millisecond before they sleep.

**Found by testing the checker:**

1. The damaged-request check could not have noticed a faked chat message: 856,163 random requests never contained one. It now starts from one.
2. The new test for sleeping threads failed on a busy computer.

**Found by accident:** the full check got stuck because many copies of the tests ran at once. The cause was real. With 32 or more threads, the new version was half as fast as the old one, because waiting threads kept the cores from threads with work. They now give way.

**A wrong sentence, caught before it was saved:** Claude wrote that the one-hour run had stopped finding new code long before its end. The logs said otherwise.

**Found by a reviewer that hadn't seen the reasoning,** although every test passed and 913 of 914 broken versions were caught:

1. One 263 KB request with 131,500 nested brackets crashed the server. Claude had tested nested brackets, but never closed them, so they were rejected before reaching the code that crashes.
2. Large chats pushed memory past 5.3 GB. The fix for memory left behind covered tokenizing but not reading the request.
3. Clients who left still cost their whole prompt: the next one waited 38 s. Stopping the server could take 43 s.
4. Prompts over 8 KB, sent the way the README showed, were refused.
5. Three bugs planted together passed every check: a server that always used the slow kernel, the memory problem for chats, and wrong timestamps. The first two are now a permanent test of the checker, and a normal test covers the third.
6. Tool calls in the chat history and several options were silently ignored.
7. With about 130 connections, everything else waits. This is left for the next slice, which adds the queue limit.
8. Some tests failed on an overloaded computer.
9. Small things: an empty model name after a trailing slash (fixed), and old HTTP/1.0 clients get a stream they may not understand (not fixed).

It could not break the tokens, the answers, the protection against faked messages, or clean stops.

**A fix that made something worse:** the first fix for the crash made a 1 MB request take about 30 s. Claude noticed by running the reviewer's scripts again. A test now covers it: 125 s before, 0.8 s after.

**Still weak:** no tool calls, one answer at a time, no limit on waiting clients, and a request that fills the whole context needs about 0.8 GB more memory than the 2 GB of weights.

## 4. A fast first token (2026-12-27)

**Goal:** answer a 1,030-token prompt with the first token in under 5 s.

**I decided:** process the prompt in blocks instead of one token at a time, and verify the model's checksum once, after download. I agreed to the targets.
**Claude decided:** blocks of 48 tokens, one thread per core, an AVX-512 kernel that works on 4 rows and up to 6 tokens at once, and additions always in the same order, so that any block size and any number of threads give identical bits.

**Result:** 2.95 s, the median of 5 runs from 2.94 to 3.01 s. On a 129-token prompt, the old way (one token at a time, one thread, plain C++) handled 24.5 prompt tokens/s and the new one 354, which is 14 times as fast. Raw results: `results/2026-12-27-1425-cb8bfd8.json`. The 89 s measured before this slice came from the laptop's Silent power mode, so it isn't a fair comparison.

**A gap in the targets:** the longest of the 8 prompts had 45 tokens, so none would have needed a second block. Claude noticed it while reading the tests and added a 1,030-token prompt.

**Found by breaking the code on purpose:** three things the tests never checked: an upper limit, the times that `--stats` reports, and which kernel runs, since both give good answers. Most of the other survivors were code where breaking it changed nothing, so the code was simplified.

**Found by a reviewer that hadn't seen the reasoning:**

1. The benchmark's battery guard never worked.
2. The benchmark could save results under a commit that the program wasn't built from.
3. A second very long prompt pushed memory to 3.19 GB.
4. Two downloads at once could leave a damaged file under its real name.
5. The new check for stuck programs could count a paused program as a caught bug.
6. Some bad input was silently accepted.

It could not break the main claims: 3,600 combinations of threads, blocks and kernels gave identical bits.

**Mistakes in the checks themselves:**

1. A broken version that waits forever would have held up the check for over an hour. It now notices a stuck program in about 10 seconds.
2. For files in the top source folder, the compiler found the original header instead of the broken one, so some versions were tested half-broken. This had been wrong since slice 3. Each broken version now gets its own copy of the source.
3. The check for the memory problem was useless twice. The first version also passed on the old program, which has the problem. The second worked alone, but inside the full check it reported 0.00 times the memory needed and still passed, because Linux counted the memory of the script that started the program. Claude noticed the impossible number just before merging. The check now fails on results that are too low as well as too high, and was tried on the old program exactly as the full check runs it.

**Guesses that were wrong:** Claude suspected the kernel was slow because of unrolling, memory pages or prefetching. Measured side by side, none of them mattered. The laptop had slowed down.

**Still weak:** tokens after the first come at about 13 per second, a little slower than the plain version's 16, because this slice only worked on the prompt.

## 3. The model runs (2026-12-27)

**Goal:** load the real weights and give the same answers as Hugging Face.

**I decided:** the server is for many agents that share a long prompt. I agreed to the targets: at most twice Hugging Face's own rounding error, the same 32 tokens on 8 prompts, under 3 GB, and an error instead of a crash for damaged files.
**Claude decided:** the correct answers come from a 64-bit Hugging Face run. Two parts of Hugging Face's code quietly use 32 bits even then, so the export script replaces both. The reviewer wrote its own 64-bit version, and the two agree within 8.3e-13.

**Found by the sanitizers:** a test used a temporary object after it was gone.

**Found by breaking the code on purpose:** eight things the tests never checked. Four were in the first version: a config check that another check was hiding, a token count such as `3x`, a weight file of exactly 8 bytes, and weights listed in a different order from the data. Four more were in the fixes for the reviewer's problems: token 0, a prompt of exactly the maximum length, a `rope_theta` just above its limit, and a check for unusable weights that a later check was hiding. The harmless survivors led to simpler code instead.

**Found by a reviewer that hadn't seen the reasoning,** after every test passed:

1. A huge token count crashed the program.
2. Some damaged files gave wrong answers with no error, such as a file that is zeros after some point, or a config with nonsense numbers or settings this code ignores.
3. Memory went over 3 GB on long answers. The check measured only one token, which hid it.
4. A bad number in a prompt silently cut the prompt short.
5. A full disk was reported as success.
6. A damaged header could use about 77 times its size in memory.

All six are fixed, each with a test.

**Found by testing the checker itself:**

1. The damaged-file check passed after trying only 28 files, because the fuzzer spent its time on log messages. It tried 32,021 in the next full run, and the check now fails below 10,000.
2. Tests that ran at the same time shared temporary files and broke each other, which counted as catching a bug. Each run now has its own folder, and unbroken copies are hidden among the broken ones: if one fails, the result is thrown out.
3. A planted hole made the loader create a view past the end of the file, and nothing noticed. The sanitizer builds now also switch on the standard library's own checks.

**Still weak:** a damaged weight that is still a plausible number changes the answer with no error (67 of 500 single flipped bits did). Only a checksum can catch that.

## 2. The checker, and `MappedFile` again (2026-12-27)

**Goal:** make "all checks pass" worth trusting without anyone reading the code.

**I decided:** I turned down the first cycle, which had me reviewing every change. I make the high-level design decisions and don't read code.
**Claude decided:** one command, `scripts/check.py`, generates the broken versions from the code, so they aren't limited to mistakes someone thought of.

**Found by breaking the code on purpose:** on its first run, in 10 seconds, 9 of 36 broken versions passed the tests that Claude had called finished.

1. Four of them were one real hole: nothing tested a program started with standard input closed, where `open` returns descriptor 0.
2. One was a flag that had no effect, so it was removed.
3. The other four were false alarms, and the checker no longer generates that kind.

**Found by a reviewer told to fool the checker:** nine ways to get "ALL CHECKS PASS" when something was wrong. Among them: a test file left out of the build, sanitizers switched off, and slow or killed runs counted as caught bugs. All nine are fixed. `scripts/test_check.py` now plants 17 problems, including most of these, and confirms that `check.py` reacts to each one.

**Still weak:** the checker can only break code in the ways it knows, and it can't tell whether a test expects the wrong answer. That's why expected answers should come from outside our code.

## 1. `MappedFile` (2026-12-26)

**Goal:** own a read-only memory mapping of the weight file and release it on every path.

**I decided:** nothing specific to this class yet.
**Claude decided:** an empty file gives an empty span, and anything that isn't a regular file is an error.

**Found by breaking the code on purpose:**

1. The first version of the test let a defaulted move assignment through, which leaks one mapping and leaves two owners of the other.
2. The tests passed with the check for a failed `mmap` removed.
3. The tests passed with the mapping made writable.

Before the fixes, 2 of 12 broken versions passed the tests (numbers 2 and 3). Afterwards all 14 were caught, including 2 added after the review.

**Found by a reviewer that hadn't seen the reasoning:**

4. A pipe full of data was treated as an empty file, with no error. The code assumed that size 0 means empty, and the tests assumed the same thing.
5. A comment said reading past the end of a shrunk file always crashes. Up to the end of the page, it silently reads zeros.
6. A comment left out that a span also dangles when its owner is assigned a different file.
7. Only one error test checked that the message names the path.

**Changed as a result:** a test for each code or test problem, both comments corrected, and a new rule to test sizes and counts from outside the program.

**Left alone:** files in `/proc` report size 0, so they still look empty. Opening a named pipe that nobody is writing to waits forever.
