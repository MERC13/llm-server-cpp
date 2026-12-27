# Interview notes

## "How do you use AI?"

The answer has three parts: a belief, what I built because of it, and one true story from `docs/ai-log.md`.

**Draft:**

> I make the design decisions, and I don't let the AI judge its own work. In my C++ inference server, AI writes all the code. Its first plan had me reviewing every change. I turned that down, because I wanted my time to go into design, so the proof had to come from somewhere else. Now one command breaks the code in every way it can generate and fails if the tests miss any of them. The first time it ran, it took 10 seconds and found 9 broken versions that passed tests the AI had called finished. Four of them were one real hole: nobody had tested a server that starts with standard input closed.

Say why I turned the first plan down in my own words.

**The hard follow-up: "So you don't understand your own code?"** I have to be honest that I don't read it line by line. What I can explain is every design decision, what it cost, what we measured and how we know it's right. For a role that is mostly C++, expect to be asked to go through some of the code anyway.

**Other follow-ups to be ready for:**

- When did you overrule the AI, and were you right?
- How could your checks still be fooled? (I had a second AI try. It found nine ways to get "ALL CHECKS PASS" when something was wrong. All nine are fixed, and a test now tries to fool the checker whenever it changes. What's left: a test that expects the wrong answer, so the expected answers come from outside, such as Hugging Face.)
- When did AI slow you down?
- Which parts of this project are yours?

## Weak spots

None recorded yet. Milestone 1's questions go here.
