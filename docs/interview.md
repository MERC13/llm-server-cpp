# Interview notes

## "How do you use AI?"

The answer has four parts: a belief, what I do because of it, one real story, and what I still don't trust AI with. The story makes it mine, so it has to come from `docs/ai-log.md` and have happened.

**Draft, from the first change:**

> I assume AI-written code and AI-written tests share the same blind spots, so passing tests aren't enough for me. In my C++ inference server, AI writes the code, and every change has to survive an attack before I review it. The first component maps the weight file into memory, and all its tests passed. But the code assumed a file of size zero is empty, and so did the tests. A pipe full of data also reports size zero, so it would have loaded nothing, with no error. A second agent that hadn't seen the first one's reasoning found that. We also broke the code on purpose in 12 ways, and 2 of them got past the tests. I log which step catches each mistake, so I know where to spend my own review time.

**What it still needs:** a mistake that I caught, or a time I overruled the AI and was right or wrong. Replace the story when I have one.

**Follow-ups to be ready for:**

- What did the AI get wrong that you caught yourself?
- What don't you let it do?
- How do you know you understand code you didn't write?
- When did it slow you down?
- Which parts of this project are yours?

## Weak spots

None recorded yet. Milestone 1's questions go here.
