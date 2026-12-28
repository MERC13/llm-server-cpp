#pragma once

#include <cstddef>
#include <functional>
#include <list>
#include <memory>
#include <optional>
#include <queue>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

#include "model/block_store.h"
#include "model/model.h"
#include "server/shared.h"

namespace llm {

// The tokens of one answer, on their way from the scheduler to whoever asked for it. The scheduler
// never waits for them to be taken.
class Answer {
 public:
  // Waits for the next token. Returns nothing after the last one, and throws std::runtime_error if the
  // answer can't be finished or if `wanted`, which it asks from time to time, says no.
  std::optional<int> Next(const std::function<bool()>& wanted);

  // How many tokens of the prompt were already in memory. Known as soon as there is a token.
  std::size_t known();

 private:
  friend class Scheduler;
  struct State {
    std::queue<int> tokens;
    std::size_t known = 0;
    bool ended = false;
    std::string problem;  // Why it ended, if that was too early.
  };
  void Add(int token, bool is_last, std::size_t known);
  void Fail(const std::string& problem);

  Shared<State> state_;
};

struct SchedulerLimits {
  std::size_t running = 16;  // Requests. The others wait.
  // How many tokens fit in the memory for all requests together. The default is enough for 16 prompts of up to
  // 1,040 tokens with answers of 1,024, even if they have no text in common. It's never less than one request
  // may need.
  std::size_t tokens = 33024;
  // The most that one request may need, for its prompt and its answer. A quarter, so that four always fit.
  std::size_t each = 8256;
  // Whether requests that start with the same text share the memory for it, and the work of reading it.
  bool sharing = true;
};

// Answers several requests at the same time. Each pass through the model adds a token to every answer
// that has started and reads a part of the new prompts, so nobody has to stop for a newcomer.
//
// Requests start in the order they arrive, as soon as there is memory for their whole answer, so none
// can run out of it halfway. Text that no request uses any more stays until that memory is really filled.
class Scheduler {
 public:
  // The model and workers must outlive the scheduler, and nothing else may use the workers.
  Scheduler(const Model& model, const Compute& compute, const SchedulerLimits& limits);

  // Continues the prompt by up to `count` tokens, ending with one that `is_end` says yes to. It's called
  // on the scheduler's thread. Letting go of the answer ends the work on it. Throws std::invalid_argument
  // if the model can't handle the length or one request may not be that long.
  std::shared_ptr<Answer> Start(std::vector<int> prompt, std::size_t count, std::function<bool(int)> is_end);

  // Breaks off all answers after the current pass. Nothing can be started any more.
  void Stop();

 private:
  struct Job {
    std::weak_ptr<Answer> answer;  // Empty once nobody wants it.
    std::vector<int> tokens;       // The prompt and the answer so far.
    std::size_t left;              // How many more tokens to generate.
    std::function<bool(int)> is_end;
    std::size_t needs;             // Memory, in blocks.
    KvCache cache;                 // Of the tokens that the model has read,
    std::size_t read = 0;          // and how many of them it read for this request.

    std::size_t unread() const { return tokens.size() - cache.length(); }
  };
  using Jobs = std::list<Job>;

  void Run(const std::stop_token& stop);
  void Admit();
  bool HasMemoryFor(const Job& next) const;
  void Pass();
  // Returns whichever of these prompts reads the next block of this one's text for all that need it.
  Jobs::iterator ReaderFor(Jobs::iterator job, std::span<const Jobs::iterator> prompts) const;

  const Model& model_;
  const Compute compute_;
  const SchedulerLimits limits_;
  const std::size_t blocks_;  // How many fit in the memory for all requests together.
  Shared<Jobs> waiting_;  // In the order they arrived, and so are the next.
  Jobs running_;          // Only the scheduler's own thread uses these three.
  BlockStore store_;
  std::vector<float> scores_;
  std::jthread thread_;  // Last, so it ends before the rest is destroyed.
};

}  // namespace llm
