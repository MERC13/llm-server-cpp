#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

#include "model/model.h"

namespace llm {

// Thrown when there is no place left, not even to wait.
struct Busy : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// The tokens of one answer, on their way from the scheduler to whoever asked for it. The scheduler
// never waits for them to be taken.
class Answer {
 public:
  // Waits for the next token. Returns nothing after the last one, and throws std::runtime_error if the
  // answer can't be finished or if `wanted`, which it asks from time to time, says no.
  std::optional<int> Next(const std::function<bool()>& wanted);

 private:
  friend class Scheduler;
  void Add(int token, bool is_last);
  void Fail(const std::string& problem);

  std::mutex mutex_;
  std::condition_variable changed_;
  std::queue<int> tokens_;
  bool ended_ = false;
  std::string problem_;  // Why it ended, if that was too early.
};

struct SchedulerLimits {
  std::size_t running = 16, waiting = 64;  // Requests.
  // How many tokens fit in the memory for all running requests together. The default is enough for 16
  // prompts of 1,030 tokens with answers of 1,024. It's never less than the model's whole context,
  // because one request may need that.
  std::size_t tokens = 33000;
};

// Answers several requests at the same time. Each pass through the model adds a token to every answer
// that has started and reads a part of the next new prompt, so nobody has to stop for a newcomer.
//
// Requests start in the order they arrive, as soon as there is memory for their whole answer, so none
// can run out of it halfway.
class Scheduler {
 public:
  // The model and workers must outlive the scheduler, and nothing else may use the workers.
  Scheduler(const Model& model, const Compute& compute, const SchedulerLimits& limits);

  // Continues the prompt by up to `count` tokens, ending with one that `is_end` says yes to. It's called
  // on the scheduler's thread. Letting go of the answer ends the work on it. Throws Busy if there is no
  // place left and std::invalid_argument if the model can't handle the length.
  std::shared_ptr<Answer> Start(std::vector<int> prompt, std::size_t count, std::function<bool(int)> is_end);

  // Breaks off all answers after the current pass. Nothing can be started any more.
  void Stop();

 private:
  struct Job {
    std::weak_ptr<Answer> answer;  // Empty once nobody wants it.
    std::vector<int> tokens;       // The prompt, and later the newest token.
    std::size_t left;              // How many more tokens to generate.
    std::function<bool(int)> is_end;
    std::size_t needs;             // Memory, in tokens.
    std::size_t read = 0;          // How many of `tokens` the model has seen.
    std::optional<KvCache> cache = {};

    std::size_t unread() const { return tokens.size() - read; }
  };

  void Run(const std::stop_token& stop);
  bool Admit(const std::stop_token& stop);
  void Pass();

  const Model& model_;
  const Compute compute_;
  const SchedulerLimits limits_;

  // Guards both lists. Only the scheduler's own thread changes `running_`, so it can read that without.
  std::mutex mutex_;
  std::list<Job> waiting_, running_;  // In the order they arrived.
  std::condition_variable_any added_;
  std::jthread thread_;  // Last, so it ends before the rest is destroyed.
};

}  // namespace llm
