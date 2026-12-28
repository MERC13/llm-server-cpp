#include "server/scheduler.h"

#include <malloc.h>

#include <algorithm>
#include <chrono>
#include <utility>

namespace llm {
namespace {

// How long someone can be gone before a request that gets no tokens notices.
constexpr std::chrono::milliseconds kPatience{50};
const char* const kBrokenOff = "the answer was broken off";

}  // namespace

std::optional<int> Answer::Next(const std::function<bool()>& wanted) {
  std::unique_lock lock(mutex_);
  do {
    if (!wanted()) throw std::runtime_error("nobody wants the answer any more");
  } while (!changed_.wait_for(lock, kPatience, [this] { return ended_ || !tokens_.empty(); }));
  if (!tokens_.empty()) {
    const int token = tokens_.front();
    tokens_.pop();
    return token;
  }
  if (!problem_.empty()) throw std::runtime_error(problem_);
  return std::nullopt;
}

void Answer::Add(int token, bool is_last) {
  {
    const std::lock_guard lock(mutex_);
    tokens_.push(token);
    ended_ = is_last;
  }
  changed_.notify_one();
}

void Answer::Fail(const std::string& problem) {
  {
    const std::lock_guard lock(mutex_);
    problem_ = problem;
    ended_ = true;
  }
  changed_.notify_one();
}

Scheduler::Scheduler(const Model& model, const Compute& compute, const SchedulerLimits& limits)
    : model_(model),
      compute_(compute),
      limits_{limits.running, limits.waiting, std::max(limits.tokens, model.config().max_tokens)},
      thread_([this](const std::stop_token& stop) { Run(stop); }) {}

std::shared_ptr<Answer> Scheduler::Start(std::vector<int> prompt, std::size_t count, std::function<bool(int)> is_end) {
  CheckLength(model_.config(), prompt.size(), count);
  auto answer = std::make_shared<Answer>();
  const std::size_t needs = prompt.size() + count;
  {
    const std::lock_guard lock(mutex_);
    if (thread_.get_stop_token().stop_requested()) throw std::runtime_error(kBrokenOff);
    if (waiting_.size() + running_.size() >= limits_.waiting + limits_.running) {
      throw Busy("the server is busy, try again later");
    }
    waiting_.push_back({.answer = answer, .tokens = std::move(prompt), .left = count, .is_end = std::move(is_end), .needs = needs});
  }
  added_.notify_one();
  return answer;
}

void Scheduler::Stop() { thread_.request_stop(); }

void Scheduler::Run(const std::stop_token& stop) {
  const auto fail = [](const std::list<Job>& jobs, const std::string& problem) {
    for (const Job& job : jobs) {
      if (const auto answer = job.answer.lock()) answer->Fail(problem);
    }
  };
  while (Admit(stop)) {
    try {
      Pass();
    } catch (const std::exception& problem) {
      std::list<Job> failed;
      {
        const std::lock_guard lock(mutex_);
        failed.swap(running_);
      }
      fail(failed, problem.what());
    }
  }
  const std::lock_guard lock(mutex_);
  fail(running_, kBrokenOff);
  fail(waiting_, kBrokenOff);
}

// Waits until there is work, and decides who takes part in the next pass. Returns false if there won't
// be one.
bool Scheduler::Admit(const std::stop_token& stop) {
  std::unique_lock lock(mutex_);
  added_.wait(lock, stop, [this] { return !waiting_.empty() || !running_.empty(); });
  if (stop.stop_requested()) return false;
  std::size_t needs = 0;
  for (std::list<Job>* jobs : {&waiting_, &running_}) {
    std::erase_if(*jobs, [](const Job& job) { return job.answer.expired(); });
  }
  for (const Job& job : running_) needs += job.needs;
  while (!waiting_.empty() && running_.size() < limits_.running) {
    needs += waiting_.front().needs;
    if (needs > limits_.tokens) break;
    running_.splice(running_.end(), waiting_, waiting_.begin());
  }
  return true;
}

void Scheduler::Pass() {
  std::vector<Piece> pieces;
  std::vector<std::list<Job>::iterator> finished_reading;
  const auto add = [&](std::list<Job>::iterator job, std::size_t count) {
    if (!job->cache) job->cache.emplace(model_.config(), job->needs);
    pieces.push_back({.tokens = std::span(job->tokens).subspan(job->read, count), .cache = &*job->cache});
    job->read += count;
    pieces.back().wants_scores = job->unread() == 0;
    if (job->unread() == 0) finished_reading.push_back(job);
  };
  // First the answers, which have one new token each. New prompts share what is left of the block.
  std::vector<std::list<Job>::iterator> prompts;
  for (auto job = running_.begin(); job != running_.end(); ++job) {
    if (job->unread() == 1) {
      add(job, 1);
    } else {
      prompts.push_back(job);
    }
  }
  std::size_t room = std::max(compute_.block, pieces.size() + 1) - pieces.size();
  for (const auto job : prompts) {
    const std::size_t count = std::min(job->unread(), room);
    if (count == 0) break;
    add(job, count);
    room -= count;
  }
  if (pieces.empty()) return;

  const std::vector<float> scores = model_.Forward(pieces, compute_);
  const std::size_t each = model_.config().vocab_size;
  bool any_ended = false;
  for (std::size_t n = 0; n < finished_reading.size(); ++n) {
    const auto job = finished_reading[n];
    const int token = Likeliest(std::span(scores).subspan(n * each, each));
    const bool is_last = job->is_end(token) || job->left == 1;
    const std::shared_ptr<Answer> answer = job->answer.lock();
    if (is_last) {
      // Before anyone hears of it, so that a client that comes back at once finds the place free.
      const std::lock_guard lock(mutex_);
      running_.erase(job);
    } else {
      --job->left;
      job->tokens.assign(1, token);
      job->read = 0;
    }
    if (answer) answer->Add(token, is_last);
    any_ended |= is_last;
  }
  // Otherwise the C library keeps the memory of the finished answers for itself.
  if (any_ended) malloc_trim(0);
}

}  // namespace llm
