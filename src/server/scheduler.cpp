#include "server/scheduler.h"

#include <algorithm>
#include <chrono>
#include <utility>

namespace llm {
namespace {

using namespace std::chrono_literals;

// How long someone can be gone before a request that gets no tokens notices.
constexpr std::chrono::milliseconds kPatience = 50ms;
const char* const kBrokenOff = "the answer was broken off";

}  // namespace

std::optional<int> Answer::Next(const std::function<bool()>& wanted) {
  do {
    if (!wanted()) throw std::runtime_error("nobody wants the answer any more");
  } while (!state_.WaitFor(kPatience, [](const State& state) { return state.ended || !state.tokens.empty(); }));
  return state_.Use([](State& state) -> std::optional<int> {
    if (!state.tokens.empty()) {
      const int token = state.tokens.front();
      state.tokens.pop();
      return token;
    }
    if (!state.problem.empty()) throw std::runtime_error(state.problem);
    return std::nullopt;
  });
}

void Answer::Add(int token, bool is_last) {
  state_.Use([&](State& state) {
    state.tokens.push(token);
    state.ended = is_last;
  });
}

void Answer::Fail(const std::string& problem) {
  state_.Use([&](State& state) {
    state.problem = problem;
    state.ended = true;
  });
}

Scheduler::Scheduler(const Model& model, const Compute& compute, const SchedulerLimits& limits)
    : model_(model),
      compute_(compute),
      limits_{limits.running, std::max(limits.tokens, model.config().max_tokens)},
      thread_([this](const std::stop_token& stop) { Run(stop); }) {}

std::shared_ptr<Answer> Scheduler::Start(std::vector<int> prompt, std::size_t count, std::function<bool(int)> is_end) {
  CheckLength(model_.config(), prompt.size(), count);
  auto answer = std::make_shared<Answer>();
  const std::size_t needs = prompt.size() + count;
  waiting_.Use([&](std::list<Job>& waiting) {
    // With the lock held, so that a request can't arrive after the last look at who is waiting.
    if (thread_.get_stop_token().stop_requested()) throw std::runtime_error(kBrokenOff);
    waiting.push_back(
        {.answer = answer, .tokens = std::move(prompt), .left = count, .is_end = std::move(is_end), .needs = needs});
  });
  return answer;
}

void Scheduler::Stop() { thread_.request_stop(); }

void Scheduler::Run(const std::stop_token& stop) {
  const auto fail = [](const std::list<Job>& jobs, const std::string& problem) {
    for (const Job& job : jobs) {
      if (const auto answer = job.answer.lock()) answer->Fail(problem);
    }
  };
  for (;;) {
    if (running_.empty()) waiting_.Wait(stop, [](const std::list<Job>& waiting) { return !waiting.empty(); });
    if (stop.stop_requested()) break;
    Admit();
    try {
      Pass();
    } catch (const std::exception& problem) {
      fail(running_, problem.what());
      running_.clear();
    }
  }
  fail(running_, kBrokenOff);
  waiting_.Use([&](const std::list<Job>& waiting) { fail(waiting, kBrokenOff); });
}

// Decides who takes part in the next pass.
void Scheduler::Admit() {
  const auto unwanted = [](const Job& job) { return job.answer.expired(); };
  std::erase_if(running_, unwanted);
  std::size_t needs = 0;
  for (const Job& job : running_) needs += job.needs;
  waiting_.Use([&](std::list<Job>& waiting) {
    std::erase_if(waiting, unwanted);
    while (!waiting.empty() && running_.size() < limits_.running) {
      needs += waiting.front().needs;
      if (needs > limits_.tokens) break;
      running_.splice(running_.end(), waiting, waiting.begin());
    }
  });
}

void Scheduler::Pass() {
  std::vector<Piece> pieces;
  std::vector<std::list<Job>::iterator> finished_reading;
  const auto add = [&](std::list<Job>::iterator job, std::size_t count) {
    if (!job->cache) job->cache.emplace(model_.config(), job->needs);
    const std::span<const int> tokens = std::span(job->tokens).subspan(job->read, count);
    job->read += count;
    const bool finished = job->unread() == 0;
    pieces.push_back({.tokens = tokens, .cache = &*job->cache, .wants_scores = finished});
    if (finished) finished_reading.push_back(job);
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
  std::size_t room = std::max(compute_.block, pieces.size() + 2) - pieces.size();
  // Half of the room is for the prompt with the least left to read, so that a short question hardly has to
  // wait for a long prompt. The rest is used in the order they arrived, so that none waits forever.
  const auto shortest = std::ranges::min_element(prompts, {}, [](const auto job) { return job->unread(); });
  if (shortest != prompts.begin()) {
    const std::size_t count = std::min((*shortest)->unread(), room / 2);
    add(*shortest, count);
    room -= count;
    prompts.erase(shortest);
  }
  for (const auto job : prompts) {
    const std::size_t count = std::min(job->unread(), room);
    if (count == 0) break;
    add(job, count);
    room -= count;
  }
  if (pieces.empty()) return;

  model_.Forward(pieces, compute_, scores_);
  const std::size_t each = model_.config().vocab_size;
  for (std::size_t n = 0; n < finished_reading.size(); ++n) {
    const auto job = finished_reading[n];
    const int token = Likeliest(std::span(scores_).subspan(n * each, each));
    const bool is_last = job->is_end(token) || job->left == 1;
    const std::shared_ptr<Answer> answer = job->answer.lock();
    if (is_last) {
      running_.erase(job);
    } else {
      --job->left;
      job->tokens.assign(1, token);
      job->read = 0;
    }
    if (answer) answer->Add(token, is_last);
  }
}

}  // namespace llm
