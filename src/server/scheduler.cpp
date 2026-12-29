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

std::size_t BlocksFor(std::size_t tokens) { return (tokens + KvBlock::kTokens - 1) / KvBlock::kTokens; }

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

std::size_t Answer::known() {
  return state_.Use([](const State& state) { return state.known; });
}

void Answer::Add(int token, bool is_last, std::size_t known) {
  state_.Use([&](State& state) {
    state.tokens.push(token);
    state.known = known;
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
      limits_(limits),
      blocks_(BlocksFor(std::max(limits.tokens, std::min(limits.each, model.config().max_tokens)))),
      thread_([this](const std::stop_token& stop) { Run(stop); }) {}

std::shared_ptr<Answer> Scheduler::Start(std::vector<int> prompt, std::size_t count, std::function<bool(int)> is_end) {
  CheckLength(model_.config(), prompt.size(), count);
  const std::size_t length = prompt.size() + count;
  if (length > limits_.each) {
    throw std::invalid_argument("one request can use " + std::to_string(limits_.each) + " tokens, but the prompt has " +
                                std::to_string(prompt.size()) + " and the answer may have " + std::to_string(count));
  }
  auto answer = std::make_shared<Answer>();
  waiting_.Use([&](Jobs& waiting) {
    // With the lock held, so that a request can't arrive after the last look at who is waiting.
    if (thread_.get_stop_token().stop_requested()) throw std::runtime_error(kBrokenOff);
    waiting.push_back({.answer = answer,
                       .tokens = std::move(prompt),
                       .left = count,
                       .is_end = std::move(is_end),
                       .needs = BlocksFor(length),
                       .cache = KvCache(model_.config(), length)});
  });
  return answer;
}

void Scheduler::Stop() { thread_.request_stop(); }

void Scheduler::Run(const std::stop_token& stop) {
  const auto fail = [](const Jobs& jobs, const std::string& problem) {
    for (const Job& job : jobs) {
      if (const auto answer = job.answer.lock()) answer->Fail(problem);
    }
  };
  for (;;) {
    if (running_.empty()) waiting_.Wait(stop, [](const Jobs& waiting) { return !waiting.empty(); });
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
  waiting_.Use([&](const Jobs& waiting) { fail(waiting, kBrokenOff); });
}

// Decides who takes part in the next pass.
void Scheduler::Admit() {
  const auto unwanted = [](const Job& job) { return job.answer.expired(); };
  std::erase_if(running_, unwanted);
  waiting_.Use([&](Jobs& waiting) {
    std::erase_if(waiting, unwanted);
    while (!waiting.empty() && running_.size() < limits_.running) {
      Job& next = waiting.front();
      store_.Continue(next.tokens, next.cache);
      if (!HasMemoryFor(next)) {
        next.cache.Clear();  // Those that run may need this memory.
        break;
      }
      running_.splice(running_.end(), waiting, waiting.begin());
    }
  });
}

// Whether this request and those that run can all get the blocks they may still need.
bool Scheduler::HasMemoryFor(const Job& next) const {
  // Full blocks are in the store, which counts those that several requests share only once.
  const auto missing = [&](const Job& job) {
    return job.needs - (limits_.sharing ? job.cache.length() / KvBlock::kTokens : 0);
  };
  std::size_t needs = store_.in_use() + missing(next);
  for (const Job& job : running_) needs += missing(job);
  return needs <= blocks_;
}

auto Scheduler::ReaderFor(Jobs::iterator job) -> Jobs::iterator {
  const std::size_t end = (job->cache.length() / KvBlock::kTokens + 1) * KvBlock::kTokens;  // Of its next block.
  // It has to read the last token itself, and the rest of a block that it has started.
  if (!limits_.sharing || job->cache.length() % KvBlock::kTokens != 0 || end >= job->tokens.size()) return job;
  std::vector<Jobs::iterator> same;
  for (auto other = running_.begin(); other != running_.end(); ++other) {
    if (other->tokens.size() >= end &&
        std::ranges::equal(std::span(other->tokens).first(end), std::span(job->tokens).first(end))) {
      same.push_back(other);
    }
  }
  // Whoever has read the most of it, or the first of them if they are equally far. Nobody has read all of it, because
  // then this request would have it too.
  return *std::ranges::max_element(same, {}, [](const auto other) { return other->cache.length(); });
}

void Scheduler::Pass() {
  std::vector<Piece> pieces;
  std::vector<Jobs::iterator> taking_part;
  std::size_t outside = 0;  // Blocks that aren't in the store: those that aren't full yet and those this pass adds.
  const auto add = [&](Jobs::iterator job, std::size_t count) {
    outside += BlocksFor(job->cache.length() + count) - job->cache.blocks().size();
    pieces.push_back({.tokens = std::span(job->tokens).subspan(job->cache.length(), count),
                      .cache = &job->cache,
                      .wants_scores = count == job->unread()});
    job->read += count;
    taking_part.push_back(job);
  };
  // First the answers, which have one new token each. New prompts share the room that is left.
  std::vector<Jobs::iterator> prompts;
  for (auto job = running_.begin(); job != running_.end(); ++job) {
    store_.Continue(job->tokens, job->cache);  // Others may have read some of its text in the last pass.
    outside += job->cache.blocks().size() - job->cache.length() / KvBlock::kTokens;
    if (job->unread() == 1) {
      add(job, 1);
    } else {
      prompts.push_back(job);
    }
  }
  // If someone reads the last token of a block in this pass, those that need the block wait for the next one.
  std::erase_if(prompts, [&](const auto job) { return ReaderFor(job)->unread() == 1; });
  // Prompts that continue with the same text leave it to one of them, which takes their turns.
  std::vector<Jobs::iterator> readers;
  for (const auto job : prompts) {
    const auto reader = ReaderFor(job);
    if (std::ranges::find(readers, reader) == readers.end()) readers.push_back(reader);
  }
  std::size_t room = std::max(compute_.block, pieces.size() + 2) - pieces.size();
  // Half of the room is for the prompt with the least left to read, so that a short question hardly has to
  // wait for a long prompt. The rest is used in the order they arrived, so that none waits forever.
  if (!readers.empty()) {
    const auto shortest = *std::ranges::min_element(prompts, {}, [](const auto job) { return job->unread(); });
    const auto first = std::ranges::find(readers, ReaderFor(shortest));
    if (first != readers.begin()) {
      const std::size_t count = std::min((*first)->unread(), room / 2);
      add(*first, count);
      room -= count;
      readers.erase(first);
    }
  }
  for (const auto job : readers) {
    const std::size_t count = std::min(job->unread(), room);
    if (count == 0) break;
    add(job, count);
    room -= count;
  }
  if (pieces.empty()) return;

  // Forget old text, but only as much as this pass needs the memory for.
  store_.ShrinkTo(blocks_ - outside);
  model_.Forward(pieces, compute_, scores_);
  std::span<const float> scores = scores_;
  for (const auto job : taking_part) {
    if (limits_.sharing) store_.Keep(job->tokens, job->cache);
    if (job->unread() != 0) continue;
    const int token = Likeliest(scores.first(model_.config().vocab_size));
    scores = scores.subspan(model_.config().vocab_size);
    const bool is_last = job->is_end(token) || job->left == 1;
    const std::shared_ptr<Answer> answer = job->answer.lock();
    const std::size_t known = job->tokens.size() - job->read;
    if (is_last) {
      running_.erase(job);
    } else {
      --job->left;
      job->tokens.push_back(token);
    }
    if (answer) answer->Add(token, is_last, known);
  }
}

}  // namespace llm
