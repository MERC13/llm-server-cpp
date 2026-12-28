#include "kernels/workers.h"

#include <chrono>
#include <stdexcept>
#include <thread>

namespace llm {
namespace {

// Keeps looking for a millisecond before it sleeps. The model takes about 170 steps per token, and
// waking up for each one took as long as the math.
void WaitForChange(const std::atomic<std::uint32_t>& value, std::uint32_t old) {
  const auto start = std::chrono::steady_clock::now();
  while (value == old) {
    const auto waited = std::chrono::steady_clock::now() - start;
    if (std::chrono::floor<std::chrono::milliseconds>(waited).count() != 0) return value.wait(old);
    std::this_thread::yield();  // To a thread that has work, if there are more threads than cores.
  }
}

}  // namespace

// Calling the other constructor first means that the destructor runs, and stops the threads that
// did start, if the system refuses to start one.
Workers::Workers(std::size_t threads) : Workers() {
  if (threads == 0) throw std::invalid_argument("at least one thread is needed");
  for (std::size_t index = 1; index < threads; ++index) {
    threads_.emplace_back([this, index] { WaitForJobs(index); });
  }
}

Workers::~Workers() {
  stop_ = true;
  WakeThreads();
}

void Workers::ForEach(std::size_t count, const std::function<void(std::size_t, std::size_t)>& work) {
  work_ = &work;
  count_ = count;
  busy_ = static_cast<std::uint32_t>(threads_.size());
  WakeThreads();
  DoShare(0);
  for (std::uint32_t busy = busy_; busy != 0; busy = busy_) WaitForChange(busy_, busy);
}

void Workers::WakeThreads() {
  ++round_;
  round_.notify_all();
}

void Workers::WaitForJobs(std::size_t index) {
  for (std::uint32_t seen = 0;; ++seen) {
    WaitForChange(round_, seen);
    if (stop_) return;
    DoShare(index);
    if (--busy_ == 0) busy_.notify_one();
  }
}

void Workers::DoShare(std::size_t index) const noexcept {
  (*work_)(count_ * index / size(), count_ * (index + 1) / size());
}

}  // namespace llm
