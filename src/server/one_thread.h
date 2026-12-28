#pragma once

#include <condition_variable>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <thread>
#include <type_traits>
#include <utility>

namespace llm {

// Runs jobs for other threads, one after another, on a single thread of its own. For work that leaves
// memory behind on every thread it ever ran on.
class OneThread {
 public:
  OneThread() : thread_([this](const std::stop_token& stop) { RunJobs(stop); }) {}

  // Returns what `job` returns, or throws what it throws.
  template <typename Job>
  auto Run(Job job) {
    std::packaged_task<std::invoke_result_t<Job>()> task(std::move(job));
    auto result = task.get_future();
    {
      const std::lock_guard lock(mutex_);
      jobs_.emplace([&task] { task(); });
    }
    added_.notify_one();
    return result.get();
  }

 private:
  void RunJobs(const std::stop_token& stop) {
    std::unique_lock lock(mutex_);
    while (added_.wait(lock, stop, [this] { return !jobs_.empty(); })) {
      const std::function<void()> job = std::move(jobs_.front());
      jobs_.pop();
      lock.unlock();
      job();
      lock.lock();
    }
  }

  std::mutex mutex_;
  std::condition_variable_any added_;
  std::queue<std::function<void()>> jobs_;
  std::jthread thread_;  // Last, so it ends before the rest is destroyed.
};

}  // namespace llm
