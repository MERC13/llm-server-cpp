#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <stop_token>

namespace llm {

// A value that several threads use. The only ways to reach it take the lock, so nobody can forget that.
template <typename T>
class Shared {
 public:
  // Calls use(value) and returns what it returns. Afterwards, everyone who waits takes another look.
  template <typename Function>
  auto Use(Function use) {
    const std::lock_guard lock(mutex_);
    changed_.notify_all();  // They need the lock to look, so they can't do it too early.
    return use(value_);
  }

  // Waits until ready(value) is true, but not longer than this. Returns whether it is.
  template <typename Condition>
  bool WaitFor(std::chrono::milliseconds time, Condition ready) {
    std::unique_lock lock(mutex_);
    return changed_.wait_for(lock, time, [&] { return ready(value_); });
  }

  // Waits until ready(value) is true or someone asks to stop.
  template <typename Condition>
  void Wait(const std::stop_token& stop, Condition ready) {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, stop, [&] { return ready(value_); });
  }

 private:
  std::mutex mutex_;
  std::condition_variable_any changed_;
  T value_{};
};

}  // namespace llm
