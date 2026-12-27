#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace llm {

// Threads that wait between jobs, because starting new ones for every step of the model would take
// longer than many of the steps. Only one thread at a time may call ForEach.
class Workers {
 public:
  // The calling thread works too, so this starts one thread fewer.
  explicit Workers(std::size_t threads);
  ~Workers();
  Workers(const Workers&) = delete;
  Workers& operator=(const Workers&) = delete;

  std::size_t size() const { return threads_.size() + 1; }

  // Splits the items 0 to count - 1 evenly and calls work(first, last) once on each thread, where
  // `last` is one past the end. With few items, some threads get none and first == last. Returns when
  // all are done. If `work` throws, the program ends.
  void ForEach(std::size_t count, const std::function<void(std::size_t, std::size_t)>& work);

 private:
  Workers() = default;
  void WakeThreads();
  void WaitForJobs(std::size_t index);
  void DoShare(std::size_t index) const noexcept;

  // The caller writes these before it raises round_, and the threads read them after they see it rise.
  const std::function<void(std::size_t, std::size_t)>* work_ = nullptr;
  std::size_t count_{};
  bool stop_ = false;

  std::atomic<std::uint32_t> round_{0};
  std::atomic<std::uint32_t> busy_{};
  std::vector<std::jthread> threads_;  // Last, so the threads end before the rest is destroyed.
};

}  // namespace llm
