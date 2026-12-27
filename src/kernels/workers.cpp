#include "kernels/workers.h"

#include <stdexcept>

namespace llm {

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
  ++round_;
  round_.notify_all();
}

void Workers::ForEach(std::size_t count, const std::function<void(std::size_t, std::size_t)>& work) {
  work_ = &work;
  count_ = count;
  busy_ = static_cast<std::uint32_t>(threads_.size());
  ++round_;
  round_.notify_all();
  DoShare(0);
  for (std::uint32_t busy = busy_; busy != 0; busy = busy_) busy_.wait(busy);
}

void Workers::WaitForJobs(std::size_t index) {
  for (std::uint32_t seen = 0;; ++seen) {
    round_.wait(seen);
    if (stop_) return;
    DoShare(index);
    if (--busy_ == 0) busy_.notify_one();
  }
}

void Workers::DoShare(std::size_t index) const noexcept {
  const std::size_t first = count_ * index / size(), last = count_ * (index + 1) / size();
  if (first < last) (*work_)(first, last);
}

}  // namespace llm
