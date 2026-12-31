#include "server/program.h"

#include <malloc.h>
#include <pthread.h>

#include <csignal>
#include <filesystem>
#include <ostream>
#include <stdexcept>
#include <string>

#include "model/mapped_file.h"
#include "options.h"
#include "server/server.h"

namespace llm {
namespace {

// Holds back the signals that ask the program to end, also for every thread started from here on, so
// that Wait can receive them.
class EndSignals {
 public:
  EndSignals() {
    sigaddset(&signals_, SIGINT);
    sigaddset(&signals_, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &signals_, &before_);
  }
  ~EndSignals() { pthread_sigmask(SIG_SETMASK, &before_, nullptr); }
  EndSignals(const EndSignals&) = delete;
  EndSignals& operator=(const EndSignals&) = delete;

  // Afterwards, another signal ends the program at once, in case something keeps it from stopping.
  void Wait() const {
    int signal{};
    sigwait(&signals_, &signal);
    pthread_sigmask(SIG_SETMASK, &before_, nullptr);
  }

 private:
  sigset_t signals_{}, before_{};  // Both start out empty.
};

void Run(std::span<const char* const> arguments, std::ostream& out) {
  // The full path always ends in the folder's name, whatever way it was written.
  const std::filesystem::path folder = std::filesystem::canonical(arguments[1]);
  std::string host = "127.0.0.1";  // Only this computer can connect.
  std::size_t port = 8080;
  ComputeOptions options;
  Server::Limits limits;
  for (std::size_t i = 2; i < arguments.size(); ++i) {
    const std::string name = arguments[i];
    const auto value = [&] { return OptionValue(arguments, i); };
    if (name == "--host") {
      host = value();
    } else if (name == "--port") {
      port = ParseBetween(value(), 0, 65535);
    } else if (name == "--sharing") {
      const std::string choice = value();
      if (choice != "on" && choice != "off") throw std::invalid_argument("--sharing is either on or off, not " + choice);
      limits.scheduler.sharing = choice == "on";
    } else if (!ParseComputeOption(name, value, options)) {
      throw std::invalid_argument("there is no option called '" + name + "'");
    }
  }

  // Without fixed limits, the C library keeps more and more freed memory for itself: 500 MB after 200 clients
  // sent 1 MB each. By default it also keeps some for almost every thread, which adds up to 50 MB. The first limit
  // has to be less than the 192 KiB of a KvBlock with 16 bits. Otherwise the blocks leave holes between them when
  // they are freed, and a full cache takes over 100 MB more.
  for (const auto& [option, value] : {std::pair(M_MMAP_THRESHOLD, 128 * 1024), {M_TRIM_THRESHOLD, 256 * 1024}, {M_ARENA_MAX, 1}}) {
    mallopt(option, value);  // NOLINT(concurrency-mt-unsafe): no other thread has started yet.
  }
  const EndSignals end;
  const MappedFile file(folder / "tokenizer.json");
  const Tokenizer tokenizer({reinterpret_cast<const char*>(file.bytes().data()), file.bytes().size()});
  const Model model = Model::Load(folder, options.bits);
  Workers workers(options.threads);
  Server server(folder.filename().string(), model, tokenizer,
                {.workers = workers, .kernel = options.kernel, .block = options.block}, limits);
  const int bound = server.Start(host, static_cast<int>(port));
  out << "listening on http://" << host << ":" << bound << "\n" << std::flush;
  end.Wait();
}

}  // namespace

int RunServer(std::span<const char* const> arguments, std::ostream& out, std::ostream& error) {
  if (arguments.size() < 2) {
    error << "usage: llm-server <model folder> [--host <address>] [--port <number>] [--threads <number>]\n"
             "                  [--kernel scalar|avx512] [--block <tokens>] [--bits 4|8|32] [--sharing on|off]\n"
             "Without --host, only this computer can connect. The usual port is 8080.\n";
    return 2;
  }
  try {
    Run(arguments, out);
    return 0;
  } catch (const std::exception& problem) {
    error << "error: " << problem.what() << "\n";
    return 1;
  }
}

}  // namespace llm
