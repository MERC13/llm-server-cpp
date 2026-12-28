#pragma once

#include <memory>
#include <string>

#include "model/model.h"
#include "server/scheduler.h"
#include "server/tokenizer.h"

namespace llm {

// Answers chats over HTTP in OpenAI's format, several at the same time. More of them wait for their turn,
// and the rest are told right away that the server is busy.
//   POST /v1/chat/completions   the answer, all at once or streamed
//   POST /tokenize              {"content": text} gives {"tokens": [...]}, as in llama.cpp's server
//   GET  /v1/models, /health
class Server {
 public:
  struct Limits {
    SchedulerLimits scheduler = {};
    std::size_t waiting = 64;  // Requests, besides the ones that run.
  };

  // The model, tokenizer and workers must outlive the server, and nothing else may use the workers.
  // Throws std::runtime_error if the tokenizer doesn't belong to the model.
  Server(std::string name, const Model& model, const Tokenizer& tokenizer, const Compute& compute,
         const Limits& limits);
  ~Server();  // Stops it.

  // Starts answering in the background and returns the port. Port 0 picks a free one. Throws
  // std::runtime_error if it can't listen there. Can only be called once, even if it fails.
  int Start(const std::string& host, int port);
  // Breaks off the answers in progress and accepts no more requests. Returns when all work has ended and the
  // port is free.
  void Stop();

 private:
  class Implementation;  // Keeps the large HTTP library out of this file.
  std::unique_ptr<Implementation> implementation_;
};

}  // namespace llm
