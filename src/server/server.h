#pragma once

#include <memory>
#include <string>

#include "model/model.h"
#include "server/tokenizer.h"

namespace llm {

// Answers chats over HTTP in OpenAI's format, one at a time. Others wait for their turn.
//   POST /v1/chat/completions   the answer, all at once or streamed
//   POST /tokenize              {"content": text} gives {"tokens": [...]}, as in llama.cpp's server
//   GET  /v1/models, /health
class Server {
 public:
  // The model, tokenizer and workers must outlive the server, and nothing else may use the workers.
  // Throws std::runtime_error if the tokenizer doesn't belong to the model.
  Server(std::string name, const Model& model, const Tokenizer& tokenizer, const Compute& compute);
  ~Server();  // Stops it.

  // Starts answering in the background and returns the port. Port 0 picks a free one. Throws
  // std::runtime_error if it can't listen there. Can only be called once, even if it fails.
  int Start(const std::string& host, int port);
  // Breaks off the answers in progress and returns when all threads have ended.
  void Stop();

 private:
  class Implementation;  // Keeps the large HTTP library out of this file.
  std::unique_ptr<Implementation> implementation_;
};

}  // namespace llm
