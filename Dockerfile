# The server with its model, in one image that runs on every 64-bit Intel and AMD processor.
#
#   docker build -t llm-server .
#   docker run --rm -p 127.0.0.1:8080:8080 llm-server            options such as --bits 4 go at the end

FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09 AS system

FROM system AS model
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates python3
COPY scripts/get_model.py /scripts/
RUN python3 /scripts/get_model.py --only-model

FROM system AS build
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates cmake g++ ninja-build python3
COPY --from=rust:1.101.0-slim@sha256:80ef3a39857119e38e07dec5b547e64e0834a0454a94786fd3b4addf82d18f97 /usr/local/rustup /usr/local/rustup
COPY --from=rust:1.101.0-slim@sha256:80ef3a39857119e38e07dec5b547e64e0834a0454a94786fd3b4addf82d18f97 /usr/local/cargo /usr/local/cargo
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
WORKDIR /source
COPY CMakeLists.txt .
COPY src src
# Everything but the main file is in a library, which is built twice: for processors with AVX-512 (x86-64-v4) and for
# all others. When the server starts, the system's loader takes the first one from its folder if the processor can run it.
RUN set -e; for processor in x86-64 x86-64-v4; do \
      cmake -G Ninja -B build/$processor -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-march=$processor -DLLM_IMAGE=ON; \
      cmake --build build/$processor --parallel 6; \
    done; \
    install -D -s build/x86-64/llm-server /out/bin/llm-server; \
    install -D -s build/x86-64/libllm_server.so /out/lib/libllm_server.so; \
    install -D -s build/x86-64-v4/libllm_server.so /out/lib/glibc-hwcaps/x86-64-v4/libllm_server.so

FROM system
# The model comes first, so that a new version of the program only changes the small layer after it.
COPY --from=model /models /models
COPY --from=build /out /usr/local
RUN ldconfig
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["llm-server", "/models/qwen2.5-0.5b-instruct", "--host", "0.0.0.0"]
