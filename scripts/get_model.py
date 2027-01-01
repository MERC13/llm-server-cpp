#!/usr/bin/env python3
"""Download the model, and the text that its quality is measured on, and check them against known checksums.

  scripts/get_model.py            downloads what is missing
  scripts/get_model.py --verify   also checks the files that are already there
  scripts/get_model.py --only-model   leaves out the text

A file only gets its real name after its checksum matched, so the server can trust the name and
start without reading 1 GB again. Damage that happens later is only found by --verify.
"""

import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / "models/qwen2.5-0.5b-instruct"
SOURCE = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775/"
CHECKSUMS = {
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
}
# WikiText-2, parts of Wikipedia articles that llama.cpp's perplexity is usually measured on too.
TEXT_FOLDER = FOLDER.parent / "text"
TEXT_SOURCE = "https://huggingface.co/datasets/ggml-org/ci/resolve/927b3642933080f1b0e811e2f916e14c292992f9/"
TEXT_CHECKSUMS = {"wikitext-2-raw-v1.zip": "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11"}


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def get(name, source, folder, expected, verify=False):
    """Returns an error message, or None if the file is there and can be trusted."""
    path = folder / name
    if path.exists():
        if verify and checksum(path) != expected:
            return f"{path} is damaged. Delete it and run this again."
        return None
    folder.mkdir(parents=True, exist_ok=True)
    # A name of its own, so two downloads at once can't write to the same file.
    handle, part = tempfile.mkstemp(prefix=name + ".", suffix=".part", dir=folder)
    os.close(handle)
    part = Path(part)
    try:
        with urllib.request.urlopen(source + name) as response, part.open("wb") as file:
            while piece := response.read(1 << 20):
                file.write(piece)
        if checksum(part) != expected:
            return f"the download of {name} is damaged or not the version we expect"
        part.chmod(0o644)  # Temporary files start out private.
        part.rename(path)
        return None
    except OSError as error:
        return f"cannot download {name}: {error}"
    finally:
        part.unlink(missing_ok=True)


def main():
    wanted = [(FOLDER, SOURCE, CHECKSUMS), (TEXT_FOLDER, TEXT_SOURCE, TEXT_CHECKSUMS)][: 1 if "--only-model" in sys.argv else 2]
    errors = [get(name, source, folder, expected, "--verify" in sys.argv)
              for folder, source, checksums in wanted
              for name, expected in checksums.items()]  # fmt: skip
    print("\n".join(filter(None, errors)) or f"all {len(errors)} files are in {FOLDER.parent}")
    sys.exit(any(errors))


if __name__ == "__main__":
    main()
