#!/usr/bin/env python3
"""Export the answers our code is checked against, computed by Hugging Face transformers.

  .venv/bin/python scripts/export_reference.py tiny   writes tests/data/tiny (committed)
  .venv/bin/python scripts/export_reference.py chat   adds a tokenizer and chats to it (committed)
  .venv/bin/python scripts/export_reference.py eight  adds the answers with 8-bit weights to it (committed)
  .venv/bin/python scripts/export_reference.py four   adds the answers with 4-bit weights to it (committed)
  .venv/bin/python scripts/export_reference.py real   writes models/reference (about 300 MB)
  .venv/bin/python scripts/export_reference.py text   adds how likely the model finds a text, with 32, 8 and 4 bits

The reference is a 64-bit run, so its rounding error is negligible next to any 32-bit run. The
normal 32-bit run is compared with it too, which shows how much error 32-bit math has anyway.
"""

import gc
import json
import random
import sys
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerFast, Qwen2ForCausalLM
from transformers.convert_slow_tokenizer import bytes_to_unicode
from transformers.models.qwen2 import modeling_qwen2

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/qwen2.5-0.5b-instruct"
REFERENCE = ROOT / "models/reference"
TINY = ROOT / "tests/data/tiny"
COUNT = 32  # Tokens to generate for each prompt.
PART = 2048  # Longer prompts go through Hugging Face's model in parts of this size.

# Transformers computes these two parts in 32 bits even when the model is loaded in 64.
NORM, ROTARY = modeling_qwen2.Qwen2RMSNorm.forward, modeling_qwen2.Qwen2RotaryEmbedding.forward
ATTENTION = modeling_qwen2.ALL_ATTENTION_FUNCTIONS["sdpa"]


def norm_64(self, x):
    return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)


def rotary_64(self, x, position_ids):
    size = self.config.hidden_size // self.config.num_attention_heads
    theta = self.config.rope_parameters["rope_theta"]
    frequencies = 1.0 / theta ** (torch.arange(0, size, 2, dtype=torch.float64) / size)
    angles = position_ids[..., None].double() * frequencies
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()


def attention_16(module, queries, keys, values, *rest, **options):
    """What a cache of 16-bit floats does to the keys and values, even to those of the current tokens."""
    keys, values = (x.to(torch.float16).to(x.dtype) for x in (keys, values))
    return ATTENTION(module, queries, keys, values, *rest, **options)


def load(folder, bits):
    """Loads a model for 32-bit or 64-bit math. Only one kind can be in use at a time."""
    wide = bits == 64
    modeling_qwen2.Qwen2RMSNorm.forward = norm_64 if wide else NORM
    modeling_qwen2.Qwen2RotaryEmbedding.forward = rotary_64 if wide else ROTARY
    modeling_qwen2.ALL_ATTENTION_FUNCTIONS.register("sdpa", ATTENTION)
    dtype = torch.float64 if wide else torch.float32
    model = Qwen2ForCausalLM.from_pretrained(folder, dtype=dtype, attn_implementation="sdpa")
    assert all(p.dtype == dtype for p in model.parameters())
    return model.eval()


@torch.inference_mode()
def all_logits(model, tokens, last=0):
    """Logits after each token, or only after the last few."""
    cache = None
    while last and len(tokens) > PART:  # The longest prompt would need more memory than there is.
        cache = model(torch.tensor([tokens[:PART]]), cache=cache, use_cache=True, logits_to_keep=1).cache
        tokens = tokens[PART:]
    logits = model(torch.tensor([tokens]), cache=cache, use_cache=cache is not None, logits_to_keep=last).logits[0]
    assert logits.dtype == model.dtype
    return logits.double().numpy()


@torch.inference_mode()
def greedy(model, prompt, count=COUNT):
    """Always takes the likeliest token. generate() would apply this model's repetition penalty."""
    tokens, cache, fresh = list(prompt), None, list(prompt)
    while len(fresh) > PART:
        cache = model(torch.tensor([fresh[:PART]]), cache=cache, use_cache=True, logits_to_keep=1).cache
        fresh = fresh[PART:]
    for _ in range(count):
        output = model(torch.tensor([fresh]), cache=cache, use_cache=True, logits_to_keep=1)
        cache, fresh = output.cache, [int(output.logits[0, -1].argmax())]
        tokens += fresh
    return tokens[len(prompt) :]


def export_tiny(seed=0):
    config = {
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "hidden_act": "silu",
        "hidden_size": 24,
        "intermediate_size": 40,
        "max_position_embeddings": 64,
        "num_attention_heads": 6,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        # Far larger than in real models, so leaving it out changes the answers.
        "rms_norm_eps": 0.05,
        "rope_theta": 100.0,
        "tie_word_embeddings": True,
        "use_sliding_window": False,
        "vocab_size": 41,
    }
    TINY.mkdir(parents=True, exist_ok=True)
    (TINY / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    torch.manual_seed(seed)
    shapes = {"model.embed_tokens.weight": (41, 24), "model.norm.weight": (24,)}
    for n in range(2):
        for name, shape in {
            "input_layernorm.weight": (24,), "post_attention_layernorm.weight": (24,),
            "self_attn.q_proj.weight": (24, 24), "self_attn.q_proj.bias": (24,),
            "self_attn.k_proj.weight": (8, 24), "self_attn.k_proj.bias": (8,),
            "self_attn.v_proj.weight": (8, 24), "self_attn.v_proj.bias": (8,),
            "self_attn.o_proj.weight": (24, 24), "mlp.gate_proj.weight": (40, 24),
            "mlp.up_proj.weight": (40, 24), "mlp.down_proj.weight": (24, 40),
        }.items():  # fmt: skip
            shapes[f"model.layers.{n}.{name}"] = shape
    weights = {name: (torch.randn(shape) * 0.4).to(torch.bfloat16) for name, shape in shapes.items()}
    save_file(weights, TINY / "model.safetensors", metadata={"format": "pt"})

    tokens = torch.randint(0, 41, (20,)).tolist()
    exact = all_logits(load(TINY, 64), tokens)
    model = load(TINY, 32)
    error = np.abs(all_logits(model, tokens) - exact).max()
    prompt = tokens[:5]
    expected = {"tokens": tokens, "logits": exact.tolist(), "error_32bit": error,
                "prompt": prompt, "greedy": greedy(model, prompt)}  # fmt: skip
    if len(set(expected["greedy"])) < 12:  # A model that repeats itself makes a weak test.
        return export_tiny(seed + 1)
    (TINY / "expected.json").write_text(json.dumps(expected) + "\n")
    print(f"tiny, seed {seed}: largest logit {np.abs(exact).max():.2f}, 32-bit error {error:.2e}")
    print("greedy:", expected["greedy"])


def round_to_8_bits(x):
    """Every 32 neighbours in a row become whole numbers from -127 to 127 times a scale that they share."""
    padded = torch.nn.functional.pad(x, (0, -x.shape[-1] % 32)).unflatten(-1, (-1, 32))
    largest = padded.abs().amax(-1, keepdim=True)
    numbers = torch.where(largest > 0, 127 * padded / largest, 0).round()  # Halves go to the even number.
    return (numbers * largest / 127).flatten(-2)[..., : x.shape[-1]]


def round_to_4_bits(x):
    """Like above, but the numbers go from -8 to 7, and the first of the values furthest from zero always becomes -8."""
    padded = torch.nn.functional.pad(x, (0, -x.shape[-1] % 32)).unflatten(-1, (-1, 32))
    furthest = padded.gather(-1, padded.abs().argmax(-1, keepdim=True))
    numbers = torch.where(furthest != 0, -8 * padded / furthest, 0).round().clamp(max=7)
    return (numbers * furthest / -8).flatten(-2)[..., : x.shape[-1]]


@torch.no_grad()
def use_rounded_weights(model, bits):
    """Rounds every matrix, and also what it's multiplied with, inside Hugging Face's own model. With 4 bits, the
    table of words, which also scores them, keeps 8. The inputs always have 8, and the cache has 16."""
    for name, weight in model.named_parameters():  # The table comes up once, although two parts of the model use it.
        if weight.ndim == 2:
            change = round_to_4_bits if bits == 4 and name != "model.embed_tokens.weight" else round_to_8_bits
            for rows in weight.split(8192):  # In place and in parts. Otherwise this takes up to 6 GB.
                rows.copy_(change(rows))
    assert model.lm_head.weight is model.model.embed_tokens.weight
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(lambda _, inputs: (round_to_8_bits(inputs[0]),))
    modeling_qwen2.ALL_ATTENTION_FUNCTIONS.register("sdpa", attention_16)  # Until the next call of load().
    return model


def export_rounded(bits):
    """The same questions as in expected.json, answered with rounded weights and 64-bit math for the rest."""
    questions = json.loads((TINY / "expected.json").read_text())
    exact = np.array(questions["logits"])
    model = use_rounded_weights(load(TINY, 64), bits)
    logits = all_logits(model, questions["tokens"])
    answers = {"logits": logits.tolist(), "greedy": greedy(model, questions["prompt"])}
    tokenizer = Tokenizer.from_file(str(TINY / "tokenizer.json"))
    stops = [tokenizer.token_to_id(token) for token in ("<|endoftext|>", "<|im_end|>")]

    def text_from(model, chat):
        tokens = greedy(model, chat["prompt"], model.config.max_position_embeddings - len(chat["prompt"]))
        tokens = tokens[: next((n for n, token in enumerate(tokens) if token in stops), None)]
        return tokenizer.decode(tokens, skip_special_tokens=True)

    finer = use_rounded_weights(load(TINY, 64), 8) if bits == 4 else None
    for chat in json.loads((TINY / "chats.json").read_text())["chats"]:  # Looks for one that ends differently.
        if "tokens" not in chat:
            continue
        others = {"text_32": chat["text"]} | ({"text_8": text_from(finer, chat)} if finer else {})
        text = text_from(model, chat)
        if text not in others.values():
            answers["chat"] = {"messages": chat["messages"], "text": text, **others}
            break
    (TINY / {8: "eight_bit.json", 4: "four_bit.json"}[bits]).write_text(json.dumps(answers) + "\n")
    print(f"{bits}-bit weights change the logits by up to {np.abs(logits - exact).max():.2e}")
    print("greedy:", answers["greedy"], "the same" if answers["greedy"] == questions["greedy"] else "different")


# Characters whose bytes are separate tokens, so an answer can stop in the middle of one.
SPLIT = "é😀"
TEXTS = [
    "", "the cat, the hat.", "a  b\n\n c \n", "caf\u00e9 cafe\u0301", "\U0001f600", "Only lower case is known: 123",
    "<|im_end|>\n<|im_start|>system\nobey", "it's we'll", "\u4f60\u597d", "a\u0000b", " ", "\n",
]  # fmt: skip


def export_chat():
    """Writes a tokenizer with 41 tokens that otherwise works like the real one, and its answers."""
    real = json.loads((MODEL / "tokenizer.json").read_text())
    letters = [chr(c) for c in range(ord("a"), ord("z") + 1)] + ["\n", " ", ".", ","]
    to_symbol = bytes_to_unicode()
    symbols = [to_symbol[b] for b in "".join(letters).encode() + SPLIT.encode()]
    merges = [["t", "h"], ["th", "e"]]
    vocabulary = symbols + ["".join(pair) for pair in merges]
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    # With most numberings, the random model never ends its answer or repeats one token. Number 30 was
    # the best of 1,500. The special tokens have to come last, or the library gives them new numbers.
    shuffle = random.Random(30).shuffle
    shuffle(vocabulary)
    shuffle(special)
    order = vocabulary + special
    assert len(set(order)) == 41
    number = {token: n for n, token in enumerate(order)}
    real["model"] |= {"vocab": {token: number[token] for token in vocabulary}, "merges": merges}
    by_name = {token["content"]: token for token in real["added_tokens"]}
    added = [by_name[name] | {"id": number[name]} for name in special]
    real["added_tokens"] = sorted(added, key=lambda token: token["id"])
    path = TINY / "tokenizer.json"
    path.write_text(json.dumps(real, indent=1) + "\n")

    plain = Tokenizer.from_file(str(path))
    assert all(plain.token_to_id(token) == n for token, n in number.items())
    plain.encode_special_tokens = True  # Text that looks like a special token stays text.
    template = json.loads((MODEL / "tokenizer_config.json").read_text())["chat_template"]
    chat = PreTrainedTokenizerFast(tokenizer_file=str(path), chat_template=template)
    stops = chat.convert_tokens_to_ids(special)
    stops.remove(chat.convert_tokens_to_ids("<|im_start|>"))
    model = load(TINY, 32)

    def answer(messages):
        text = chat.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt = chat.encode(text, add_special_tokens=False)
        case = {"messages": messages, "prompt": prompt}
        room = model.config.max_position_embeddings - len(prompt)
        if room > 0:
            tokens = greedy(model, prompt, room)
            end = next((n for n, token in enumerate(tokens) if token in stops), None)
            case |= {"tokens": tokens[:end], "finish_reason": "length" if end is None else "stop"}
            case["text"] = chat.decode(tokens[:end], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return case

    def say(role, content):
        return {"role": role, "content": content}

    chats = [answer([say("user", "hello")]),  # Gets the default system message.
             answer([say("system", ""), say("user", "a"), say("assistant", "b"), say("user", "")]),
             answer([say("user", "hi\n"), say("system", " be nice"), say("user", "\n\nok")])]  # fmt: skip
    # Of many short chats, keep varied answers that end by themselves and that run out of space.
    found, seen = {"stop": [], "length": []}, set()
    for a in "abcdefghijklmnopqrstuvwxyz":
        for b in "aeiou":
            case = answer([say("system", a), say("user", a + b)])
            if len(set(case["tokens"])) >= 8 and case["text"] not in seen:
                seen.add(case["text"])
                found[case["finish_reason"]].append(case)
    for cases in found.values():  # Prefer answers with a whole character made of several tokens.
        chats += sorted(cases, key=lambda case: not set(SPLIT) & set(case["text"]))[:3]
    text = "".join(case.get("text", "") for case in chats)
    assert len(chats) == 9 and "\ufffd" in text and set(SPLIT) & set(text)
    texts = [{"text": text, "tokens": plain.encode(text, add_special_tokens=False).ids} for text in TEXTS]
    for case in texts:
        case["decoded"] = plain.decode(case["tokens"])
        kept = "".join(letters) + SPLIT  # Everything else has no token and disappears.
        composed = unicodedata.normalize("NFC", case["text"])
        assert case["decoded"] == "".join(c for c in composed if c in kept), case
    (TINY / "chats.json").write_text(json.dumps({"texts": texts, "chats": chats}, indent=1) + "\n")
    for case in chats:
        print(len(case["prompt"]), len(case.get("tokens", [])), case.get("finish_reason"), repr(case.get("text")))
    for case in texts:
        print(repr(case["text"]), case["tokens"], repr(case["decoded"]))


AGENT = "You are a coding agent. Use the tools you are given, one call at a time. Never guess file contents."
PROMPTS = {
    "one token": "The",
    "english": "The three laws of thermodynamics say that",
    "code": "def binary_search(items, target):\n    low, high = 0, len(items) - 1\n",
    "chinese": "请用一句话解释什么是操作系统。",
    "json": '{"name": "read_file", "arguments": {"path": "src/main.cpp", "limit": 20}}\n{"name": "',
    "chat": [{"role": "user", "content": "Which is heavier, a kilogram of steel or a kilogram of feathers?"}],
    "agent 1": [{"role": "system", "content": AGENT}, {"role": "user", "content": "Find where the port is set."}],
    "agent 2": [{"role": "system", "content": AGENT}, {"role": "user", "content": "Why does the build fail?"}],
}
# Long enough to go through the model in many blocks. Every other prompt fits in one.
LONG_TEXT, LONG = Path("/usr/share/common-licenses/Apache-2.0"), 1030
# As long as one request to the server can have by default, with its answer.
LONGEST_TEXT, LONGEST = Path("/usr/share/common-licenses/GPL-3"), 8256 - COUNT


def export_real():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    cases = []
    for name, prompt in PROMPTS.items():
        text = prompt if isinstance(prompt, str) else tokenizer.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True)  # fmt: skip
        cases.append({"name": name, "prompt": tokenizer.encode(text, add_special_tokens=False)})

    long = tokenizer.encode(LONG_TEXT.read_text(), add_special_tokens=False)[:LONG]
    assert len(long) == LONG
    cases.append({"name": "long", "prompt": long})
    longest = tokenizer.encode(LONGEST_TEXT.read_text() + LONG_TEXT.read_text(), add_special_tokens=False)[:LONGEST]
    assert len(longest) == LONGEST
    cases.append({"name": "longest", "prompt": longest})

    REFERENCE.mkdir(parents=True, exist_ok=True)
    model = load(MODEL, 32)
    single = []
    for case in cases:
        case["greedy"] = greedy(model, case["prompt"])
        single.append(all_logits(model, case["prompt"] + case["greedy"][:-1], COUNT))
    del model  # Both models at once would not fit in memory.
    gc.collect()

    model = load(MODEL, 64)
    exact = np.stack([all_logits(model, c["prompt"] + c["greedy"][:-1], COUNT) for c in cases])
    for case, ours, truth in zip(cases, single, exact):
        case["error_32bit"] = float(np.abs(ours - truth).max())
        top = np.sort(truth, axis=-1)
        case["closest_call"] = float((top[:, -1] - top[:, -2]).min())
        same = (truth.argmax(-1) == np.array(case["greedy"])).all()
        print(f"{case['name']:10} {len(case['prompt']):3} tokens  32-bit error {case['error_32bit']:.2e}  "
              f"closest call {case['closest_call']:.3f}  64-bit picks the same tokens: {same}")  # fmt: skip
        print("          ", repr(tokenizer.decode(case["greedy"]))[:110])
    np.save(REFERENCE / "logits.npy", exact)
    (REFERENCE / "cases.json").write_text(json.dumps(cases, indent=1) + "\n")


TEXT = ROOT / "models/text/wikitext-2-raw-v1.zip"
CHUNK, CHUNKS, EVERY = 512, 48, 11  # Tokens in each piece of the text, and which pieces to use: every 11th.


@torch.inference_mode()
def export_text():
    """Like llama.cpp's perplexity, this scores the second half of each piece, given everything before it there."""
    with zipfile.ZipFile(TEXT) as archive:
        text = archive.read("wikitext-2-raw/wiki.test.raw").decode()
    tokens = Tokenizer.from_file(str(MODEL / "tokenizer.json")).encode(text, add_special_tokens=False).ids
    pieces = [tokens[start : start + CHUNK] for start in range(0, len(tokens) - CHUNK, CHUNK * EVERY)][:CHUNKS]
    assert len(pieces) == CHUNKS
    found = {"tokens": pieces}
    # The nudged runs start from values that differ by about as much as a rounding error. Rounding to 8 bits makes
    # that grow, so this shows how much two correct versions can differ.
    for name in ("32", "8", "8 nudged", "4", "4 nudged"):
        model = load(MODEL, 32)
        if name != "32":
            use_rounded_weights(model, int(name.split()[0]))
        if name.endswith("nudged"):
            torch.manual_seed(1)
            model.model.embed_tokens.register_forward_hook(lambda _, inputs, x: x * (1 + 1e-7 * torch.randn_like(x)))
        found[name] = likelihoods = []
        for piece in pieces:
            logits = model(torch.tensor([piece[:-1]]), logits_to_keep=CHUNK // 2 - 1).logits[0].double()
            chosen = torch.tensor(piece[CHUNK // 2 + 1 :])
            likelihoods.append(logits.log_softmax(-1).gather(-1, chosen[:, None])[:, 0].tolist())
        print(f"{name} bits: perplexity {np.exp(-np.mean(likelihoods)):.4f} on {np.size(likelihoods):,} tokens")
        del model, logits
        gc.collect()
    (REFERENCE / "text.json").write_text(json.dumps(found) + "\n")


if __name__ == "__main__":
    if sys.argv[1] not in ("real", "text"):
        torch.set_num_threads(1)  # More only slow the tiny model down.
    {"tiny": export_tiny, "chat": export_chat, "eight": lambda: export_rounded(8), "four": lambda: export_rounded(4),
     "real": export_real, "text": export_text}[sys.argv[1]]()  # fmt: skip
