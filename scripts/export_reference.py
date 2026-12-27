#!/usr/bin/env python3
"""Export the answers our code is checked against, computed by Hugging Face transformers.

  .venv/bin/python scripts/export_reference.py tiny   writes tests/data/tiny (committed)
  .venv/bin/python scripts/export_reference.py real   writes models/reference (about 300 MB)

The reference is a 64-bit run, so its rounding error is negligible next to any 32-bit run. The
normal 32-bit run is compared with it too, which shows how much error 32-bit math has anyway.
"""

import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer, Qwen2ForCausalLM
from transformers.models.qwen2 import modeling_qwen2

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/qwen2.5-0.5b-instruct"
REFERENCE = ROOT / "models/reference"
TINY = ROOT / "tests/data/tiny"
COUNT = 32  # Tokens to generate for each prompt.

# Transformers computes these two parts in 32 bits even when the model is loaded in 64.
NORM, ROTARY = modeling_qwen2.Qwen2RMSNorm.forward, modeling_qwen2.Qwen2RotaryEmbedding.forward


def norm_64(self, x):
    return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)


def rotary_64(self, x, position_ids):
    size = self.config.hidden_size // self.config.num_attention_heads
    theta = self.config.rope_parameters["rope_theta"]
    frequencies = 1.0 / theta ** (torch.arange(0, size, 2, dtype=torch.float64) / size)
    angles = position_ids[..., None].double() * frequencies
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()


def load(folder, bits):
    """Loads a model for 32-bit or 64-bit math. Only one kind can be in use at a time."""
    wide = bits == 64
    modeling_qwen2.Qwen2RMSNorm.forward = norm_64 if wide else NORM
    modeling_qwen2.Qwen2RotaryEmbedding.forward = rotary_64 if wide else ROTARY
    dtype = torch.float64 if wide else torch.float32
    model = Qwen2ForCausalLM.from_pretrained(folder, dtype=dtype, attn_implementation="sdpa")
    assert all(p.dtype == dtype for p in model.parameters())
    return model.eval()


@torch.inference_mode()
def all_logits(model, tokens, last=0):
    """Logits after each token, or only after the last few."""
    logits = model(torch.tensor([tokens]), use_cache=False, logits_to_keep=last).logits[0]
    assert logits.dtype == model.dtype
    return logits.double().numpy()


@torch.inference_mode()
def greedy(model, prompt):
    """Always takes the likeliest token. generate() would apply this model's repetition penalty."""
    tokens, cache, fresh = list(prompt), None, list(prompt)
    for _ in range(COUNT):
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


if __name__ == "__main__":
    {"tiny": export_tiny, "real": export_real}[sys.argv[1]]()
