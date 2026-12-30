"""Generate CPU references from synthetic weights without downloading a checkpoint."""

from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

FIXTURES = Path(__file__).resolve().parents[1] / "mistralrs-core/tests/fixtures"
SEED = 131
PROMPT = 3
LENGTH = 6
WINDOW = 3


def llama():
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        attn_implementation="eager",
    )
    model = LlamaForCausalLM(config).eval()
    tokens = torch.tensor([[1, 3, 7, 9, 5, 4], [1, 3, 8, 2, 6, 5], [4, 6, 2, 1, 3, 8]])
    data = dict(model.state_dict(), tokens=tokens.int())
    data["logits"] = torch.cat([model(row[None], use_cache=False).logits for row in tokens])
    cache = None
    start = 0
    for end in range(PROMPT, LENGTH + 1):
        output = model(tokens[:, start:end], past_key_values=cache, use_cache=True)
        torch.testing.assert_close(output.logits, data["logits"][:, start:end])
        cache = output.past_key_values
        for i, (key, value) in enumerate(cache.to_legacy_cache()):
            data[f"k.{end}.{i}"] = key.contiguous().clone()
            data[f"v.{end}.{i}"] = value.contiguous().clone()
        start = end
    save_file(data, FIXTURES / "llama.safetensors")


def attention():
    q = torch.randn(2, 4, LENGTH, 16)
    k, v = torch.randn(2, 2, 2, LENGTH, 16)
    data = dict(q=q, k=k, v=v)
    positions = torch.arange(LENGTH)
    distance = positions[:, None] - positions[None, :]
    for name, window in [("causal", LENGTH), ("local", WINDOW)]:
        mask = (distance >= 0) & (distance < window)
        data[name] = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, enable_gqa=True
        )
    save_file(data, FIXTURES / "sdpa.safetensors")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    with torch.inference_mode():
        llama()
        attention()
