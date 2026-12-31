"""Generate a tiny, bidirectional Mistral reference for the decision readout tests."""

from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import MistralConfig, MistralForCausalLM

OUTPUT = Path(__file__).resolve().parents[1] / "mistralrs-core/tests/fixtures/nemotron.safetensors"
STATE = 4
LENGTH = 11
SPLIT = 7


@torch.no_grad()
def main():
    torch.manual_seed(42)
    cfg = MistralConfig(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        num_hidden_layers=2,
        max_position_embeddings=32,
        sliding_window=None,
        rms_norm_eps=1e-6,
        attn_implementation="eager",
    )
    model = MistralForCausalLM(cfg).eval()
    data = model.state_dict()
    ids = torch.arange(LENGTH).unsqueeze(0)
    for packed in (False, True):
        mask = torch.zeros(1, 1, LENGTH, LENGTH)
        positions = ids.clone()
        if packed:
            mask[:, :, :STATE, STATE:] = -torch.inf
            mask[:, :, STATE:SPLIT, SPLIT:] = -torch.inf
            mask[:, :, SPLIT:, STATE:SPLIT] = -torch.inf
            positions[:, SPLIT:] -= SPLIT - STATE
        output = model(ids, attention_mask=mask, position_ids=positions, use_cache=False)
        marks = [SPLIT - 1, LENGTH - 1] if packed else [LENGTH - 1]
        data["packed" if packed else "single"] = output.logits[0, marks]
    save_file(data, OUTPUT)


if __name__ == "__main__":
    main()
