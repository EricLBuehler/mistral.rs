# /// script
# requires-python = ">=3.10"
# dependencies = ["torch==2.16.0", "transformers==5.27.1", "safetensors", "numpy"]
# ///
"""Write tiny random-weight models and their Transformers outputs for mistralrs-core/src/models/reference_tests.rs."""

import argparse
import json
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file

OUTPUT_ROOT = (
    Path(__file__).resolve().parent.parent
    / "mistralrs-core/tests/fixtures/transformers"
)
FIRST_SEED = 1276
SEED_ATTEMPTS = 500
NORM_NOISE = 0.1
PROMPT_LENGTHS = (12, 12, 12, 1, 5, 30)
NEW_TOKENS = 8
# Share of the largest logit. At least twice the tolerances in reference_tests.rs, so rounding cannot change a token.
MIN_TOP_MARGIN = 1e-2
# Weight noise the size of f16 rounding error, and the largest logit change it may cause.
WEIGHT_JITTER = 2**-13
JITTER_ROUNDS = 3
MAX_JITTER_CHANGE = 5e-2

BASE = {
    "hidden_act": "silu",
    "hidden_size": 24,
    "intermediate_size": 40,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 32,
    "rms_norm_eps": 1e-6,
    # Not 10000, so ignoring the configured value shows up.
    "rope_theta": 500.0,
    "max_position_embeddings": 128,
    "tie_word_embeddings": False,
}
PAD_BOS_EOS = {"pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2}
MOE = {"moe_intermediate_size": 16, "num_experts_per_tok": 2}
DEEPSEEK = MOE | {
    "num_key_value_heads": 4,
    "attention_bias": False,
    "n_shared_experts": 1,
    "n_routed_experts": 4,
    "first_k_dense_replace": 1,
    "norm_topk_prob": True,
    "routed_scaling_factor": 1.5,
    "topk_group": 1,
    "kv_lora_rank": 8,
    "q_lora_rank": 12,
    "qk_rope_head_dim": 4,
    "qk_nope_head_dim": 4,
    "v_head_dim": 6,
}
GATED_DELTA_NET = {
    "layer_types": ["linear_attention", "full_attention"],
    "full_attention_interval": 2,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 6,
    "linear_value_head_dim": 6,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    # No seed is stable enough with 1e-6.
    "rms_norm_eps": 1e-3,
}
MAMBA = {
    "layer_types": ["mamba", "attention"],
    "shared_intermediate_size": 40,
    "position_embedding_type": "rope",
    "mamba_n_heads": 4,
    "mamba_d_head": 12,
    "mamba_d_state": 8,
    "mamba_d_conv": 4,
    "mamba_expand": 2,
    "mamba_n_groups": 1,
    "mamba_conv_bias": True,
    "mamba_proj_bias": False,
    "mamba_chunk_size": 16,
}
LFM2 = {
    "norm_eps": 1e-5,
    "layer_types": ["conv", "full_attention"],
    "rope_parameters": {"rope_type": "default", "rope_theta": 500.0},
    "conv_bias": False,
    "conv_L_cache": 3,
    "tie_word_embeddings": True,
}
QWEN = {
    "head_dim": 8,
    "attention_bias": False,
    "sliding_window": None,
    "use_sliding_window": False,
    "max_window_layers": 2,
}


def model_config(architecture, model_type, *settings, without=()):
    config = {"architectures": [architecture], "model_type": model_type} | BASE
    for values in settings:
        config |= values
    return {key: value for key, value in config.items() if key not in without}


CONFIGS = {
    "llama3": model_config(
        "LlamaForCausalLM",
        "llama",
        {
            "tie_word_embeddings": True,
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 32,
            },
        },
    ),
    "mistral": model_config("MistralForCausalLM", "mistral", {"sliding_window": None}),
    "mistral_sliding": model_config(
        "MistralForCausalLM", "mistral", {"sliding_window": 8}
    ),
    "gemma": model_config(
        "GemmaForCausalLM",
        "gemma",
        {
            "hidden_act": "gelu_pytorch_tanh",
            "head_dim": 8,
            "attention_bias": False,
            "tie_word_embeddings": True,
        },
    ),
    "gemma2": model_config(
        "Gemma2ForCausalLM",
        "gemma2",
        {
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_activation": "gelu_pytorch_tanh",
            "head_dim": 8,
            "attention_bias": False,
            "tie_word_embeddings": True,
            "sliding_window": 8,
            "layer_types": ["sliding_attention", "full_attention"],
            "attn_logit_softcapping": 50.0,
            "final_logit_softcapping": 30.0,
            "query_pre_attn_scalar": 12,
        },
    ),
    "mixtral": model_config(
        "MixtralForCausalLM",
        "mixtral",
        {"num_experts_per_tok": 2, "num_local_experts": 4, "sliding_window": None},
    ),
    "phi2": model_config(
        "PhiForCausalLM",
        "phi",
        {
            "hidden_act": "gelu_new",
            "hidden_size": 32,
            "layer_norm_eps": 1e-5,
            "partial_rotary_factor": 0.5,
            "qk_layernorm": False,
        },
        without=("rms_norm_eps",),
    ),
    "phi3": model_config(
        "Phi3ForCausalLM",
        "phi3",
        PAD_BOS_EOS,
        {"sliding_window": None, "original_max_position_embeddings": 128},
    ),
    "phi3_longrope": model_config(
        "Phi3ForCausalLM",
        "phi3",
        PAD_BOS_EOS,
        {
            "sliding_window": None,
            "original_max_position_embeddings": 64,
            "rope_scaling": {
                "type": "longrope",
                "short_factor": [1.0, 1.1, 1.2],
                "long_factor": [1.5, 2.0, 3.0],
            },
        },
    ),
    "phi3_5_moe": model_config(
        "PhiMoEForCausalLM",
        "phimoe",
        {
            "sliding_window": None,
            "original_max_position_embeddings": 128,
            "lm_head_bias": True,
            "attention_bias": True,
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
            "router_jitter_noise": 0.0,
            "input_jitter_noise": 0.0,
        },
    ),
    "qwen2": model_config(
        "Qwen2ForCausalLM",
        "qwen2",
        {"sliding_window": None, "use_sliding_window": False, "max_window_layers": 2},
    ),
    "starcoder2": model_config(
        "Starcoder2ForCausalLM",
        "starcoder2",
        {
            "hidden_act": "gelu_pytorch_tanh",
            "norm_epsilon": 1e-5,
            "use_bias": True,
            "sliding_window": None,
            "tie_word_embeddings": True,
        },
        without=("rms_norm_eps",),
    ),
    "deepseek_v2": model_config(
        "DeepseekV2ForCausalLM",
        "deepseek_v2",
        DEEPSEEK,
        {
            "n_group": 1,
            "topk_method": "greedy",
            "norm_topk_prob": False,
            "scoring_func": "softmax",
        },
    ),
    "deepseek_v3": model_config(
        "DeepseekV3ForCausalLM",
        "deepseek_v3",
        DEEPSEEK,
        {"n_group": 2, "topk_method": "noaux_tc", "scoring_func": "sigmoid"},
    ),
    "qwen3": model_config("Qwen3ForCausalLM", "qwen3", QWEN),
    "qwen3_moe": model_config(
        "Qwen3MoeForCausalLM",
        "qwen3_moe",
        QWEN,
        MOE,
        {
            "num_experts": 4,
            "mlp_only_layers": [],
            "decoder_sparse_step": 1,
            "norm_topk_prob": True,
        },
    ),
    "glm4": model_config(
        "Glm4ForCausalLM",
        "glm4",
        {
            "head_dim": 8,
            "partial_rotary_factor": 0.5,
            "attention_bias": True,
            "sliding_window": None,
            "pad_token_id": 0,
        },
    ),
    "glm4_moe": model_config(
        "Glm4MoeForCausalLM",
        "glm4_moe",
        MOE,
        {
            "head_dim": 8,
            "partial_rotary_factor": 0.5,
            "attention_bias": False,
            "use_qk_norm": True,
            "n_shared_experts": 1,
            "n_routed_experts": 4,
            "first_k_dense_replace": 1,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.5,
        },
    ),
    "glm4_moe_lite": model_config(
        "Glm4MoeLiteForCausalLM",
        "glm4_moe_lite",
        DEEPSEEK,
        {"n_group": 1, "mlp_layer_types": ["dense", "sparse"]},
    ),
    "smollm3": model_config(
        "SmolLM3ForCausalLM",
        "smollm3",
        PAD_BOS_EOS,
        {
            "no_rope_layers": [1, 0],
            "no_rope_layer_interval": 2,
            "layer_types": ["full_attention"] * 2,
            "sliding_window": None,
            "use_sliding_window": False,
            "tie_word_embeddings": True,
        },
    ),
    "hunyuan_dense": model_config(
        "HunYuanDenseV1ForCausalLM",
        "hunyuan_v1_dense",
        {"head_dim": 8, "attention_bias": False},
    ),
    "qwen3_next": model_config(
        "Qwen3NextForCausalLM",
        "qwen3_next",
        MOE,
        GATED_DELTA_NET,
        {
            "head_dim": 8,
            "partial_rotary_factor": 0.5,
            "shared_expert_intermediate_size": 16,
            "num_experts": 4,
            "mlp_only_layers": [],
            "decoder_sparse_step": 1,
            "norm_topk_prob": True,
        },
    ),
    "qwen3_5": model_config(
        "Qwen3_5ForCausalLM",
        "qwen3_5_text",
        GATED_DELTA_NET,
        {
            "head_dim": 8,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 500.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [2, 1, 1],
            },
        },
        without=("rope_theta",),
    ),
    "granite_hybrid": model_config(
        "GraniteMoeHybridForCausalLM",
        "granitemoehybrid",
        MAMBA,
        {
            "num_local_experts": 0,
            "num_experts_per_tok": 0,
            "attention_multiplier": 0.4,
            "embedding_multiplier": 3.0,
            "residual_multiplier": 0.7,
            "logits_scaling": 0.5,
        },
    ),
    "granite_hybrid_moe": model_config(
        "GraniteMoeHybridForCausalLM",
        "granitemoehybrid",
        MAMBA,
        {"num_local_experts": 4, "num_experts_per_tok": 2},
    ),
    "lfm2": model_config(
        "Lfm2ForCausalLM",
        "lfm2",
        LFM2,
        {
            "block_multiple_of": 8,
            "block_ffn_dim_multiplier": 1.0,
            "block_auto_adjust_ff_dim": True,
        },
        without=("rms_norm_eps", "hidden_act", "rope_theta"),
    ),
    "lfm2_moe": model_config(
        "Lfm2MoeForCausalLM",
        "lfm2_moe",
        LFM2,
        MOE,
        {
            "num_dense_layers": 1,
            "num_experts": 4,
            "use_expert_bias": True,
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.0,
        },
        without=("rms_norm_eps", "hidden_act", "rope_theta"),
    ),
    "lfm3": model_config(
        "Lfm3ForCausalLM",
        "lfm3",
        PAD_BOS_EOS,
        {
            "norm_eps": 1e-5,
            "num_hidden_layers": 3,
            "layer_types": ["conv", "full_attention", "sliding_attention"],
            "head_dim": 8,
            "sliding_window": 8,
            "rope_parameters": {
                "full_attention": {
                    "rope_type": "proportional",
                    "rope_theta": 500.0,
                    "partial_rotary_factor": 0.5,
                },
                "sliding_attention": {"rope_type": "default", "rope_theta": 100.0},
            },
            "conv_bias": False,
            "conv_L_cache": 4,
            "use_sandwich_norm": True,
            "use_attention_gate": True,
            "tie_word_embeddings": True,
        },
        without=("rms_norm_eps", "hidden_act", "rope_theta"),
    ),
}


def build_model(config, seed):
    config = transformers.AutoConfig.for_model(**config)
    config._attn_implementation = "eager"
    model = transformers.AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, weight in sorted(model.named_parameters()):
            noise = torch.randn(weight.shape, generator=generator)
            if "norm" in name:
                noise = 1 + NORM_NOISE * noise
            else:
                noise = noise / config.hidden_size**0.5
            # The weights are stored as f16, so both sides must start from the rounded values.
            weight.copy_(noise.half())
    return model.eval()


def reference(model, seed):
    generator = torch.Generator().manual_seed(seed)
    vocab_size = model.config.vocab_size
    tensors = {}
    margins = []
    for index, length in enumerate(PROMPT_LENGTHS):
        prompt = torch.randint(vocab_size, (1, length), generator=generator)
        tokens = model.generate(
            prompt,
            attention_mask=torch.ones_like(prompt),
            do_sample=False,
            max_new_tokens=NEW_TOKENS,
            eos_token_id=None,
            pad_token_id=0,
        )
        logits = full_logits(model, tokens)
        best, second = logits[length - 1 : -1].topk(2).values.unbind(-1)
        margins.append((best - second).min())
        tensors[f"{index}.prompt"] = prompt[0]
        tensors[f"{index}.tokens"] = tokens[0]
        tensors[f"{index}.logits"] = logits
    largest = max(tensors[f"{i}.logits"].abs().max() for i in range(len(margins)))
    return tensors if min(margins) >= MIN_TOP_MARGIN * largest else None


def full_logits(model, tokens):
    with torch.no_grad():
        return model(tokens, use_cache=False).logits[0]


def is_stable(model, tensors, seed):
    """Reject models where rounding alone would pick another expert or grow into a large logit change."""
    generator = torch.Generator().manual_seed(seed)
    weights = [(weight, weight.detach().clone()) for weight in model.parameters()]
    stable = True
    for _ in range(JITTER_ROUNDS):
        with torch.no_grad():
            for weight, original in weights:
                noise = torch.randn(weight.shape, generator=generator)
                weight.copy_(original * (1 + WEIGHT_JITTER * noise))
        for index in range(len(PROMPT_LENGTHS)):
            logits = full_logits(model, tensors[f"{index}.tokens"][None])
            change = (logits - tensors[f"{index}.logits"]).abs().max()
            stable &= bool(change < MAX_JITTER_CHANGE)
        if not stable:
            break
    with torch.no_grad():
        for weight, original in weights:
            weight.copy_(original)
    return stable


def generate(name, config):
    for seed in range(FIRST_SEED, FIRST_SEED + SEED_ATTEMPTS):
        model = build_model(config, seed)
        tensors = reference(model, seed)
        if tensors is not None and is_stable(model, tensors, seed):
            break
    else:
        raise SystemExit(f"{name}: no usable seed in {SEED_ATTEMPTS} attempts")
    output = OUTPUT_ROOT / name
    # save_pretrained writes the tensor names that published checkpoints use.
    model.half().save_pretrained(output)
    (output / "generation_config.json").unlink(missing_ok=True)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    # One key, because safetensors writes several in random order.
    generator = f"torch {torch.__version__}, transformers {transformers.__version__}"
    save_file(
        {key: value.contiguous().clone() for key, value in tensors.items()},
        output / "reference.safetensors",
        metadata={"generator": generator},
    )
    print(f"{name}: seed {seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "names", nargs="*", metavar="name", help="models to write (default: all)"
    )
    names = parser.parse_args().names or list(CONFIGS)
    if unknown := set(names) - set(CONFIGS):
        parser.error(f"unknown models: {', '.join(sorted(unknown))}")
    for name in names:
        generate(name, CONFIGS[name])


if __name__ == "__main__":
    main()
