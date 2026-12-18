"""Exact LoRA trainable-parameter count (no weights downloaded).

LoRA on a Linear(d_in -> d_out) with rank r adds r * (d_in + d_out) params.

  python lora_params.py --model meta-llama/Llama-3.1-8B --r 8 --targets q_proj v_proj
  python lora_params.py --preset llama31-8b       # offline, built-in dims
"""
import argparse

PRESETS = {
    # hidden, layers, n_heads, n_kv_heads, intermediate
    "llama31-8b": dict(hidden_size=4096, num_hidden_layers=32, num_attention_heads=32,
                       num_key_value_heads=8, intermediate_size=14336),
    "distilgpt2": dict(hidden_size=768, num_hidden_layers=6, num_attention_heads=12,
                       num_key_value_heads=12, intermediate_size=3072),
}


def shapes(c):
    h = c["hidden_size"]
    hd = c.get("head_dim") or h // c["num_attention_heads"]
    kv = c.get("num_key_value_heads", c["num_attention_heads"]) * hd
    i = c["intermediate_size"]
    return {"q_proj": (h, c["num_attention_heads"] * hd), "k_proj": (h, kv), "v_proj": (h, kv),
            "o_proj": (c["num_attention_heads"] * hd, h), "gate_proj": (h, i),
            "up_proj": (h, i), "down_proj": (i, h),
            # GPT-2 family: fused qkv; LoRA on c_attn covers q,k,v together
            "c_attn": (h, 3 * h), "c_proj": (h, h)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--targets", nargs="+", default=["q_proj", "v_proj"])
    a = ap.parse_args()
    if a.preset:
        c = PRESETS[a.preset]
    else:
        from transformers import AutoConfig
        c = AutoConfig.from_pretrained(a.model).to_dict()
        c.setdefault("intermediate_size", c.get("n_inner") or 4 * c.get("hidden_size", c.get("n_embd")))
        c.setdefault("hidden_size", c.get("n_embd"))
        c.setdefault("num_hidden_layers", c.get("n_layer"))
        c.setdefault("num_attention_heads", c.get("n_head"))
    s = shapes(c)
    per_layer = sum(a.r * (s[t][0] + s[t][1]) for t in a.targets)
    total = per_layer * c["num_hidden_layers"]
    print("targets=%s r=%d per_layer=%d layers=%d TOTAL=%d (%.2fM)"
          % (a.targets, a.r, per_layer, c["num_hidden_layers"], total, total / 1e6))


if __name__ == "__main__":
    main()
