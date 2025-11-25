"""
Initialize a dummy model for testing purposes.
"""
import os
import torch
import json
from nanochat.gpt import GPT, GPTConfig
from nanochat.common import get_base_dir

def create_dummy_checkpoint():
    # Config for a tiny model
    config = GPTConfig(
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        n_embd=128,
        vocab_size=265,
        sequence_len=1024
    )
    
    model = GPT(config)
    
    # Create directory
    base_dir = get_base_dir()
    checkpoint_dir = os.path.join(base_dir, "mid_checkpoints", "d2")
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Save model
    step = 0
    model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
    torch.save(model.state_dict(), model_path)
    print(f"Saved dummy model to {model_path}")
    
    # Save meta
    meta = {
        "model_config": {
            "n_layer": config.n_layer,
            "n_head": config.n_head,
            "n_kv_head": config.n_kv_head,
            "n_embd": config.n_embd,
            "vocab_size": config.vocab_size,
            "sequence_len": config.sequence_len
        },
        "step": step
    }
    meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    print(f"Saved dummy meta to {meta_path}")

if __name__ == "__main__":
    create_dummy_checkpoint()
