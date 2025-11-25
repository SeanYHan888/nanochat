# Optimizer & Configuration Explanation

This document explains the custom optimizer implementation in `nanochat/adamw.py` and provides a brief summary of other critical utility files.

## 1. The Optimizer: `nanochat/adamw.py`

You might wonder: **Why not just use `torch.optim.AdamW`?**

The reason is **Distributed Training Efficiency**.
Standard PyTorch optimizers store their "state" (momentum, variance) on every GPU. In a large distributed setup (like training on 8 GPUs), this is wasteful.
This custom `DistAdamW` implements a technique similar to **ZeRO-2 (Zero Redundancy Optimizer)**:
*   It **shards** the optimizer state. Each GPU only holds a *fraction* of the optimizer state.
*   It handles the complex communication (scatter/gather) needed to update the weights across all GPUs correctly.

### Line-by-Line: The `step()` Function

The `step()` function is where the weights get updated.

```python
    def step(self):
        # ... setup ranks ...
        for group in self.param_groups:
            # ...
            # 1. Reduce Scatter: Average gradients across all GPUs
            reduce_scatter_futures.append(dist.reduce_scatter_tensor(...))
```

*   **Reduce Scatter**: Instead of every GPU having a full copy of the gradients, we average them and then split them up. GPU 0 gets the first chunk, GPU 1 gets the second, etc.

```python
            # ... inside the loop ...
            # 2. Update the specific chunk of parameters this GPU is responsible for
            exp_avg.mul_(beta1).add_(g_slice, alpha=1 - beta1) # Update Momentum
            exp_avg_sq.mul_(beta2).addcmul_(g_slice, g_slice, value=1 - beta2) # Update Variance
```

*   **Math**: This is the standard Adam update logic (see below), but applied only to the *local slice* of parameters.

```python
            # 3. All Gather: Share the updated weights back to everyone
            all_reduce_futures.append(dist.all_gather_into_tensor(...))
```

*   **All Gather**: Once every GPU has updated its tiny slice of the model, they broadcast the new weights to everyone else so the model stays in sync.

### Math Check: Weight Decay & Momentum

*   **Momentum (`exp_avg`)**:
    *   **Concept**: Imagine a ball rolling down a hill. It builds up speed. If the gradient changes direction slightly, the ball keeps going in the general previous direction.
    *   **Code**: `exp_avg = beta1 * old_momentum + (1 - beta1) * current_gradient`
    *   **Effect**: Smooths out the training and helps it plow through noisy data.

*   **Weight Decay (`wd`)**:
    *   **Concept**: We want to prevent the model from memorizing the training data (overfitting). We do this by forcing the weights to stay small.
    *   **Code**: `p_slice.mul_(1 - eff_weight_decay)`
    *   **Effect**: In every step, we shrink the weights slightly (e.g., by 1%). Only weights that constantly get strong gradients survive this shrinking process.

## 2. Remaining Critical Files

### `nanochat/configurator.py` (The Configuration Manager)

This file is a "Poor Man's Configurator". It allows you to override any global variable in the training script from the command line.

*   **How it works**: It reads the command line arguments. If it sees `--key=value`, it finds the variable named `key` in the script and overwrites it with `value`.
*   **Example**: `python base_train.py --depth=12 --learning_rate=0.001`
*   **Why**: It avoids complex configuration files (YAML/JSON) and lets you control the run directly from the terminal.

### `nanochat/common.py` (Utilities)

This file holds the glue code for the project.

*   **`compute_init`**: The most important function. It detects if you are using CUDA (NVIDIA), MPS (Mac), or CPU, and sets up the distributed environment (DDP) if needed.
*   **`get_base_dir`**: Determines where to save data and checkpoints (usually `~/.cache/nanochat`).
*   **`download_file_with_lock`**: A safe way to download data when multiple processes (GPUs) are running at once. It uses a file lock so they don't all try to write to the same file simultaneously.
