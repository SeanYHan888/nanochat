# Training Loop Explanation: `scripts/base_train.py`

This document breaks down the `scripts/base_train.py` file, which is the engine room where the model actually learns.

## Section 1: The Setup

Before the loop starts, we need to prepare the environment.

### 1. Configuration and Initialization

```python
# User settings
device_type = "" # cuda|cpu|mps
depth = 20
# ...
exec(open(os.path.join('nanochat', 'configurator.py')).read())
```

*   **Settings**: The script starts with a bunch of variables (hyperparameters) like `depth` (model size), `learning_rate`, etc.
*   **Configurator**: The `exec(...)` line is a trick to allow you to override these settings from the command line (e.g., `python base_train.py --depth=12`).

### 2. Distributed Data Parallel (DDP)

```python
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
```

*   **DDP**: If you have multiple GPUs (e.g., 8x H100s), they need to coordinate. This function sets that up.
*   **Rank**: Each GPU is assigned a "rank" (ID). Rank 0 is the "master" that usually handles logging and saving.

### 3. Model & Optimizer

```python
model = GPT(model_config)
model.to_empty(device=device)
# ...
optimizers = model.setup_optimizers(...)
```

*   **Model**: We create the GPT model structure.
*   **Optimizers**: We set up *two* optimizers here:
    *   **AdamW**: For embeddings and the final layer.
    *   **Muon**: A special optimizer for the massive internal matrix multiplications (linear layers).

## Section 2: The Loop (Crucial)

This is where the magic happens. The code enters a `while True` loop that runs for a specific number of steps.

### 1. The Forward Pass

```python
    for micro_step in range(grad_accum_steps):
        with autocast_ctx:
            loss = model(x, y)
```

*   **`grad_accum_steps`**: To simulate a huge batch size (e.g., 0.5M tokens) on limited GPU memory, we split it into smaller "micro-batches". We run the model multiple times and accumulate the gradients before updating the weights.
*   **`autocast_ctx`**: This enables **Mixed Precision**. It runs some operations in `bfloat16` (faster, less memory) and keeps others in `float32` (more precise).
*   **`model(x, y)`**: This calls the `forward` method in `gpt.py`. It predicts the next token for input `x` and compares it to the target `y` to calculate the **Loss**.

### 2. The Backward Pass (Gradient Calculation)

```python
        loss = loss / grad_accum_steps
        loss.backward()
```

*   **Normalization**: Since we are summing gradients over multiple micro-steps, we divide the loss by the number of steps to keep the scale correct.
*   **`loss.backward()`**: This is **Backpropagation**. PyTorch traverses the graph backwards from the loss to every parameter, calculating how much each parameter contributed to the error (the gradient).

### 3. Optimizer Step (Weight Update)

```python
    # Gradient Clipping
    grad_norm_tensor = torch.nn.utils.clip_grad_norm_(orig_model.parameters(), grad_clip)

    # Step the optimizers
    for opt in optimizers:
        opt.step()
    model.zero_grad(set_to_none=True)
```

*   **Gradient Clipping**: If gradients get too huge (exploding gradients), they can break the training. This caps them at a maximum value (`grad_clip`).
*   **`opt.step()`**: The optimizers look at the gradients and nudge the model's weights in the opposite direction of the error. This makes the model slightly better.
*   **`zero_grad`**: We must clear the gradients before the next step, otherwise they would keep adding up forever.

## Section 3: Housekeeping

Training isn't just about the loop; we need to check progress and save our work.

### 1. Evaluation

```python
    if last_step or step % eval_every == 0:
        model.eval()
        # ... calculate validation loss ...
        model.train()
```

*   **`eval_every`**: We don't check the test score every step (too slow). We do it periodically (e.g., every 250 steps).
*   **`model.eval()`**: Switches the model to "evaluation mode" (disables things like Dropout if used).
*   **`evaluate_bpb`**: Calculates "Bits Per Byte", a metric for how well the model compresses (predicts) the validation data.

### 2. Checkpointing

```python
    if last_step or (step > 0 and step % save_every == 0):
        save_checkpoint(...)
```

*   **`save_checkpoint`**: Saves the model's weights (`state_dict`) and the optimizer state to disk.
*   **Why?**: If the machine crashes, we can resume from here. Also, this allows us to use the trained model later!
