# Deep Dive: `nanochat/gpt.py`

This document provides a detailed explanation of the `nanochat/gpt.py` file, which contains the implementation of the GPT (Generative Pre-trained Transformer) model. This guide is written for an ML beginner.

## 1. Concepts: The Building Blocks

Before diving into the code, let's define the key concepts used in this specific implementation.

*   **Transformer**: The architecture used here. It processes sequences of data (like text) in parallel, using "Attention" to understand relationships between words.
*   **Multi-Head Attention (MHA)**: The core mechanism. It allows the model to focus on different parts of the input sequence simultaneously. "Heads" are like different pairs of eyes looking at the text from different perspectives.
*   **Group-Query Attention (GQA)**: An efficiency trick. Instead of every "query" head having its own "key" and "value" heads, multiple query heads share the same key/value heads. This saves memory and speeds up inference.
*   **Rotary Positional Embeddings (RoPE)**: A way to tell the model the order of words. Instead of adding a fixed vector to each word, we "rotate" the word's vector representation in space based on its position. It generalizes better to longer sequences.
*   **RMSNorm (Root Mean Square Normalization)**: A technique to stabilize training. It normalizes the numbers in the network so they don't get too big or too small. It's a simplified version of LayerNorm.
*   **MLP (Multi-Layer Perceptron)**: The "processing" part of the block. After attention gathers information, the MLP thinks about it. This implementation uses a specific activation function ($ReLU^2$).

## 2. Line-by-Line Analysis

### `__init__` Method (The Setup)

The `__init__` method sets up the blueprint of the model.

```python
class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
```

*   **`nn.ModuleDict`**: This is a container for the layers.
    *   **`wte` (Word Token Embedding)**: `nn.Embedding(vocab_size, n_embd)`. This layer converts integer tokens (like `15496`) into dense vectors (lists of numbers, e.g., length 768).
    *   **`h` (Hidden Layers)**: `nn.ModuleList`. This is a list of `Block` objects. If `n_layer=12`, you have 12 Transformer blocks stacked on top of each other.

```python
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
```

*   **`lm_head` (Language Model Head)**: The final layer. It takes the vector output from the last block and projects it back up to the size of the vocabulary. This gives us the scores (logits) for every possible next word.

```python
        self.rotary_seq_len = config.sequence_len * 10
        head_dim = config.n_embd // config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
```

*   **Rotary Embeddings Setup**:
    *   We pre-calculate the sine and cosine values needed for the rotations.
    *   `register_buffer`: Tells PyTorch these are tensors that should be part of the model state but are *not* learnable parameters (gradients won't update them).

### `forward` Method (The Execution)

The `forward` method defines what happens when data passes through the model.

```python
    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean'):
        B, T = idx.size() # Batch size, Time (sequence length)
```

*   **`idx`**: The input tensor of shape `(Batch, Time)`. It contains integers (tokens).

```python
        # Grab the rotary embeddings...
        cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T]
```

*   **Slicing RoPE**: We grab the pre-computed sine/cosine values corresponding to the current sequence positions.

```python
        # Forward the trunk of the Transformer
        x = self.transformer.wte(idx) # 1. Turn tokens into vectors
        x = norm(x)                   # 2. Normalize
        for block in self.transformer.h:
            x = block(x, cos_sin, kv_cache) # 3. Pass through each Transformer Block
        x = norm(x)                   # 4. Final Normalization
```

*   **The Trunk**: This is the main highway. The input `x` flows through the embedding, then through every block sequentially. Note the `norm` calls; this is "Pre-Norm" architecture (mostly), but here there is an explicit norm after embedding and at the end.

```python
        # Forward the lm_head (compute logits)
        softcap = 15
        if targets is not None:
            # ... Training Mode ...
            logits = self.lm_head(x)
            logits = softcap * torch.tanh(logits / softcap) # Logits Softcap
            loss = F.cross_entropy(...)
            return loss
        else:
            # ... Inference Mode ...
            logits = self.lm_head(x)
            logits = softcap * torch.tanh(logits / softcap)
            return logits
```

*   **Logits Softcap**: `30.0 * torch.tanh(logits / 30.0)`. This squashes the logits so they don't get too huge. This helps stabilize training (prevents loss spikes).
*   **Loss Calculation**: If `targets` are provided (training), it calculates `cross_entropy` loss. This measures how far off the model's prediction was from the actual next token.

## 3. Math-to-Code Explanation

### RMSNorm (Root Mean Square Normalization)

**Code:**
```python
def norm(x):
    return F.rms_norm(x, (x.size(-1),))
```

**Math:**
$$ \text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{n} \sum_{i=1}^{n} x_i^2 + \epsilon}} \cdot \gamma $$
*   **Concept**: It divides the input vector $x$ by its Root Mean Square (RMS). This ensures the vector has a consistent scale (magnitude).
*   **Note**: In this specific implementation, there are **no learnable parameters** (usually there is a scaling factor $\gamma$, but here it's omitted for simplicity).

### MLP Activation ($ReLU^2$)

**Code:**
```python
x = F.relu(x).square()
```

**Math:**
$$ f(x) = (\max(0, x))^2 $$
*   **Concept**: Standard ReLU is just $\max(0, x)$. Squaring it makes it smoother and changes the gradient properties. This is often called "Squared ReLU".

### Rotary Embeddings (RoPE)

**Code:**
```python
y1 = x1 * cos + x2 * sin
y2 = x1 * (-sin) + x2 * cos
```

**Math:**
This implements a 2D rotation matrix application:
$$ \begin{pmatrix} y_1 \\ y_2 \end{pmatrix} = \begin{pmatrix} \cos \theta & \sin \theta \\ -\sin \theta & \cos \theta \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} $$
*   **Concept**: It rotates pairs of numbers in the vector by an angle $\theta$ which depends on the position in the sequence. This allows the attention mechanism to "know" the relative distance between tokens just by comparing their angles.

### Attention (Scaled Dot-Product)

**Code:**
```python
y = F.scaled_dot_product_attention(q, k, v, is_causal=True, ...)
```

**Math:**
$$ \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V $$
*   **$Q$ (Query)**: What I'm looking for.
*   **$K$ (Key)**: What I contain.
*   **$V$ (Value)**: What I will pass on if I'm chosen.
*   **$QK^T$**: Dot product. Measures similarity. "How much does this Query match this Key?"
*   **$\sqrt{d_k}$**: Scaling factor to prevent gradients from vanishing/exploding.
*   **Softmax**: Converts scores into probabilities (sum to 1).
*   **Is Causal**: Ensures we only look at *past* tokens, not future ones (cheating).
