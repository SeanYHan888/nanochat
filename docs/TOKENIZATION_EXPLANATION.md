# Tokenization Explanation: How Text Becomes Numbers

This document explains the tokenization pipeline in `nanochat`. It covers the concepts, how we build the vocabulary (`scripts/tok_train.py`), and how we use it (`nanochat/tokenizer.py`).

## 1. Concepts

### What is Byte Pair Encoding (BPE)?

Computers cannot process raw text directly; they need numbers. **Tokenization** is the process of converting text into a sequence of integers (tokens).

**Byte Pair Encoding (BPE)** is a smart way to do this. Instead of just mapping every character to a number (which makes sequences too long) or every word to a number (which makes the vocabulary too huge), BPE finds a middle ground.

1.  **Start with bytes**: It treats every byte (character) as a token.
2.  **Find pairs**: It looks at the entire training dataset and finds the most frequent *pair* of tokens (e.g., "t" and "h" often appear together as "th").
3.  **Merge**: It creates a new token for that pair ("th").
4.  **Repeat**: It keeps doing this—finding the next most frequent pair and merging them—until it reaches a desired vocabulary size (e.g., 65,536 tokens).

**Result**: Common words like "the" become single tokens. Rare words are broken down into smaller chunks. This is efficient and can handle any text.

### Why Rust (`rustbpe`)?

You will notice we use a custom extension called `rustbpe`.

*   **Performance**: Training a BPE tokenizer involves scanning through billions of characters and counting pairs. Python is too slow for this. Rust is a systems programming language that runs extremely fast (comparable to C++).
*   **Efficiency**: By writing the heavy-lifting code in Rust and calling it from Python, we get the best of both worlds: Python's ease of use and Rust's speed.
*   **Inference**: For *using* the tokenizer (encoding/decoding), we use `tiktoken` (from OpenAI), which is also written in Rust and is incredibly fast.

## 2. `scripts/tok_train.py` (The Setup)

This script is responsible for learning the vocabulary from raw text.

### Vocabulary Creation Process

1.  **Data Loading**: It reads text from the Parquet files.
2.  **Training**: It feeds this text to the Rust BPE trainer.
3.  **Saving**: It saves the learned vocabulary to disk so we can use it later.

### Line-by-Line Analysis

**Data Loading:**

```python
def text_iterator():
    # ...
    for batch in parquets_iter_batched(split="train"):
        for doc in batch:
            # ... (cropping logic) ...
            yield doc_text
```

*   `parquets_iter_batched`: This function (from `dataset.py`) streams text data from our downloaded files. We don't load everything into RAM at once; we stream it.
*   `yield doc_text`: This makes `text_iterator` a Python *generator*. It hands over one document at a time to the trainer.

**Training:**

```python
tokenizer = RustBPETokenizer.train_from_iterator(text_iter, args.vocab_size)
```

*   `RustBPETokenizer.train_from_iterator`: This is the bridge. It takes our Python generator (`text_iter`) and passes the data into the compiled Rust code.
*   `args.vocab_size`: The target number of tokens (e.g., 65,536). The Rust code will keep merging pairs until it hits this limit.

## 3. `nanochat/tokenizer.py` (The Usage)

This file defines the `RustBPETokenizer` class, which we use during training and inference to convert between text and numbers.

### Special Tokens

```python
SPECIAL_TOKENS = [
    "<|bos|>",          # Beginning of Sequence
    "<|user_start|>",   # Start of a user message
    "<|user_end|>",     # End of a user message
    # ...
]
```

*   **Handling**: These are tokens that don't represent normal text. They are control signals.
*   **In Code**: The tokenizer ensures these specific strings are mapped to unique IDs that never appear in normal text. This allows the model to distinguish between "user said something" and the text "user said something".

### `encode` Method (Text -> Integers)

```python
    def encode(self, text, prepend=None, append=None, num_threads=8):
        # ...
        if isinstance(text, str):
            ids = self.enc.encode_ordinary(text)
            if prepend is not None:
                ids.insert(0, prepend_id)
            if append is not None:
                ids.append(append_id)
        # ...
        return ids
```

1.  **`self.enc.encode_ordinary(text)`**: This calls the underlying `tiktoken` (Rust) object. It splits the string according to the BPE rules we learned and returns a list of integers.
2.  **`prepend` / `append`**: We often need to add special tokens (like `<|bos|>`) to the start or end of a sequence. This method handles that convenience.

### `decode` Method (Integers -> Text)

```python
    def decode(self, ids):
        return self.enc.decode(ids)
```

*   **Simple Wrapper**: It just calls the Rust object's `decode` method. It takes a list of integers and stitches them back together into a string.

### Interface with Rust

```python
class RustBPETokenizer:
    def __init__(self, enc, bos_token):
        self.enc = enc  # This is the tiktoken.Encoding object
```

*   The `self.enc` object is the compiled Rust object (from the `tiktoken` library).
*   All the heavy lifting (`encode_ordinary`, `decode`) is delegated to `self.enc`. Python just acts as a friendly wrapper to make it easy to use.
