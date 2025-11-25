# Nanochat Codebase Overview for ML Beginners

Welcome! This document provides a high-level map of the `nanochat` repository. It is designed to help you understand how the project is organized and how data flows through the system to train a Large Language Model (LLM).

## 1. Folder Structure

Here is a breakdown of the key directories and files you should care about:

- **`nanochat/`**: This is the heart of the library. It contains the core Python code for the model and utilities.
    - **`gpt.py`**: **The Brain.** Defines the GPT model architecture (the Neural Network).
    - **`dataset.py`**: Handles downloading and reading raw text data (Parquet files).
    - **`dataloader.py`**: Handles loading data, tokenizing it, and serving it in batches to the training loop.
    - **`tokenizer.py`**: Manages the vocabulary and converts text <-> numbers (tokens).
    - **`engine.py`**: Efficient inference engine for generating text.
    - **`muon.py` / `adamw.py`**: Custom optimizers used to update the model's weights during training.

- **`scripts/`**: Contains executable scripts to run different stages of the pipeline.
    - **`base_train.py`**: **The Gym.** The main script for pre-training the base model.
    - **`chat_sft.py`**: Script for Supervised Fine-Tuning (teaching the model to chat).
    - **`chat_web.py`**: Runs a web server to talk to your trained model.

- **`tasks/`**: Defines evaluation tasks (like solving math problems or coding) to test the model's intelligence.

- **`rustbpe/`**: A high-performance tokenizer trainer written in Rust. You generally don't need to touch this unless you are modifying how the vocabulary is built.

## 2. Data Flow: From Raw Text to Trained Model

How does a folder of text files become a chatbot? Here is the pipeline:

1.  **Raw Data (`dataset.py`)**:
    - The process starts with raw text data, stored in **Parquet files** (a compressed column-oriented format).
    - `dataset.py` downloads these files from the internet (HuggingFace) and provides a way to read raw text strings from them.

2.  **Tokenization (`tokenizer.py` & `dataloader.py`)**:
    - Computers don't understand text; they understand numbers.
    - The **Tokenizer** breaks text into small chunks called "tokens" (e.g., "hello" -> `15496`).
    - `dataloader.py` reads text from `dataset.py`, uses the tokenizer to convert it into integers, and chunks these integers into sequences (e.g., 1024 tokens long).

3.  **Batching (`dataloader.py`)**:
    - The data loader groups these sequences into **batches** (e.g., 32 sequences at a time) to feed into the GPU efficiently.

4.  **Model Forward Pass (`gpt.py`)**:
    - The **GPT model** takes a batch of token integers as input.
    - It processes them through layers of "Attention" and "MLPs" (Multi-Layer Perceptrons).
    - It outputs **Logits**, which represent the probability of the *next* token in the sequence.

5.  **Training Loop (`scripts/base_train.py`)**:
    - This script orchestrates the whole show.
    - It asks the `dataloader` for a batch.
    - It feeds the batch to `gpt.py` to get logits.
    - It compares the model's prediction with the *actual* next token to calculate the **Loss** (error).
    - It uses **Optimizers** (`muon.py`, `adamw.py`) to slightly adjust the model's weights to reduce the error.
    - This repeats for thousands of steps until the model gets good at predicting the next word.

## 3. Key File Responsibilities

If you want to modify...

| Component | File to Edit | Description |
| :--- | :--- | :--- |
| **Data Processing** | `nanochat/dataset.py` | Change where data comes from or how raw files are read. |
| | `nanochat/dataloader.py` | Change how data is batched, shuffled, or tokenized during training. |
| | `nanochat/tokenizer.py` | Change the vocabulary or how text is split into tokens. |
| **Model Architecture** | `nanochat/gpt.py` | **Start here!** Modify the Neural Network layers, attention mechanism, or dimensions. |
| **Training Logic** | `scripts/base_train.py` | Change the training loop, hyperparameters (learning rate, batch size), or logging. |
| **Optimization** | `nanochat/muon.py` | Modify the specific optimization algorithm used for linear layers. |
