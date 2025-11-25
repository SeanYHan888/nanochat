# Fine-Tuning Plan: Improving Coding Ability with LeetCode Dataset

This document outlines a detailed plan to fine-tune the nanochat model to improve its coding ability using the [LeetCode Dataset](https://huggingface.co/datasets/newfacade/LeetCodeDataset).

## Overview

We will create a new SFT (Supervised Fine-Tuning) training run that focuses specifically on coding problems. The approach follows the existing nanochat SFT pattern but uses LeetCode problems instead of general chat.

## Step 1: Dataset Structure (Verified)

The LeetCode dataset has been inspected and contains the following key fields:

**Available Fields:**
- `task_id`: Problem identifier (e.g., "two-sum")
- `question_id`: Numeric problem ID
- `difficulty`: "Easy", "Medium", or "Hard"
- `tags`: List of algorithmic topics (e.g., ["Array", "Hash Table"])
- `problem_description`: Full problem statement
- `starter_code`: Function template/signature
- `query`: **Pre-formatted user prompt** ("You are an expert Python programmer...")
- `response`: **Pre-formatted solution with explanation**
- `test`: Python test function to validate solutions
- `input_output`: Example test cases as list of dicts
- `entry_point`: Function name to call (e.g., "Solution().twoSum")

**Key Insight:** The dataset already has high-quality `query` and `response` fields! This means we don't need to manually format prompts - we can use them directly.

**Dataset Splits:**
- `train`: Main training set (~2,300+ problems)
- `test`: Held-out test set

**Size Considerations:**
- Total problems: ~2,300 in train split
- Recommended: Use 3,000-5,000 examples (subset or combine splits)

## Step 2: Create a Task Definition File

Create a new file: `tasks/leetcode.py`

**Simplified Implementation** (using pre-formatted data):

```python
from datasets import load_dataset
from tasks.common import Task

class LeetCode(Task):
    """LeetCode coding problems dataset"""
    
    def __init__(self, split="train", difficulty=None, stop=None, **kwargs):
        super().__init__(**kwargs)
        assert split in ["train", "test"], "LeetCode split must be train|test"
        
        # Load from HuggingFace
        self.ds = load_dataset("newfacade/LeetCodeDataset", split=split)
        
        # Optional: Filter by difficulty
        if difficulty:
            assert difficulty in ["Easy", "Medium", "Hard"]
            self.ds = self.ds.filter(lambda x: x["difficulty"] == difficulty)
        
        # Optional: Limit dataset size
        if stop:
            self.ds = self.ds.select(range(min(stop, len(self.ds))))
        
        self.length = len(self.ds)
    
    def num_examples(self):
        return self.length
    
    def get_example(self, index):
        row = self.ds[index]
        # Use pre-formatted query and response
        conversation = {
            "messages": [
                {"role": "user", "content": row["query"]},
                {"role": "assistant", "content": row["response"]}
            ]
        }
        return conversation
```

**Key Features:**
- Uses existing `query`/`response` fields (no manual formatting needed)
- Optional difficulty filtering (`difficulty="Easy"`)
- Optional size limiting (`stop=5000`)
- Follows the same interface as other tasks

## Step 3: Understand the Conversation Format

The dataset's `query` and `response` fields are already well-formatted. Here's what they look like:

**Example (Two Sum problem):**

```json
{
  "messages": [
    {
      "role": "user",
      "content": "You are an expert Python programmer. You will be given a question (problem specification) and you need to answer with the correct code.\n\n### Question:\nGiven an array of integers nums and an integer target, return indices of the two numbers such that they add up to target...\n\n[Example test cases included]\n\nSolve the problem and provide your solution."
    },
    {
      "role": "assistant",
      "content": "To solve this problem efficiently, we can use a hash map...\n\n```python\nclass Solution:\n    def twoSum(self, nums: List[int], target: int) -> List[int]:\n        seen = {}\n        for i, num in enumerate(nums):\n            complement = target - num\n            if complement in seen:\n                return [seen[complement], i]\n            seen[num] = i\n```\n\nExplanation: [detailed explanation of approach]"
    }
  ]
}
```

**What's good about this format:**
- ✅ Professional prompt ("You are an expert Python programmer")
- ✅ Clear problem statement
- ✅ Solution includes both code AND explanation
- ✅ Proper markdown formatting with code blocks
- ✅ Ready to use - no preprocessing needed

## Step 4: Integrate into Training Script

Modify `scripts/chat_sft.py`:

```python
# Add import
from tasks.leetcode import LeetCode

# Update TaskMixture (around line 84)
train_ds = TaskMixture([
    ARC(subset="ARC-Easy", split="train"),           # 2.3K reasoning
    ARC(subset="ARC-Challenge", split="train"),      # 1.1K reasoning
    GSM8K(subset="main", split="train"),             # 8K math
    SmolTalk(split="train", stop=10_000),            # 10K chat
    CustomJSON(filepath=identity_conversations_filepath),  # 1K identity
    SimpleSpelling(size=300, split="train"),         # 300 spelling
    SpellingBee(size=300, split="train"),            # 300 counting
    
    # NEW: Add LeetCode problems (Conservative Strategy)
    LeetCode(split="train", difficulty="Easy", stop=1000),    # 1K easy coding
    LeetCode(split="train", difficulty="Medium", stop=2000),  # 2K medium coding
])
```

**Chosen Strategy: Conservative (Option A)**

This balanced approach adds coding ability without overwhelming the model:
- **1,000 Easy problems** - Build fundamentals
- **2,000 Medium problems** - Develop problem-solving skills
- **Skip Hard problems** - Avoid complexity beyond model capacity
- **Total coding**: ~3K / ~26K total = **~12% of training data**

**Why this works:**
- ✅ Maintains balance with other skills (reasoning, math, chat)
- ✅ Focuses on problems the model can realistically solve
- ✅ Leaves room to add more examples in future iterations
- ✅ Easy/Medium problems cover 80% of real-world coding tasks

## Step 5: Create Dual Coding Evaluation System

We will implement **both** evaluation methods for comprehensive assessment:

### 5.1: LeetCode Evaluation (Training Distribution)

Create `tasks/leetcode_eval.py`:

```python
from datasets import load_dataset
import re

def extract_code_from_markdown(text):
    """Extract Python code from markdown code blocks"""
    # Match ```python ... ``` blocks
    pattern = r'```python\n(.*?)\n```'
    matches = re.findall(pattern, text, re.DOTALL)
    return matches[0] if matches else text

def evaluate_leetcode_pass_at_1(model, tokenizer, engine, max_problems=100):
    """
    Evaluate model on LeetCode test problems using provided test cases
    """
    ds = load_dataset("newfacade/LeetCodeDataset", split="test")
    ds = ds.select(range(min(max_problems, len(ds))))
    
    passed = 0
    total = 0
    
    for example in ds:
        # Generate solution from model
        prompt = example["query"]
        response = engine.generate(prompt, max_tokens=512, temperature=0)
        
        # Extract code from response
        code = extract_code_from_markdown(response)
        
        # Run the test
        try:
            # Execute the solution and test
            exec(code, globals())
            exec(example["test"], globals())
            check(eval(example["entry_point"]))
            passed += 1
        except Exception as e:
            # Test failed
            pass
        
        total += 1
    
    return passed / total if total > 0 else 0.0
```

### 5.2: HumanEval Evaluation (Standard Benchmark)

The `tasks/humaneval.py` likely already exists in the codebase. If not, create it:

```python
# tasks/humaneval.py
from human_eval.data import read_problems
from human_eval.evaluation import evaluate_functional_correctness

def evaluate_humaneval(model, tokenizer, engine, num_samples=1):
    """
    Evaluate on HumanEval benchmark
    """
    problems = read_problems()
    # Generate completions for each problem
    # Run test cases
    # Return pass@k metric
    # (Implementation depends on existing infrastructure)
    pass
```

### 5.3: Integrate into Training Script

Update `scripts/chat_sft.py` around line 200:

```python
# Import the evaluation functions
from tasks.leetcode_eval import evaluate_leetcode_pass_at_1
from tasks.humaneval import evaluate_humaneval

# In the evaluation block
if last_step or (step > 0 and step % eval_metrics_every == 0):
    model.eval()
    metrics = {}
    with torch.no_grad(), autocast_ctx:
        # Existing evaluations
        metrics["mmlu_acc"] = run_chat_eval("MMLU", model, tokenizer, engine, 
                                            batch_size=device_batch_size*2, 
                                            max_problems=eval_metrics_max_problems)
        metrics["arc_easy_acc"] = run_chat_eval("ARC-Easy", model, tokenizer, engine,
                                                 batch_size=device_batch_size*2,
                                                 max_problems=eval_metrics_max_problems)
        
        # NEW: Coding evaluations
        metrics["leetcode_pass@1"] = evaluate_leetcode_pass_at_1(
            model, tokenizer, engine, max_problems=100
        )
        metrics["humaneval_pass@1"] = evaluate_humaneval(
            model, tokenizer, engine, num_samples=1
        )
    
    metrics_str = ', '.join(f'{k}: {v:.6f}' for k, v in metrics.items())
    print0(f"Step {step:05d} | {metrics_str}")
    wandb_run.log({"step": step, **metrics})
    model.train()
```

### Why Both Evaluations?

| Metric | Purpose | Advantage |
|--------|---------|-----------|
| **LeetCode pass@1** | Tests on same distribution as training | - Shows if model learned LeetCode patterns<br>- Quick to run (100 problems)<br>- Uses built-in test cases |
| **HumanEval pass@1** | Industry-standard benchmark | - Comparable to other published models<br>- Tests generalization beyond training<br>- Well-established baseline (~10-30% for small models) |

**Expected Results:**
- **Before SFT**: LeetCode ~5%, HumanEval ~2%
- **After SFT**: LeetCode ~15-25%, HumanEval ~8-15% (conservative estimate)

## Step 6: Run the Training

Add coding to the existing mix:

```bash
torchrun --standalone --nproc_per_node=8 -m scripts.chat_sft \
  --num_epochs=1 \
  --run=coding_sft_v1
```

## Step 7: Hyperparameter Suggestions

Based on the existing SFT script:

```python
num_epochs = 1              # One pass is usually enough
device_batch_size = 4       # Adjust based on GPU memory
target_examples_per_step = 32  # Keep consistent
init_lr_frac = 0.02         # Start with low LR (we're fine-tuning)
```

**Why these values?**
- Code problems are longer → smaller batch size
- We want to avoid catastrophic forgetting → low learning rate
- One epoch prevents overfitting on specific problems

## Step 8: Validation & Testing

**During training:**
- Monitor validation loss
- Track coding benchmark scores (HumanEval, MBPP)

**After training:**
- Test on held-out LeetCode problems
- Test on real coding tasks
- Compare against the base model

## Step 9: Iteration & Improvement

**If the model is not improving:**
1. Check data formatting (most common issue)
2. Increase learning rate slightly
3. Train for more epochs
4. Add more diverse coding problems

**If the model forgets other skills:**
1. Reduce the proportion of LeetCode in the mix
2. Add more general chat examples
3. Decrease learning rate

## Implementation Checklist

- [x] Inspect LeetCode dataset schema (verified: has query/response fields)
- [ ] Create `tasks/leetcode.py` with difficulty filtering **and basic hygiene**
    - [ ] Drop rows missing `query` or `response`
    - [ ] Dedupe by `question_id` / `task_id`
    - [ ] Truncate overly long prompt/response pairs to fit SFT context
- [ ] Test with 10 examples manually
    ```python
    from tasks.leetcode import LeetCode
    ds = LeetCode(split="train", difficulty="Easy", stop=10)
    print(ds.get_example(0))
    ```
- [ ] Integrate into `scripts/chat_sft.py`
    - [ ] Add import
    - [ ] Add to TaskMixture (3K problems recommended)
    - [ ] Optionally use a short `TaskSequence` warmup on Easy-only before mixing Easy+Medium
- [ ] Create `tasks/leetcode_eval.py` (optional but recommended)
    - [ ] Reuse `extract_program`-style code block parsing from `tasks/humaneval.py`
    - [ ] Run code via `nanochat.execution.execute_code` (sandboxed) instead of raw `exec`
    - [ ] Report both `pass@1` and execution errors/timeouts
    - [ ] Add to eval metrics in chat_sft.py
- [ ] Wire optional post-run HumanEval check into `speedrun.sh` comments/flow (documented invocation)
- [ ] Guard `@torch.compile` in `nanochat/adamw.py` and `nanochat/muon.py` with a `maybe_compile` helper for Python 3.14+ compatibility
- [ ] Ensure `rustbpe` is built (`maturin develop`) and tokenizer vocab matches training before SFT
- [ ] Run test training (1 GPU, small dataset)
    ```bash
    python -m scripts.chat_sft --num_iterations=100
    ```
- [ ] Verify conversation formatting is correct
- [ ] Run full training on 8 GPUs
    ```bash
    torchrun --standalone --nproc_per_node=8 -m scripts.chat_sft \
      --num_epochs=1 --run=coding_sft_v1
    ```
- [ ] Evaluate results
    - [ ] Check validation loss
    - [ ] Test on sample problems manually
    - [ ] Run LeetCode pass@1 if implemented
- [ ] Iterate on hyperparameters if needed
    - [ ] Adjust num_epochs (try 2-3 if underfitting)
    - [ ] Adjust difficulty mix
    - [ ] Adjust total coding examples

## Additional Improvements

- **Prompt consistency:** Inject a shared coding system prompt (e.g., “You are an expert coding assistant; return a single ```python``` block without extra text.”) to make completions easier to parse/evaluate.
- **Length controls:** Enforce a max combined token/char budget per LeetCode example (prompt + response) and drop/trim outliers; coding samples are long.
- **Sampling balance:** If using a flat `TaskMixture`, set explicit weights so coding is ~10–15% of tokens; or warm up with a short Easy-only `TaskSequence` then mix Easy+Medium.
- **Eval robustness:** Use temperature 0, fixed max_tokens, and log failing prompts/outputs. Keep a 5-problem smoke test before full eval. Reuse the HumanEval parsing/sandbox path to avoid eval drift.
- **Safety:** The execution helper already sandboxes; keep disallowing network/file writes and log exceptions separately from test failures.
- **Offline/cache:** Allow a `--leetcode_local` path override and/or pre-cache HF dataset so training/eval works without live downloads.
- **Training stability:** Since coding sequences are longer, consider slightly lower LR or more grad accumulation, and track both coding metrics plus validation loss at a steady cadence.
- **Runtime quirks:** Wrap any `torch.compile` usage with a `maybe_compile` helper to stay compatible with Python 3.14+; confirm `rustbpe` is built before SFT to avoid tokenizer crashes.

## Expected Timeline

- **Implementation**: 2-3 hours
- **Test run (small dataset)**: 30 minutes
- **Full training**: 2-4 hours (depends on dataset size)
- **Evaluation**: 1 hour

## Resources Needed

- 1x 8xH100 GPU node (or equivalent)
- ~$50-100 for compute (assuming 3-4 hour run)
- HuggingFace datasets library
- Existing SFT checkpoint (mid-trained model)
