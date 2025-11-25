# Project Plan: Coding SFT Implementation (Greenfield Rewrite)

## 1. Objective
Enhance the `nanochat` model's coding capabilities by implementing Supervised Fine-Tuning (SFT) using the LeetCode dataset. This involves creating a new task definition, implementing robust evaluation logic, and integrating these components into the existing training pipeline.

## 2. Architecture & Design

### 2.1 Dataset
*   **Source**: `newfacade/LeetCodeDataset` (HuggingFace).
*   **Fields Used**: `query` (prompt), `response` (solution), `test` (test cases), `entry_point` (function name).
*   **Strategy**: "Conservative" mix to balance coding proficiency with general chat ability.
    *   **Easy Problems**: ~1,000 examples.
    *   **Medium Problems**: ~2,000 examples.
    *   **Hard Problems**: Excluded for initial iteration to prevent overfitting/confusion.

### 2.2 Components
1.  **Task Definition (`tasks/leetcode.py`)**:
    *   Inherits from `Task` base class.
    *   Handles dataset loading, filtering (by difficulty), and formatting.
    *   Exposes data as standard conversation format (`messages` list).

2.  **Evaluation Logic (`tasks/leetcode_eval.py`)**:
    *   **Metric**: `pass@1` (Percentage of problems where the generated solution passes all test cases).
    *   **Mechanism**:
        *   Extract code block from model output.
        *   Execute code in a controlled environment (using `exec`).
        *   Run provided test cases against the solution.
    *   **Safety**: Execution happens locally; ensure basic sandboxing or awareness of risks.

3.  **Pipeline Integration (`scripts/chat_sft.py`)**:
    *   Register `LeetCode` task in the `TaskMixture`.
    *   Add `leetcode_pass@1` to the evaluation loop.
    *   Add `HumanEval` (existing task) as a secondary benchmark.

## 3. Implementation Steps

### Phase 1: Task Implementation
1.  **Create `tasks/leetcode.py`**:
    *   Implement `__init__` to load `newfacade/LeetCodeDataset`.
    *   Implement `get_example(index)` to format `query`/`response` into user/assistant messages.
    *   Add filtering logic for `difficulty` (Easy/Medium/Hard).

2.  **Create `tasks/leetcode_eval.py`**:
    *   Implement `extract_code_from_markdown(text)` regex helper.
    *   Implement `evaluate_leetcode_pass_at_1(model, tokenizer, engine)`:
        *   Loop through test set.
        *   Generate solutions (greedy decoding).
        *   Execute and validate using dataset's `test` and `entry_point` fields.

### Phase 2: Integration
3.  **Modify `scripts/chat_sft.py`**:
    *   Import `LeetCode` and evaluation functions.
    *   Update `train_ds` (TaskMixture) to include `LeetCode(difficulty="Easy")` and `LeetCode(difficulty="Medium")`.
    *   Update `run_eval` loop to include `leetcode_pass@1` and `HumanEval`.

4.  **Update `speedrun.sh`**:
    *   Add comments reflecting the new data mix.
    *   Add an explicit `torchrun` command for `HumanEval` post-training to verify generalization.

### Phase 3: Technical Considerations & Fixes
5.  **Environment Compatibility**:
    *   **Python 3.14+ Support**: If running on newer Python versions, `torch.compile` may fail.
    *   **Fix**: Wrap `@torch.compile` decorators in `nanochat/muon.py` and `nanochat/adamw.py` with a `maybe_compile` helper that catches `RuntimeError`.

6.  **Tokenizer**:
    *   Ensure `rustbpe` is built (`maturin develop`).
    *   Ensure tokenizer is trained on sufficient data before SFT (vocab size mismatch can crash validation).

## 4. Verification Plan
*   **Unit Test**: Run a short training loop (10 steps) with a dummy model to verify pipeline integrity.
*   **Evaluation Check**: Ensure `pass@1` logic catches syntax errors and correct solutions properly.
*   **Full Run**: Execute `speedrun.sh` and monitor `leetcode_pass@1` vs. `val_loss`.

## 5. Success Metrics
*   **Functional**: Training completes without error.
*   **Performance**:
    *   Non-zero `leetcode_pass@1` score (demonstrates learning).
    *   Positive `HumanEval` score (demonstrates generalization).
