"""
LeetCode coding problems for SFT.
Includes basic hygiene (dedupe, drop missing, optional truncation) and optional local caching.
"""

from typing import Optional

from datasets import load_dataset

from tasks.common import Task


def _maybe_load_dataset(split: str, local_path: str):
    if local_path:
        return load_dataset(local_path, split=split)
    return load_dataset("newfacade/LeetCodeDataset", split=split)


def _truncate(text: str, max_chars: int) -> str:
    if max_chars is None or len(text) <= max_chars:
        return text
    return text[:max_chars]


class LeetCode(Task):
    """
    LeetCode coding problems for SFT training.
    Uses existing query/response fields and optional difficulty filtering.
    """

    def __init__(
        self,
        split: str = "train",
        difficulty: Optional[str] = None,
        stop: Optional[int] = None,
        local_path: str = "",
        max_chars: Optional[int] = 8000,
        system_prompt: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        assert split in ["train", "test"], "LeetCode split must be train|test"
        if difficulty:
            assert difficulty in ["Easy", "Medium", "Hard"], "LeetCode difficulty must be Easy|Medium|Hard"

        ds = _maybe_load_dataset(split, local_path)

        # Drop rows missing required fields
        ds = ds.filter(lambda x: bool(x.get("query")) and bool(x.get("response")))

        # Dedupe by question_id or task_id
        seen = set()

        def _dedupe(x):
            key = x.get("question_id") or x.get("task_id")
            if key in seen:
                return False
            seen.add(key)
            return True

        ds = ds.filter(_dedupe)

        # Filter difficulty
        if difficulty:
            ds = ds.filter(lambda x: x["difficulty"] == difficulty)

        # Optional stop
        if stop:
            ds = ds.select(range(min(stop, len(ds))))

        self.ds = ds
        self.length = len(self.ds)
        self.max_chars = max_chars
        self.system_prompt = system_prompt

    def num_examples(self):
        return self.length

    def get_example(self, index):
        row = self.ds[index]
        user_content = _truncate(row["query"], self.max_chars)
        assistant_content = _truncate(row["response"], self.max_chars)

        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": assistant_content})

        conversation = {
            "messages": messages,
        }
        return conversation
