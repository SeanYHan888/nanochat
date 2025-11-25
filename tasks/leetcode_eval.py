"""
LeetCode evaluation task.
Uses the same sandboxed execution path as HumanEval via nanochat.execution.execute_code.
"""

from typing import Optional

from datasets import load_dataset

from nanochat.execution import execute_code
from tasks.common import Task
from tasks.humaneval import extract_imports, extract_program


def _maybe_load_dataset(split: str, local_path: str):
    if local_path:
        return load_dataset(local_path, split=split)
    return load_dataset("newfacade/LeetCodeDataset", split=split)


class LeetCodeEval(Task):
    """
    Generative eval on LeetCode problems using provided test harness.
    """

    def __init__(
        self,
        split: str = "test",
        difficulty: Optional[str] = None,
        stop: Optional[int] = None,
        local_path: str = "",
        max_chars: Optional[int] = 8000,
        system_prompt: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        assert split in ["train", "test"], "LeetCode eval split must be train|test"
        if difficulty:
            assert difficulty in ["Easy", "Medium", "Hard"], "LeetCode difficulty must be Easy|Medium|Hard"

        ds = _maybe_load_dataset(split, local_path)
        ds = ds.filter(lambda x: bool(x.get("query")) and bool(x.get("response")) and bool(x.get("test")) and bool(x.get("entry_point")))

        if difficulty:
            ds = ds.filter(lambda x: x["difficulty"] == difficulty)
        if stop:
            ds = ds.select(range(min(stop, len(ds))))

        self.ds = ds
        self.length = len(self.ds)
        self.max_chars = max_chars
        self.system_prompt = system_prompt

    @property
    def eval_type(self):
        return "generative"

    def num_examples(self):
        return self.length

    def get_example(self, index):
        row = self.ds[index]
        query = row["query"]
        response = row["response"]

        if self.max_chars:
            query = query[: self.max_chars]
            response = response[: self.max_chars]

        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": query})
        messages.append({"role": "assistant", "content": response})
        conversation = {
            "messages": messages,
            "entry_point": row["entry_point"],
            "test": row["test"],
        }
        return conversation

    def evaluate(self, conversation, completion):
        # Reuse HumanEval helpers for consistent parsing and import handling
        messages = conversation["messages"]
        prompt_message = messages[0]
        if prompt_message["role"] == "system" and len(messages) > 1:
            prompt_message = messages[1]
        imports = extract_imports(prompt_message["content"])
        completion_code = extract_program(completion)
        program = (
            imports
            + "\n\n"
            + completion_code
            + "\n\n"
            + conversation["test"]
            + "\n"
            + f"check({conversation['entry_point']})"
        )
        result = execute_code(program)
        return result.success
