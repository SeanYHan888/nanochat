"""
LeetCode dataset for coding SFT.
https://huggingface.co/datasets/newfacade/LeetCodeDataset
"""

from datasets import load_dataset
from tasks.common import Task

class LeetCode(Task):
    """
    LeetCode coding problems dataset.
    Contains ~2.3K problems with pre-formatted query/response pairs.
    """

    def __init__(self, split="train", difficulty=None, stop=None, **kwargs):
        super().__init__(**kwargs)
        assert split in ["train", "test"], "LeetCode split must be train|test"
        
        # Load from HuggingFace
        # We use the 'train' split from the dataset as our main source
        # The dataset actually has 'train' and 'test' splits, but we might want to split 'train' further if needed
        self.ds = load_dataset("newfacade/LeetCodeDataset", split=split)
        
        # Optional: Filter by difficulty
        if difficulty:
            assert difficulty in ["Easy", "Medium", "Hard"], "Difficulty must be Easy|Medium|Hard"
            # The dataset has a 'difficulty' column
            self.ds = self.ds.filter(lambda x: x["difficulty"] == difficulty)
        
        # Optional: Limit dataset size
        if stop:
            self.ds = self.ds.select(range(min(stop, len(self.ds))))
        
        self.length = len(self.ds)
    
    def num_examples(self):
        return self.length
    
    def get_example(self, index):
        row = self.ds[index]
        
        # The dataset already has 'query' and 'response' fields that are well-formatted
        # query: "You are an expert Python programmer..." + Problem Description
        # response: Explanation + Code Solution
        
        conversation = {
            "messages": [
                {"role": "user", "content": row["query"]},
                {"role": "assistant", "content": row["response"]}
            ]
        }
        return conversation
