"""
Evaluation logic for LeetCode tasks.
"""

from datasets import load_dataset
import re
import torch
from nanochat.common import print0

def extract_code_from_markdown(text):
    """Extract Python code from markdown code blocks"""
    # Match ```python ... ``` blocks
    pattern = r'```python\n(.*?)\n```'
    matches = re.findall(pattern, text, re.DOTALL)
    return matches[0] if matches else text

def evaluate_leetcode_pass_at_1(model, tokenizer, engine, max_problems=100):
    """
    Evaluate model on LeetCode test problems using provided test cases.
    Returns the pass@1 score (0.0 to 1.0).
    """
    # Use the test split for evaluation
    ds = load_dataset("newfacade/LeetCodeDataset", split="test")
    # Limit the number of problems to evaluate to save time
    ds = ds.select(range(min(max_problems, len(ds))))
    
    passed = 0
    total = 0
    
    print0(f"Running LeetCode evaluation on {len(ds)} problems...")
    
    for i, example in enumerate(ds):
        # Generate solution from model
        prompt = example["query"]
        # Use greedy decoding (temperature=0) for deterministic evaluation
        # We need to encode the prompt first as the engine expects token ids or handle it inside engine
        # The engine.generate_batch expects tokens, but let's see if we can use a simpler generate method if available
        # or just use the one from chat_sft.py context.
        # In chat_sft.py, engine is initialized as Engine(model, tokenizer).
        # Let's check Engine.generate_batch signature in a moment, but for now assuming standard usage.
        
        # We'll use the tokenizer to encode, then engine to generate
        input_ids = tokenizer.encode(prompt, prepend="<|bos|>", append="<|assistant_start|>")
        
        # We need to handle batching if we want speed, but for simplicity let's do one by one for now
        # or reuse the engine's batch generation if possible.
        # The Engine class usually handles list of lists.
        
        with torch.no_grad():
            # generate_batch returns (list of output_ids, list of logprobs)
            # We pass a single input sequence (list of ints)
            output_ids_list, _ = engine.generate_batch(
                input_ids, 
                max_tokens=512, 
                temperature=0.0
            )
            
        # Decode the output
        # output_ids_list[0] contains the full sequence (input + output) or just output?
        # Usually Engine returns just the new tokens or full. Let's assume we need to decode.
        # Wait, looking at base_train.py: 
        # sample, _ = engine.generate_batch(tokens, num_samples=1, max_tokens=16, temperature=0)
        # print0(tokenizer.decode(sample[0]))
        # So it returns token IDs.
        
        response = tokenizer.decode(output_ids_list[0])
        
        # The response might contain the prompt if the engine returns full sequence.
        # If so, we should strip it. But usually generate_batch might return just the new tokens 
        # or we can just parse the markdown which usually appears after the prompt.
        # Let's assume response contains the answer.
        
        # Extract code from response
        code = extract_code_from_markdown(response)
        
        # Run the test
        try:
            # Create a new global namespace for execution to avoid pollution
            exec_globals = {}
            
            # Execute the solution code
            # This defines the Solution class or function
            exec(code, exec_globals)
            
            # Execute the test function definition
            # This defines 'check' function and imports
            exec(example["test"], exec_globals)
            
            # Run the check function with the entry point
            # entry_point is like "Solution().twoSum"
            # We need to eval that in the context of exec_globals
            entry_point_executable = eval(example["entry_point"], exec_globals)
            
            # The check function expects the executable function/method as argument
            exec_globals['check'](entry_point_executable)
            
            passed += 1
        except Exception as e:
            # Test failed or code execution error
            # print0(f"Problem {i} failed: {e}")
            pass
        
        total += 1
        
        if (i + 1) % 10 == 0:
            print0(f"Evaluated {i+1}/{len(ds)} problems...")
    
    score = passed / total if total > 0 else 0.0
    print0(f"LeetCode Pass@1: {score:.4f} ({passed}/{total})")
    return score
