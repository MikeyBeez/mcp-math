"""
AIMO3 Submission with DeepSeek R1 using Transformers (no vLLM)

Uses HuggingFace Transformers directly to avoid vLLM compatibility issues
with older GPUs like P100.
"""

import sys
import subprocess
import os
import re
import time
import tempfile
import gc
from collections import Counter
from typing import Optional, List

import torch
import polars as pl
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
import kaggle_evaluation.aimo_3_inference_server

# Settings
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

set_seed(42)

# Check environment
print("--- Environment Check ---")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA version: {torch.version.cuda}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, {props.total_memory / 1024**3:.2f}GB total")
else:
    print("GPU: Not detected!")

assert torch.cuda.is_available(), "GPU not enabled"

LLM_MODEL_PATH = '/kaggle/input/deepseek-r1/transformers/deepseek-r1-distill-qwen-1.5b/2'
N_SAMPLES = 8
MAX_TOKENS = 2048
TEMPERATURE = 1.0
START_TIME = time.time()
CUTOFF_TIME = START_TIME + (4 * 60 + 45) * 60

# Debug: show what's in the input directory
print("Full /kaggle/input contents:")
import subprocess
subprocess.run(["ls", "-la", "/kaggle/input/"])
subprocess.run(["find", "/kaggle/input", "-maxdepth", "3", "-type", "d"])

print(f"\nLoading model from {LLM_MODEL_PATH}...")

# Load with Transformers - need to check if config.json exists
import os
if os.path.exists(os.path.join(LLM_MODEL_PATH, "config.json")):
    print("Found config.json, loading as local model...")
    tokenizer = AutoTokenizer.from_pretrained(
        LLM_MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
    )
else:
    print("config.json not found, listing directory contents:")
    for item in os.listdir(LLM_MODEL_PATH):
        print(f"  {item}")
    raise FileNotFoundError(f"Model config not found in {LLM_MODEL_PATH}")
print("Model loaded.")

class PythonREPL:
    def __init__(self, timeout: int = 8):
        self.timeout = timeout

    def __call__(self, query: str) -> tuple:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_file = os.path.join(temp_dir, "tmp.py")
            with open(temp_file, "w", encoding="utf-8") as f:
                f.write(query)
            try:
                result = subprocess.run(
                    ["python3", temp_file],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                )
                if result.returncode == 0:
                    return True, result.stdout.strip()
                else:
                    return False, result.stderr.strip()
            except subprocess.TimeoutExpired:
                return False, f"Timeout after {self.timeout}s"
            except Exception as e:
                return False, str(e)

def extract_boxed_answers(text: str) -> List[int]:
    pattern = r'oxed{(.*?)}'
    matches = re.findall(pattern, text)
    answers = []
    for content in matches:
        if content.isdigit():
            answers.append(int(content))
        else:
            nums = re.findall(r'\d+', content)
            if nums:
                answers.append(int(nums[-1]))
    return answers

def extract_python_code(text: str) -> List[str]:
    pattern = r'```python\s*(.*?)\s*```'
    return re.findall(pattern, text, re.DOTALL)

def process_python_code(code: str) -> str:
    return "import math\nimport numpy as np\nimport sympy as sp\nfrom fractions import Fraction\n" + code

def select_answer(answers: List[int]) -> int:
    valid = [a for a in answers if isinstance(a, int) and 0 <= a <= 99999]
    if not valid:
        return 42
    counter = Counter(valid)
    answer, count = counter.most_common(1)[0]
    print(f"Majority vote: {answer} ({count}/{len(valid)} votes)")
    return answer

THOUGHTS = [
    'Please use chained reasoning to put the answer in \\boxed{}.',
    'Please reflect and verify while reasoning and put the answer in \\boxed{}.',
    'Solve the following problem using concise and clear reasoning by placing the answer in \\boxed{}.',
    'You are a helpful and reflective maths assistant, please reason step by step to put the answer in \\boxed{}.',
    'You are the smartest maths expert in the world, please spike this question and put the answer in \\boxed{}.',
    'Think step by step and verify your answer. Put the final answer in \\boxed{}.',
    'Use Python code to compute intermediate values if helpful. Put the answer in \\boxed{}.',
    'Double-check your calculations. Put the final integer answer in \\boxed{}.',
]

repl = PythonREPL(timeout=8)

def generate_response(prompt: str) -> str:
    """Generate a single response using Transformers."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return response

def predict_for_question(question: str, max_rounds: int = 1) -> int:
    if time.time() > CUTOFF_TIME:
        return 42

    all_answers = []
    for thought in THOUGHTS[:N_SAMPLES]:
        prompt = f"{thought}\n\nProblem: {question}"

        try:
            response = generate_response(prompt)
            boxed = extract_boxed_answers(response)
            all_answers.extend(boxed)

            code_blocks = extract_python_code(response)
            for code in code_blocks:
                processed = process_python_code(code)
                success, output = repl(processed)
                if success:
                    nums = re.findall(r'(\d+)', output)
                    if nums:
                        all_answers.append(int(nums[-1]))
        except Exception as e:
            print(f"Generation error: {e}")
            continue

    return select_answer(all_answers)

def predict(id_: pl.DataFrame, question: pl.DataFrame, answer: Optional[pl.DataFrame] = None) -> pl.DataFrame:
    problem_id = id_.item(0)
    question_str = question.item(0)
    print(f"\nProblem {problem_id}")
    answer = predict_for_question(question_str)
    print(f"Final answer: {answer}")
    return pl.DataFrame({'id': problem_id, 'answer': answer})

inference_server = kaggle_evaluation.aimo_3_inference_server.AIMO3InferenceServer(predict)

if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    inference_server.serve()
else:
    inference_server.run_local_gateway(
        ('/kaggle/input/ai-mathematical-olympiad-progress-prize-3/test.csv',)
    )
