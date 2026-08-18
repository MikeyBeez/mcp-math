"""
AIMO3 Submission with Router Pattern

Key insights from benchmarking:
1. Agent Maximalism hurts - not every problem needs full reasoning
2. Direct model calls sometimes beat agent-wrapped calls
3. Router pattern: triage first, then apply appropriate strategy

Memory strategy:
- float16 precision (P100 has 16GB - enough for 1.5B model at ~3GB)
- Easy problems: 2 samples, simple prompts
- Hard problems: 6 samples, full reasoning + Python verification
"""

import os
import re
import time
import tempfile
import subprocess
import gc
from collections import Counter
from typing import Optional, List, Tuple

# Install bitsandbytes if available (optional - we'll fall back to float16)
try:
    import subprocess
    subprocess.run(["pip", "install", "-q", "bitsandbytes"], check=False, capture_output=True)
except:
    pass

import torch
import polars as pl
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
import kaggle_evaluation.aimo_3_inference_server

# Try to import BitsAndBytes config
USE_4BIT = False
try:
    from transformers import BitsAndBytesConfig
    import bitsandbytes
    USE_4BIT = True
    print("BitsAndBytes available - using 4-bit quantization")
except ImportError:
    print("BitsAndBytes not available - using float16")

# Suppress warnings
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

set_seed(42)

# === Environment Check ===
print("=== Environment Check ===")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, {props.total_memory / 1024**3:.2f}GB total")
    print(f"GPU memory allocated: {torch.cuda.memory_allocated(0) / 1024**3:.3f}GB")

assert torch.cuda.is_available(), "GPU not enabled"

# === Configuration ===
LLM_MODEL_PATH = '/kaggle/input/deepseek-r1/transformers/deepseek-r1-distill-qwen-1.5b/2'
MAX_TOKENS = 2048
TEMPERATURE = 0.7
START_TIME = time.time()
CUTOFF_TIME = START_TIME + (4 * 60 + 45) * 60  # 4h45m safety margin

# Router settings
EASY_SAMPLES = 2      # Few samples for easy problems
HARD_SAMPLES = 6      # More samples for hard problems
EASY_MAX_TOKENS = 1024  # Shorter responses for easy
HARD_MAX_TOKENS = 2048  # Full reasoning for hard

# === Model Loading ===
print("\n=== Loading Model ===")

# Debug: show input directory
print("Checking model path...")
if os.path.exists(LLM_MODEL_PATH):
    print(f"Model path exists: {LLM_MODEL_PATH}")
    print(f"Contents: {os.listdir(LLM_MODEL_PATH)[:10]}")
else:
    print(f"Model path NOT found: {LLM_MODEL_PATH}")
    subprocess.run(["find", "/kaggle/input", "-maxdepth", "4", "-name", "config.json"])

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    LLM_MODEL_PATH,
    trust_remote_code=True,
    local_files_only=True,
)

# Load model - use 4-bit if available, otherwise float16
if USE_4BIT:
    print("Loading with 4-bit quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
else:
    print("Loading with float16...")
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )

print(f"Model loaded. GPU memory: {torch.cuda.memory_allocated(0) / 1024**3:.2f}GB")

# === Python REPL for verification ===
class PythonREPL:
    def __init__(self, timeout: int = 8):
        self.timeout = timeout

    def __call__(self, query: str) -> Tuple[bool, str]:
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

repl = PythonREPL(timeout=8)

# === Router: Triage Problems ===
def triage_problem(problem: str) -> bool:
    """
    Quick triage: is this problem easy or hard?

    Easy problems:
    - Simple arithmetic (addition, subtraction, multiplication)
    - Single-step algebra
    - Direct computation

    Hard problems:
    - Number theory (modular arithmetic, primes, divisibility)
    - Multi-step reasoning
    - Combinatorics, probability
    - Geometry proofs

    Returns True if easy, False if hard.
    """
    problem_lower = problem.lower()

    # Hard indicators (check first - if any present, it's hard)
    hard_patterns = [
        r'\bmod\b', r'modulo', r'remainder',
        r'prime', r'divisib', r'factor',
        r'combin', r'permut', r'probabil',
        r'triangle', r'circle', r'polygon', r'angle',
        r'sequence', r'series', r'sum of',
        r'prove', r'show that', r'find all',
        r'how many', r'in how many ways',
        r'greatest', r'least', r'maximum', r'minimum',
        r'diophantine', r'integer solution',
        r'digits', r'base \d+',
        r'\\frac', r'\\sqrt', r'\\sum', r'\\prod',
    ]

    for pattern in hard_patterns:
        if re.search(pattern, problem_lower):
            return False  # Hard

    # Easy indicators
    easy_patterns = [
        r'what is \d+\s*[\+\-\*\/]\s*\d+',
        r'compute \d+',
        r'calculate \d+',
        r'evaluate \d+',
        r'simplify',
    ]

    for pattern in easy_patterns:
        if re.search(pattern, problem_lower):
            return True  # Easy

    # Check problem length - very short problems are often easy
    if len(problem) < 100:
        return True

    # Default to hard for safety (competition problems are usually hard)
    return False

# === Answer Extraction ===
def extract_boxed_answers(text: str) -> List[int]:
    """Extract answers from \boxed{} format."""
    # Try multiple boxed patterns
    patterns = [
        r'\\boxed{([^}]*)}',
        r'\\boxed\s*{([^}]*)}',
        r'boxed{([^}]*)}',
        r'\*\*Answer:\*\*\s*(\d+)',
        r'answer is[:\s]+(\d+)',
        r'= (\d+)$',
    ]

    answers = []
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
        for content in matches:
            content = str(content).strip()
            # Try direct integer
            if content.isdigit():
                answers.append(int(content))
            elif content.lstrip('-').isdigit():
                answers.append(int(content))
            else:
                # Extract last number
                nums = re.findall(r'-?\d+', content)
                if nums:
                    answers.append(int(nums[-1]))
    return answers

def extract_final_number(text: str) -> Optional[int]:
    """Fallback: extract the last number mentioned in response."""
    # Look for common answer patterns
    patterns = [
        r'(?:answer|result|equals?|is)\s*[:=]?\s*(\d+)',
        r'(\d+)\s*$',  # Last number in text
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return int(matches[-1])
    return None

def extract_python_code(text: str) -> List[str]:
    """Extract Python code blocks."""
    pattern = r'```python\s*(.*?)\s*```'
    return re.findall(pattern, text, re.DOTALL)

def process_python_code(code: str) -> str:
    """Add standard imports to Python code."""
    imports = """import math
import numpy as np
from fractions import Fraction
from functools import reduce
from itertools import permutations, combinations
"""
    return imports + code

def select_answer(answers: List[int], fallback_text: str = "") -> int:
    """Select final answer via majority vote, with fallback extraction."""
    valid = [a for a in answers if isinstance(a, int) and 0 <= a <= 99999]

    if not valid and fallback_text:
        # Try fallback extraction
        fallback = extract_final_number(fallback_text)
        if fallback is not None and 0 <= fallback <= 99999:
            print(f"  Fallback extraction: {fallback}")
            return fallback

    if not valid:
        return 42  # Default fallback

    counter = Counter(valid)
    answer, count = counter.most_common(1)[0]
    print(f"  Majority vote: {answer} ({count}/{len(valid)} votes)")
    return answer

# === Prompts ===
EASY_PROMPTS = [
    'Calculate the answer. Put ONLY the final number in \\boxed{}. Problem:',
    'Compute the result. Answer with \\boxed{number}. Problem:',
]

HARD_PROMPTS = [
    'Think step by step. Verify your reasoning. Put the final answer in \\boxed{}.',
    'Please use careful reasoning to solve this. Double-check your work. Answer in \\boxed{}.',
    'You are a math olympiad expert. Solve methodically and put the answer in \\boxed{}.',
    'Break this into smaller steps. Verify each step. Final answer in \\boxed{}.',
    'Use Python code if helpful for computation. Put the answer in \\boxed{}.',
    'Consider edge cases and verify. Put your final integer answer in \\boxed{}.',
]

# === Generation ===
def generate_response(prompt: str, max_tokens: int) -> str:
    """Generate a single response."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=TEMPERATURE,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(
        outputs[0][inputs['input_ids'].shape[1]:],
        skip_special_tokens=True
    )

    # Clear cache to free memory
    del inputs, outputs
    torch.cuda.empty_cache()

    return response

# === Main Solver ===
def solve_problem(problem: str) -> int:
    """
    Solve a problem using the router pattern.

    1. Triage: is this easy or hard?
    2. Easy path: few samples, simple prompts, no Python
    3. Hard path: more samples, full reasoning, Python verification
    """
    if time.time() > CUTOFF_TIME:
        print("  TIME CUTOFF - returning default")
        return 42

    # Triage
    is_easy = triage_problem(problem)
    difficulty = "EASY" if is_easy else "HARD"
    print(f"  Triage: {difficulty}")

    all_answers = []

    if is_easy:
        # Fast path: fewer samples, shorter responses
        prompts = EASY_PROMPTS
        max_tokens = EASY_MAX_TOKENS
        use_python = False
    else:
        # Slow path: more samples, full reasoning, Python verification
        prompts = HARD_PROMPTS
        max_tokens = HARD_MAX_TOKENS
        use_python = True

    all_responses = []  # Keep for fallback extraction

    for i, thought in enumerate(prompts):
        if time.time() > CUTOFF_TIME:
            break

        prompt = f"{thought} {problem}"

        try:
            response = generate_response(prompt, max_tokens)
            all_responses.append(response)

            # Extract boxed answers
            boxed = extract_boxed_answers(response)
            all_answers.extend(boxed)

            # For hard problems, also try Python verification
            if use_python:
                code_blocks = extract_python_code(response)
                for code in code_blocks[:2]:  # Limit to 2 code blocks
                    processed = process_python_code(code)
                    success, output = repl(processed)
                    if success:
                        nums = re.findall(r'(\d+)', output)
                        if nums:
                            all_answers.append(int(nums[-1]))

        except Exception as e:
            print(f"  Generation error: {e}")
            continue

        # Memory management
        gc.collect()
        torch.cuda.empty_cache()

    # Combine all responses for fallback
    combined_text = "\n".join(all_responses)
    return select_answer(all_answers, fallback_text=combined_text)

# === Kaggle Interface ===
def predict(id_: pl.DataFrame, question: pl.DataFrame, answer: Optional[pl.DataFrame] = None) -> pl.DataFrame:
    """Kaggle prediction interface."""
    problem_id = id_.item(0)
    question_str = question.item(0)

    print(f"\n{'='*50}")
    print(f"Problem {problem_id}")
    print(f"  Length: {len(question_str)} chars")
    print(f"  Preview: {question_str[:100]}...")

    answer = solve_problem(question_str)

    print(f"  Final answer: {answer}")
    print(f"  GPU memory: {torch.cuda.memory_allocated(0) / 1024**3:.2f}GB")

    return pl.DataFrame({'id': problem_id, 'answer': answer})

# === Main ===
inference_server = kaggle_evaluation.aimo_3_inference_server.AIMO3InferenceServer(predict)

if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
    inference_server.serve()
else:
    inference_server.run_local_gateway(
        ('/kaggle/input/ai-mathematical-olympiad-progress-prize-3/test.csv',)
    )
