"""
AIMO3 Submission with DeepSeek R1 using vLLM 0.13.0

Uses DeepSeek R1 model with vLLM 0.13.0 for efficient inference.
Dataset: denizyunusg/vllm-0-13-0-with-dependencies-for-offline-install (cp312)

Strategy: Use Kaggle's pre-installed torch (to avoid CUDA wheel issues),
install only vLLM and its non-torch dependencies from the dataset.
"""

import sys
import subprocess
import os

# Fix for Ray/vLLM shared memory issues (Kaggle /dev/shm is limited to ~4GB)
os.environ["RAY_OBJECT_STORE_ALLOW_SLOW_STORAGE"] = "1"
os.environ["VLLM_NO_USAGE_STATS"] = "1"

# Path to the correct x86_64 / Python 3.12 dataset
WHEELS_PATH = "/kaggle/input/vllm-0-13-0-with-dependencies-for-offline-install"

def install_vllm_offline():
    print("Step 1: Removing conflicting Kaggle pre-installs...")
    # These often pin old versions of numpy/grpcio that break vLLM
    conflicts = ["tensorflow", "matplotlib", "keras", "scikit-learn"]
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y"] + conflicts, capture_output=True)

    print("Step 2: Installing vLLM dependencies (using Kaggle's torch)...")
    # Use --no-deps to avoid pulling torch from dataset (which needs CUDA 12.8 wheels)
    # Then install other deps separately
    try:
        # First install vLLM without dependencies
        subprocess.check_call([
            sys.executable, "-m", "pip", "install",
            "--no-index",
            "--no-deps",
            f"--find-links={WHEELS_PATH}",
            "vllm"
        ])
        print("✅ vLLM wheel installed")

        # Now install dependencies that are safe (exclude torch, torchvision, torchaudio)
        # These are already in Kaggle's environment
        skip_packages = {'torch', 'torchvision', 'torchaudio', 'nvidia'}

        import glob
        wheel_files = glob.glob(f"{WHEELS_PATH}/*.whl")

        for whl in sorted(wheel_files):
            basename = os.path.basename(whl).lower()
            # Skip torch-related and nvidia packages
            if any(skip in basename for skip in skip_packages):
                print(f"  Skipping: {os.path.basename(whl)}")
                continue

            result = subprocess.run([
                sys.executable, "-m", "pip", "install",
                "--no-index",
                "--no-deps",
                f"--find-links={WHEELS_PATH}",
                whl
            ], capture_output=True, text=True)

            if result.returncode == 0:
                print(f"  Installed: {os.path.basename(whl)}")

        print("✅ vLLM dependencies installed!")

    except subprocess.CalledProcessError as e:
        print(f"❌ Installation failed. Error: {e}")
        print("Available wheels in dataset:")
        for f in sorted(os.listdir(WHEELS_PATH))[:20]:
            print(f"  {f}")
        raise

install_vllm_offline()

# Clear memory BEFORE importing vllm
import gc
import psutil

gc.collect()

# Check environment before vllm import
print("--- Pre-vLLM Environment Check ---")
ram = psutil.virtual_memory()
print(f"System RAM: {ram.available / 1024**3:.2f}GB available of {ram.total / 1024**3:.2f}GB")

shm_stats = os.statvfs('/dev/shm')
shm_free = (shm_stats.f_bavail * shm_stats.f_frsize) / 1024**3
shm_total = (shm_stats.f_blocks * shm_stats.f_frsize) / 1024**3
print(f"Shared Memory (/dev/shm): {shm_free:.2f}GB free of {shm_total:.2f}GB")

# Now import vllm
import vllm
print(f"vLLM Version: {vllm.__version__}")

import re
import time
import tempfile
from collections import Counter
from typing import Optional, List

import torch

# Clear memory after all imports
gc.collect()
torch.cuda.empty_cache()

# Check GPU
print("--- GPU Check ---")
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name}, {props.total_memory / 1024**3:.2f}GB total")
else:
    print("GPU: Not detected!")

assert torch.cuda.is_available(), "GPU not enabled"

print("Importing polars...")
import polars as pl
print("Importing pandas...")
import pandas as pd
print("Importing set_seed...")
from transformers import set_seed
print("Importing LLM and SamplingParams...")
from vllm import LLM, SamplingParams
print("Importing kaggle_evaluation...")
import kaggle_evaluation.aimo_3_inference_server
print("All imports complete!")

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

set_seed(42)

LLM_MODEL_PATH = '/kaggle/input/deepseek-r1/transformers/1.5b/1'
N_SAMPLES = 8
MAX_TOKENS = 8192  # Match max_model_len
TEMPERATURE = 1.0
START_TIME = time.time()
CUTOFF_TIME = START_TIME + (4 * 60 + 45) * 60

print(f"Loading model from {LLM_MODEL_PATH}...")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA version: {torch.version.cuda}")

try:
    llm = LLM(
        model=LLM_MODEL_PATH,
        dtype="float16",  # Explicit float16
        max_num_seqs=8,  # Reduced further for P100
        max_model_len=2048,  # Very short context for P100
        trust_remote_code=True,
        gpu_memory_utilization=0.50,  # Only use 50% of 16GB
        enforce_eager=True,  # Avoids CUDA Graph overhead
    )
    print("Model loaded.")
except Exception as e:
    print(f"LLM initialization failed: {e}")
    import traceback
    traceback.print_exc()
    raise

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

def generate_responses(prompts: List[str]) -> List[str]:
    sampling_params = SamplingParams(
        temperature=TEMPERATURE,
        top_p=0.9,
        max_tokens=MAX_TOKENS
    )
    outputs = llm.generate(prompts, sampling_params)
    return [output.outputs[0].text for output in outputs]

def predict_for_question(question: str, max_rounds: int = 1) -> int:
    if time.time() > CUTOFF_TIME:
        return 42
    prompts = [f"{thought}\n\nProblem: {question}" for thought in THOUGHTS[:N_SAMPLES]]
    all_answers = []
    for round_idx in range(max_rounds):
        responses = generate_responses(prompts)
        for response in responses:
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
