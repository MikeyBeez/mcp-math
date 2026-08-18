"""
AIMO3 Test Submission - Minimal working example

This is a minimal submission to test the infrastructure.
It returns simple answers based on basic pattern matching.
"""

import os
import re
import polars as pl

import kaggle_evaluation.core.templates
import aimo_3_gateway


def simple_solve(problem: str) -> int:
    """
    Simple solver that tries basic pattern matching.
    This is just for testing the submission infrastructure.
    """
    problem_lower = problem.lower()

    # Look for simple arithmetic patterns
    # "What is 1-1?" -> 0
    match = re.search(r'what is\s*\$?(\d+)\s*[-−]\s*(\d+)\$?\?', problem_lower)
    if match:
        return int(match.group(1)) - int(match.group(2))

    # "What is 0×10?" or "0 times 10" -> 0
    match = re.search(r'what is\s*\$?(\d+)\s*[×x*]\s*(\d+)\$?\?', problem_lower)
    if match:
        return int(match.group(1)) * int(match.group(2))

    # "Solve 4+x=4 for x" -> 0
    match = re.search(r'solve\s*\$?(\d+)\s*\+\s*x\s*=\s*(\d+)\$?\s*for\s*x', problem_lower)
    if match:
        return int(match.group(2)) - int(match.group(1))

    # Default: return 0
    return 0


def predict(id_series: pl.Series, problem_series: pl.Series) -> pl.DataFrame:
    """Predict function for Kaggle gateway."""
    problem_id = id_series.item()
    problem_text = problem_series.item()

    print(f"Problem {problem_id}: {problem_text[:50]}...")

    answer = simple_solve(problem_text)

    print(f"Answer: {answer}")

    return pl.DataFrame({
        'id': [problem_id],
        'answer': [answer]
    })


class AIMO3Server(kaggle_evaluation.core.templates.InferenceServer):
    """Inference server for AIMO3 competition."""

    def __init__(self):
        super().__init__(predict)

    def _get_gateway_for_test(self, data_paths=None, *args, **kwargs):
        return aimo_3_gateway.AIMO3Gateway(data_paths)


if __name__ == '__main__':
    server = AIMO3Server()

    if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
        server.serve()
    else:
        # Local test on Kaggle
        print("Running local test...")
        test_path = '/kaggle/input/ai-mathematical-olympiad-progress-prize-3/test.csv'
        server.run_local_gateway(data_paths=(test_path,))
