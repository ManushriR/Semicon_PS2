"""
Convenience pipeline that chains dataset generation, the experimental
reranker training, and evaluation.

IMPORTANT: evaluate.py always scores the classical baseline (inference.match)
and never touches the model trained here. Running this end-to-end trains
models/model.pth but the reported results/summary.json is unaffected by it
either way -- it reflects the classical matcher alone. This script is kept
as-is for convenience/documentation of the full experimental surface; if
you only want real results, running generate_dataset.py then evaluate.py
directly is equivalent and skips the unused training step.
"""

import argparse
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument('--samples', type=int, default=300)
p.add_argument('--model', choices=['cnn', 'mobilenet', 'attention'], default='mobilenet')
p.add_argument('--epochs', type=int, default=10)
args = p.parse_args()

subprocess.run([sys.executable, 'generate_dataset.py', '--samples', str(args.samples)], check=True)
subprocess.run([sys.executable, 'build_candidates.py'], check=True)
subprocess.run([sys.executable, 'train.py', '--model', args.model, '--epochs', str(args.epochs)], check=True)
subprocess.run([sys.executable, 'evaluate.py'], check=True)

print('COMPLETE: dataset/ candidate_data/ models/model.pth results/')
