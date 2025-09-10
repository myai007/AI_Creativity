from __future__ import annotations
import pandas as pd, json
from pathlib import Path
from hallucination_creativity.pipeline import run_experiment

def main():
    modes = ['exploratory','grounding','adaptive']
    results = {}
    for mode in modes:
        df, m = run_experiment('configs/biomed.yaml', f'results/biomed_{mode}.csv', mode=mode)
        results[mode] = m
    Path('results').mkdir(exist_ok=True)
    with open('results/biomed_metrics.json','w') as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
