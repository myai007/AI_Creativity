# Hallucination-as-Creativity (Anonymous)

> Anonymous artifact for reproducing experiments in *"Hallucination as Creativity: Harnessing Novelty and Safeguarding Reliability in AI-Generated Ideas"* (Agents4Science 2025).

This repository provides a **fully self-contained** and **anonymous** implementation to reproduce the paper's core experiments on:
- **Mathematical conjecture discovery** (synthetic)
- **Biomedical gene–function hypothesis generation** (toy, synthetic)

The implementation is CPU-friendly and runs **offline**. It demonstrates the pipeline, metrics, and figures described in the paper without relying on proprietary models or the internet.

## Quick Start

```bash
# (Option A) Python virtual environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# (Option B) Conda
conda create -n hac python=3.10 -y
conda activate hac
pip install -r requirements.txt
```

### Reproduce experiments

```bash
# Math experiments (Exploratory, Grounding, Adaptive)
bash scripts/run_math.sh

# Biomed experiments
bash scripts/run_biomed.sh

# All experiments + figures
bash scripts/run_all.sh
```

Outputs go to `results/` and figures to `figures/`.

## Repository Layout

```
src/hallucination_creativity/
  __init__.py
  generation.py         # Candidate generation (simulated LLM)
  novelty.py            # Novelty N(c) via TF-IDF cosine + uniqueness
  plausibility.py       # Plausibility P(c) via simple rule-based verifiers
  controller.py         # Adaptive controller for alpha
  pipeline.py           # End-to-end pipeline (modes: exploratory/grounding/adaptive)
  metrics.py            # Metrics: novelty, diversity, correctness@k, usefulness@k, AURC, ECE
  selective.py          # Selective prediction utilities
  utils.py              # Random, seeding, IO

  experiments/
    run_math.py         # Math domain experiment
    run_biomed.py       # Biomed domain experiment

configs/
  math.yaml             # Math experiment config
  biomed.yaml           # Biomed experiment config

data/
  math/background_corpus.txt
  biomed/background_corpus.txt
  biomed/gene_terms.csv

scripts/
  run_math.sh
  run_biomed.sh
  run_all.sh
```

## Notes on Anonymity

- No author names, institutions, or identifying metadata appear in this repository.
- License uses a neutral/anonymous header.

## Citation (Anonymous)
If you need to cite, please refer to the anonymized paper title and venue.

