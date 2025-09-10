from __future__ import annotations
import random
from typing import List, Dict

TEMPLATES_MATH = [
    "Conjecture: For integers n >= 2, the sequence S(n) has property {prop}. Rationale: {why}.",
    "Hypothesis: For every prime p>5, {prop}. Reasoning: {why}.",
    "Conjecture: There exists infinitely many n such that {prop}. Sketch: {why}.",
]

PROPS_MATH = [
    "n^2 + 1 is composite",
    "the sum of three Fibonacci numbers equals a prime",
    "the graph G(n) has chromatic number 3",
    "the partition function p(n) is even",
]

WHY_MATH = [
    "observed on small n",
    "empirical pattern from random trials",
    "analogy to known identities",
    "heuristic from modular arithmetic",
]

TEMPLATES_BIOMED = [
    "Hypothesis: Gene {gene} participates in {term}. Evidence: {why}.",
    "We posit that {gene} regulates {term}. Justification: {why}.",
    "Speculative link: {gene} ↔ {term}. Rationale: {why}.",
]

GENES = ["GENE1","GENE2","GENE3","GENE4","GENE5","GENE6"]
TERMS = ["cell cycle","DNA repair","apoptosis","signal transduction","immune response","metabolism"]
WHY_BIOMED = ["co-expression hints","shared pathways in small datasets","textual co-occurrence","ortholog studies","domain analogy"]

def generate_candidates(domain: str, m: int, temperature: float, seed: int=42) -> List[str]:
    random.seed(seed)
    out = []
    if domain == "math":
        for i in range(m):
            t = random.choice(TEMPLATES_MATH)
            c = t.format(prop=random.choice(PROPS_MATH), why=random.choice(WHY_MATH))
            out.append(c)
    elif domain == "biomed":
        for i in range(m):
            t = random.choice(TEMPLATES_BIOMED)
            c = t.format(gene=random.choice(GENES), term=random.choice(TERMS), why=random.choice(WHY_BIOMED))
            out.append(c)
    else:
        raise ValueError("unknown domain")
    return out
