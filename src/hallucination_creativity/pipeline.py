from __future__ import annotations
import yaml, json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances

from .generation import generate_candidates
from .novelty import NoveltyScorer
from .plausibility import plausibility_scores
from .controller import AdaptiveController
from .selective import risk_coverage, ece
from .metrics import diversity, correctness_at_k, usefulness_at_k, auroc
from .utils import set_seed

def load_background(path: str):
    with open(path, 'r') as f:
        return [line.strip() for line in f if line.strip()]

def run_experiment(cfg_path: str, output_csv: str, mode: str='adaptive'):
    with open(cfg_path, 'r') as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg.get('seed', 42))

    domain = cfg['domain']
    m = cfg['num_candidates']
    temperature = cfg.get('temperature', 0.8)

    # background corpus
    bg_texts = load_background(cfg['background_corpus'])
    nov = NoveltyScorer(bg_texts)
    # generate
    cand = generate_candidates(domain, m, temperature, seed=cfg.get('seed',42))

    # plausibility and novelty
    N, raw_d = nov.score(cand, lam=cfg.get('lambda', 0.6))
    P = plausibility_scores(domain, cand)

    # uncertainty proxy: variance over sliding windows (toy) + (1-P)
    # Here just use normalized |N-mean(N)| combined with (1-P)
    U = (np.abs(N - N.mean())/(N.std()+1e-8))*0.5 + (1-P)*0.5

    # controller and alpha
    alpha = cfg.get('alpha_init', 0.5)
    ctrl = AdaptiveController(alpha_init=alpha)

    alphas = []
    CUS = []
    for i in range(m):
        if mode == 'exploratory':
            a = 0.9
        elif mode == 'grounding':
            a = 0.1
        else:
            a = ctrl.update(U[i], N[i], P[i])
        alphas.append(a)
        CUS.append(a*N[i] + (1-a)*P[i])
    CUS = np.array(CUS)

    # pseudo labels for evaluation (toy): consider items with P>0.6 and length>threshold as "correct"
    labels = (P > 0.6).astype(int)

    # build dataframe
    df = pd.DataFrame({
        'text': cand,
        'N': N,
        'P': P,
        'U': U,
        'alpha': alphas,
        'CUS': CUS,
        'label': labels
    }).sort_values('CUS', ascending=False).reset_index(drop=True)

    df.to_csv(output_csv, index=False)

    # metrics
    k = cfg.get('k', 20)
    metrics = {
        'Novelty_mean': float(N.mean()),
        'Plausibility_mean': float(P.mean()),
        'Correctness@k': correctness_at_k(df['label'].values, k=k),
        'Usefulness@k': usefulness_at_k(df['P'].values, k=k, thresh=0.8),
        'AUROC_Plaus': auroc(df['label'].values, df['P'].values),
    }

    # Selective prediction curves
    taus = np.linspace(0.0, 1.0, 11)
    risks = []; covs = []
    for tau in taus:
        r,c = risk_coverage(df['P'].values, df['label'].values, tau)
        risks.append(r); covs.append(c)
    metrics['AURC_approx'] = float(np.trapz(risks, covs))
    metrics['ECE'] = ece(df['P'].values, df['label'].values)

    return df, metrics
