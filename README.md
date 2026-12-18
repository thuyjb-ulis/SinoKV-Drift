# SinoKV-Drift: Large-Scale Mapping of Semantic Drift and False Friends in Sino-Korean and Sino-Vietnamese Cognates

[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](LICENSE)

This repository accompanies the research article:
> **Large-Scale Mapping of Semantic Drift and False Friends in Sino-Korean and Sino-Vietnamese Cognates via Distributional Semantics**

## Repository Contents

- `data/SinoKV_Drift_Lexicon_2351.csv` — Complete empirical population of **2,351 active two-syllable Sino-Korean & Sino-Vietnamese cognates** (2,146 AB–AB + 205 AB–BA) with Leipzig corpus frequencies, 3-model drift metrics (BGE-M3, LaBSE, XLM-RoBERTa-Large), GMM 3-tier spectrum labels, and all 8 explanatory predictor blocks.
- `data/SinoKV_Drift_Gold_Benchmark_350.csv` — Stratified **350-pair human gold benchmark** ($n = 345$ lexical pairs; 5 unanimous proper-noun N/A) blind-annotated by three independent bilingual Korean–Vietnamese linguistics experts (Krippendorff's $\alpha = 0.9329$, QWK $= 0.9420$).
- `data/SinoKV_Top300_Dangerous_False_Friends.csv` — Applied lexicographic list of the **Top 300 High-Risk False Friends** ranked by frequency-weighted pedagogical risk.
- `data/SinoKV_Case_Studies_15.csv` — Detailed metadata for the 15 qualitative case studies analyzed in Section 4.4.
- `DATA_DICTIONARY.md` — Column-by-column schema documentation.
- `requirements.txt` — Python package versions for full reproducibility.

> **Copyright Compliance Note:** In strict compliance with Leipzig Corpora Collection (CC BY 4.0) terms, raw news/web sentences are not redistributed in this archive. Users can reconstruct the identical sentence sample by downloading the official `kor_news`/`vie_news` 1M dumps from Leipzig Corpora Collection and running the pipeline scripts.

## Key Empirical Highlights

- **Spectrum Topology ($N = 2,351$):** True Cognates 25.6% ($n = 603$), Partial Shift 39.9% ($n = 938$), False Friends 34.5% ($n = 810$).
- **Human Gold Construct Validity ($n = 345$):** Ensemble $|\text{Spearman } \rho| = 0.7412$ ($p = 2.44 \times 10^{-61}$), ROC-AUC (False Friends $\le 2.0$) $= 0.8887$, ROC-AUC (Strict $\le 1.5$) $= 0.9038$.
- **Top Predictors (OLS HC3 $R^2 = 0.2004$, Beta MLE pseudo-$R^2 = 0.3326$, Human Gold $R^2 = 0.3229$):**
  1. Hangul Homophony ($\beta^* = +0.232$, $p = 2.24 \times 10^{-33}$)
  2. Cross-Lingual Frequency Asymmetry ($\beta^* = +0.212$, $p = 1.69 \times 10^{-34}$; #1 on Human Gold $\beta^* = +0.294$)
  3. Law of Conformity — Mean Log Frequency ($\beta^* = -0.164$, $p = 5.43 \times 10^{-17}$)
  4. AB–BA Morpheme Order Reversal ($\beta^* = +0.155$, Cohen's $d = +0.655$, $p = 2.04 \times 10^{-18}$)
  5. Modern *Wasei-kango* Stratum ($d = -0.374$, $p = 2.0 \times 10^{-6}$) and Law/Sci-Tech Domain Convergence.

## Citation

Please cite this work using `CITATION.cff` or the Zenodo DOI upon publication.
