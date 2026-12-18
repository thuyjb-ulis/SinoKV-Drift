# SinoKV-Drift Data Dictionary

## 1. `SinoKV_Drift_Lexicon_2351.csv` ($N = 2,351$)
- `cognate_id`: Unique cognate identifier.
- `hanja_canon`: Unihan-normalized two-character Chinese etymon (format `AB` for parallel, `AB/BA` for reversed).
- `order_type` / `is_reversed`: `AB-AB` (`0`) vs. `AB-BA` (`1`).
- `kor_word` / `vie_word`: Contemporary Hangul and Vietnamese Quốc ngữ surface forms.
- `f_kor` / `f_vie`: Corpus frequency in Leipzig News/Web 1M ($\ge 20$ in both).
- `mean_log_freq`: $0.5 \cdot \log(f_{\text{kor}} \cdot f_{\text{vie}})$ (H1 Law of Conformity).
- `freq_asymmetry`: $|\log(f_{\text{kor}}) - \log(f_{\text{vie}})|$.
- `kor_sense_count` / `vie_sense_count`: Dictionary sense counts (NIKL / Wiktionary).
- `kor_homophone_count`: Number of distinct two-character Hanja compounds sharing the same Hangul surface form in NIKL (H2b).
- `is_wasei_kango`: Binary indicator (`1` = Wiktionary-flagged *Wasei-kango*, `0` = classical stratum; H4).
- `pos_group`: 5-class lexical POS (`Pure_Noun`, `Verb_Predicative`, `Adj_Stative`, `Noun_Verbalizable`, `Other_Mixed`).
- `semantic_domain`: 7-class deterministic lexical domain (`Law_Admin_Politics`, `Science_Tech_Medicine`, `Economy_Finance`, `Education_Academic`, `Psychology_Emotion`, `Culture_Daily_Life`, `General_Abstract`; H5).
- `bge_m3_d_global`, `labse_d_global`, `xlmr_large_d_global`: Global Cosine Drift across the 3 independent encoders.
- `ensemble_drift_z`: Primary 3-model standardized composite semantic drift index.
- `cluster_gmm3_label`: Unsupervised GMM 3-tier label (`1_True_Cognates`, `2_Partial_Shift`, `3_False_Friends`).

## 2. `SinoKV_Drift_Gold_Benchmark_350.csv` ($n = 350$)
- `sample_id`: Stratified validation ID (`VAL_001`–`VAL_350`; `PILOT_40` = 001–040, `MAIN_310` = 041–350).
- `r1_score`, `r2_score`, `r3_score`: Blind 4-point DURel semantic relatedness ratings (4 = Identical, 1 = Unrelated) from three independent bilingual experts.
- `r1_mech`, `r2_mech`, `r3_mech`: Assigned 7-category semantic shift mechanism tags.
- `is_proper_noun_noise`: `True` for the 5 unanimous N/A proper-noun items ($n = 345$ valid lexical items).
- `human_durel_mean`, `human_durel_median`: Aggregated gold relatedness scores.
- `human_tier_label`: Gold 3-tier classification derived from expert ratings.

## 3. `SinoKV_Top300_Dangerous_False_Friends.csv` ($n = 300$)
- `risk_rank`: Rank 1–300 sorted by `pedagogical_risk_score` ($0.55 \cdot \text{norm\_freq} + 0.45 \cdot \text{norm\_drift}$ within the False Friends cluster).
