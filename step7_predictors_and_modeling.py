# -*- coding: utf-8 -*-
"""
Step 7: Statistical & Machine Learning Modeling of Semantic Drift Predictors
Project: SinoKV-Drift

Tests Hypotheses H1–H5 (plus cross-referencing H6 from Step 6):
  H1 (Law of Conformity): Higher mean log frequency -> lower semantic drift
  H2 (Law of Innovation & Homophony): Higher polysemy, contextual dispersion, and
      Hangul homophony -> higher semantic drift
  H3 (Morpheme Order Reversal): AB-BA vs AB-AB shows statistically significant drift difference
  H4 (Historical Lexical Stratum): Modern Wasei-kango converges more (lower drift) than classical stratum
  H5 (Semantic Domain): Sci-Tech, Law-Admin, Economy show lowest drift;
      Daily Life, Psychology-Emotion, Culture show highest drift

Models:
  - Model 1A: OLS with HC3 robust SE (Pure Lexical/External Predictors, N=2,351)
  - Model 1B: OLS with HC3 robust SE (Full Model + Contextual Dispersion, N=2,351)
  - Model 2:  Beta Regression MLE (Ferrari & Cribari-Neto 2004, logit link, Y=bge_m3_d_global)
  - Model 3:  Robustness Checks across BGE-M3, LaBSE, XLM-R, and Human Gold Standard (n=345)
  - Model 4:  Random Forest Regressor (5-fold CV) + Permutation Importance + Monte Carlo SHAP + PDP
  - Outputs:  Predictor matrix, regression tables, hypothesis summary JSON,
              Top 300 Dangerous False Friends list, and 15 Qualitative Case Studies.
"""

import json
import math
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data_processed"
FIG_DIR = BASE_DIR / "figures" / "step7"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. TRANSPARENT LEXICAL SEMANTIC DOMAIN CLASSIFIER (ZERO EMBEDDING LEAKAGE)
# =============================================================================

DOMAIN_RULES = [
    (
        "Science_Tech_Medicine",
        {
            "en": [
                r"\b(physics|chemistry|chemical|biology|biological|atom|atomic|electron|molecule|cell|gene|dna|virus|bacteria|disease|medical|medicine|hospital|surgery|symptom|diagnos|therapy|anatomy|organ|blood|nerve|brain|vaccine|energy|electric|magnetic|laser|radar|computer|software|hardware|digital|network|internet|satellite|orbit|planet|astronomy|geology|mineral|metal|alloy|acid|oxygen|hydrogen|carbon|gravity|velocity|temperature|wavelength|frequency|spectrum|microscope|laboratory|experiment|formula|equation|geometry|triangle|polygon|algebra|calculus|statistics|algorithm|machine|engine|mechanical|engineering|technology|technical|robot|nuclear|radiation|thermal|optic|acoustic|hydraulic|botany|zoology|species|ecosystem|climate|weather|meteorolog|earthquake|volcano)\b",
            ],
            "ko": [
                r"(물리|화학|생물|의학|질병|병원|치료|수술|증상|진단|세포|유전|세균|바이러스|신경|혈액|장기|전기|전자|자기|에너지|기계|공학|기술|컴퓨터|디지털|통신|위성|천문|지질|광물|금속|산소|수소|탄소|원자|분자|중력|온도|파장|실험|수학|기하|삼각|방정식|통계|식물|동물|생태|기후|기상|지진|화산|방사능|원자력|약물|약학|해부)",
            ],
            "hanja": r"[醫藥病症療診癌菌胞電氣磁光熱力學數幾算機工技網核星天球地礦鐵銅銀金酸酸素物生動植農林漁]",
        },
    ),
    (
        "Law_Admin_Politics",
        {
            "en": [
                r"\b(law|legal|illegal|statute|constitution|court|judge|trial|verdict|sentence|crime|criminal|prison|police|prosecut|attorney|lawyer|contract|treaty|regulation|ordinance|decree|policy|government|state|nation|republic|democracy|parliament|congress|senate|minister|ministry|bureau|administration|administrative|official|governor|mayor|president|election|vote|party|diplomacy|diplomatic|embassy|sovereignty|territory|border|military|army|navy|war|weapon|defense|authority|jurisdiction|rights|duty|obligation|citizen|taxation|penalty|fine|sanction|censor|regime|empire|monarchy|dynasty|feudal)\b",
            ],
            "ko": [
                r"(법률|법원|재판|판결|범죄|형벌|감옥|경찰|검찰|변호사|헌법|조약|규정|법령|정책|정부|국가|민주|국회|의회|장관|행정|관청|공무원|대통령|선거|투표|정당|외교|대사관|주권|영토|국경|군대|군사|전쟁|무기|국방|권한|권리|의무|국민|시민|세금|벌금|제재|정권|제국|왕조|통치|관료|치안|수사|기소|소송|계약)",
            ],
            "hanja": r"[法律刑罪獄警檢判憲政國府官廳部省院軍兵戰武防外交黨選票權稅條規令制統治帝王皇]",
        },
    ),
    (
        "Economy_Finance",
        {
            "en": [
                r"\b(economy|economic|finance|financial|bank|banking|money|currency|cash|credit|debt|loan|interest rate|invest|investment|stock|bond|market|trade|trading|commerce|commercial|business|enterprise|company|corporation|industry|industrial|manufactur|factory|profit|revenue|income|salary|wage|price|cost|budget|capital|asset|property|wealth|tax|tariff|export|import|supply|demand|inflation|recession|bankrupt|insurance|accounting|audit|contract|consumer|retail|wholesale|commodity|merchandise|rent|mortgage|dividend|currency)\b",
            ],
            "ko": [
                r"(경제|금융|은행|화폐|현금|신용|부채|대출|이자|투자|주식|채권|시장|무역|상업|기업|회사|산업|공업|제조|공장|이익|수익|소득|급여|임금|가격|비용|예산|자본|자산|재산|관세|수출|수입|공급|수요|물가|파산|보험|회계|소비|유통|상품|임대|배당|매출|경영|영업|거래|금전|재정)",
            ],
            "hanja": r"[經貿商財產資銀幣金稅利債貸投股市價費業企社廠工營銷貨買賣匯險計酬薪]",
        },
    ),
    (
        "Education_Academic",
        {
            "en": [
                r"\b(education|educational|school|university|college|academy|academic|student|pupil|teacher|professor|scholar|study|learn|learning|teach|teaching|lecture|course|curriculum|exam|examination|test|grade|degree|diploma|research|thesis|dissertation|paper|journal|book|library|literature|literary|poetry|novel|grammar|language|linguistic|dictionary|word|sentence|writing|essay|history|historical|philosophy|philosophical|theory|theoretical|logic|logical|concept|definition|knowledge|science|discipline|scholarship|training|tuition|classroom|textbook)\b",
            ],
            "ko": [
                r"(교육|학교|대학|학원|학생|교사|선생|교수|학자|공부|학습|가르치|강의|강좌|수업|시험|성적|학위|졸업|연구|논문|학술|도서|도서관|문학|시|소설|문법|언어|사전|단어|문장|글|역사|철학|이론|논리|개념|정의|지식|학문|훈련|교실|교과서|교육과정|출판|저술|번역)",
            ],
            "hanja": r"[學校師生教講課試績研論書文詩語辭字史哲理知訓讀寫譯篇卷]",
        },
    ),
    (
        "Psychology_Emotion",
        {
            "en": [
                r"\b(mind|mental|psychology|psychological|emotion|emotional|feeling|feel|mood|spirit|spiritual|soul|heart|thought|think|thinking|memory|remember|forget|conscious|unconscious|perception|sensation|attitude|personality|character|temperament|desire|wish|hope|fear|anxiety|worry|anger|angry|sad|sadness|sorrow|grief|joy|happy|happiness|pleasure|love|affection|hate|hatred|jealous|envy|pride|shame|guilt|regret|sympathy|empathy|trust|doubt|suspicion|confidence|courage|patience|calm|stress|depress|trauma|instinct|impulse|motivation|intention|willpower|ambition|dream|imagination|impression|sentiment)\b",
            ],
            "ko": [
                r"(마음|정신|심리|감정|기분|영혼|생각|기억|의식|지각|태도|성격|성품|욕구|욕망|희망|소망|두려움|공포|불안|걱정|분노|화|슬픔|비애|기쁨|행복|즐거움|사랑|애정|증오|미움|질투|자존심|수치|부끄러|후회|동정|공감|신뢰|믿음|의심|자신감|용기|인내|평온|충동|동기|의도|의지|야망|상상|인상|정서|고민|스트레스|괴로움|외로움)",
            ],
            "hanja": r"[心神情意念想思感哀喜怒樂愛惡憎恐懼憂慮悲歡恥愧悔悟覺夢魂魄慾望志]",
        },
    ),
    (
        "Culture_Daily_Life",
        {
            "en": [
                r"\b(culture|cultural|tradition|traditional|custom|ritual|ceremony|festival|holiday|religion|religious|buddhis|christian|temple|church|art|artistic|music|song|dance|painting|theater|film|movie|sport|game|play|hobby|travel|trip|tourism|hotel|food|meal|dish|cook|cooking|drink|tea|wine|restaurant|clothes|clothing|dress|wear|house|home|room|family|parent|father|mother|child|son|daughter|husband|wife|marriage|wedding|funeral|friend|neighbor|guest|visit|greeting|etiquette|manner|fashion|beauty|clean|sleep|rest|walk|traffic|road|bus|train|airport|daily|everyday|lifestyle|life|living|leisure|entertainment|media|news|newspaper|broadcast)\b",
            ],
            "ko": [
                r"(문화|전통|풍습|관습|의식|의례|축제|명절|종교|불교|기독교|사찰|교회|예술|음악|노래|춤|그림|연극|영화|운동|경기|놀이|취미|여행|관광|숙박|음식|식사|요리|술|차|식당|옷|의복|집|가정|가족|부모|아버지|어머니|자녀|아들|딸|남편|아내|결혼|혼인|장례|친구|이웃|손님|방문|인사|예절|유행|미용|청소|수면|휴식|교통|도로|생활|일상|여가|오락|언론|방송|신문)",
            ],
            "hanja": r"[俗禮祭節宗佛道寺廟藝樂舞畫劇影戲遊旅宿食飲茶酒衣裳家室親父母子夫婦婚葬友客訪禮居活樂]",
        },
    ),
]


def classify_semantic_domain(row: pd.Series) -> str:
    """
    Deterministic, zero-leakage semantic domain classifier using ONLY dictionary
    definitions (NIKL kor_sample_def, Wiktionary vie_sample_gloss) and Hanja morphemes.
    """
    gloss = str(row.get("vie_sample_gloss", "") or "").lower()
    kdef = str(row.get("kor_sample_def", "") or "")
    hanja = str(row.get("hanja_canon", "") or "")

    scores = {}
    for domain, patterns in DOMAIN_RULES:
        score = 0.0
        for pat in patterns["en"]:
            score += 2.0 * len(re.findall(pat, gloss))
        for pat in patterns["ko"]:
            score += 2.0 * len(re.findall(pat, kdef))
        # Hanja morpheme signal is weaker tie-breaker (weight 0.8 per char match)
        h_hits = len(re.findall(patterns["hanja"], hanja))
        score += 0.8 * h_hits
        scores[domain] = score

    best_domain = max(scores, key=scores.get)
    if scores[best_domain] >= 1.6:
        return best_domain
    return "General_Abstract"


def derive_pos_group(row: pd.Series) -> str:
    """Group POS into clean, non-collinear categories."""
    vpos = str(row.get("vie_pos_macro", "") or "")
    kpos = str(row.get("kor_pos_macro", "") or "")
    if vpos == "N" and kpos == "N":
        return "Pure_Noun"
    elif vpos == "V" or (vpos == "N/V-Adj" and row.get("kor_has_hada_verb", 0) == 1):
        return "Verb_Predicative"
    elif vpos == "Adj" or row.get("kor_has_hada_adj", 0) == 1:
        return "Adj_Stative"
    elif vpos == "N":
        return "Noun_Verbalizable"  # Vie Noun, Kor N/V-hada
    else:
        return "Other_Mixed"


# =============================================================================
# 2. STATISTICAL MODELING UTILITIES (OLS HC3, VIF, COHEN f2, BETA REGRESSION)
# =============================================================================

def fit_ols_hc3(X_df: pd.DataFrame, y: np.ndarray, standardize_y: bool = False):
    """
    OLS Regression with MacKinnon-White HC3 heteroskedasticity-consistent SEs,
    standardized betas, 95% CIs, VIF, R^2, Adjusted R^2, and F-statistic.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    feat_names = list(X_df.columns)
    X_raw = X_df.to_numpy(dtype=float)
    X = np.column_stack([np.ones(n), X_raw])
    k = X.shape[1]  # including intercept

    # OLS estimate via QR / pinv for numerical stability
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    y_hat = X @ beta
    resid = y - y_hat

    # Leverage h_ii
    H_diag = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    H_diag = np.clip(H_diag, 0.0, 0.9999)

    # HC3 sandwich covariance: (X'X)^-1 X' diag(e_i^2 / (1 - h_ii)^2) X (X'X)^-1
    weights = (resid ** 2) / ((1.0 - H_diag) ** 2)
    meat = (X * weights[:, None]).T @ X
    cov_hc3 = XtX_inv @ meat @ XtX_inv
    se_hc3 = np.sqrt(np.maximum(np.diag(cov_hc3), 1e-18))

    df_resid = n - k
    t_vals = beta / se_hc3
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=df_resid)
    t_crit = stats.t.ppf(0.975, df=df_resid)
    ci_low = beta - t_crit * se_hc3
    ci_high = beta + t_crit * se_hc3

    # Fit statistics
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df_resid
    f_stat = ((ss_tot - ss_res) / (k - 1)) / (ss_res / df_resid)
    f_pval = float(stats.f.sf(f_stat, k - 1, df_resid))

    # Standardized beta (beta * SD_x / SD_y)
    sd_y = float(np.std(y, ddof=1))
    sd_x = np.std(X_raw, axis=0, ddof=1)
    std_beta = np.concatenate([[np.nan], beta[1:] * (sd_x / sd_y)])
    std_se = np.concatenate([[np.nan], se_hc3[1:] * (sd_x / sd_y)])

    # VIF for each predictor
    vifs = [np.nan]
    for j in range(X_raw.shape[1]):
        xj = X_raw[:, j]
        X_other = np.delete(X_raw, j, axis=1)
        X_other_i = np.column_stack([np.ones(n), X_other])
        b_j = np.linalg.pinv(X_other_i.T @ X_other_i) @ (X_other_i.T @ xj)
        r2_j = 1.0 - np.sum((xj - X_other_i @ b_j) ** 2) / np.sum((xj - np.mean(xj)) ** 2)
        vif_j = 1.0 / max(1.0 - r2_j, 1e-9)
        vifs.append(float(vif_j))

    coef_table = pd.DataFrame(
        {
            "predictor": ["Intercept"] + feat_names,
            "B": beta,
            "SE_HC3": se_hc3,
            "beta_std": std_beta,
            "beta_std_se": std_se,
            "t": t_vals,
            "p_value": p_vals,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "VIF": vifs,
        }
    )

    summary = {
        "n": int(n),
        "k_predictors": int(k - 1),
        "df_resid": int(df_resid),
        "r2": float(r2),
        "adj_r2": float(adj_r2),
        "f_stat": float(f_stat),
        "f_pval": float(f_pval),
        "max_vif": float(np.nanmax(vifs)),
        "rmse": float(np.sqrt(ss_res / n)),
        "cohen_f2_total": float(r2 / max(1.0 - r2, 1e-9)),
    }
    return coef_table, summary, y_hat, resid


def compute_group_cohen_f2(X_df: pd.DataFrame, y: np.ndarray, groups: dict) -> pd.DataFrame:
    """Compute partial R^2 and local Cohen's f^2 for each conceptual predictor block."""
    _, full_sum, _, _ = fit_ols_hc3(X_df, y)
    r2_full = full_sum["r2"]
    rows = []
    for gname, cols in groups.items():
        cols_present = [c for c in cols if c in X_df.columns]
        if not cols_present:
            continue
        X_red = X_df.drop(columns=cols_present)
        _, red_sum, _, _ = fit_ols_hc3(X_red, y)
        r2_red = red_sum["r2"]
        delta_r2 = max(0.0, r2_full - r2_red)
        f2 = delta_r2 / max(1.0 - r2_full, 1e-9)
        # Nested F-test
        q = len(cols_present)
        df_res = full_sum["df_resid"]
        f_nested = (delta_r2 / q) / ((1.0 - r2_full) / df_res)
        p_nested = float(stats.f.sf(f_nested, q, df_res))
        rows.append(
            {
                "predictor_block": gname,
                "n_params": q,
                "delta_r2": float(delta_r2),
                "cohen_f2": float(f2),
                "nested_F": float(f_nested),
                "p_value": p_nested,
            }
        )
    return pd.DataFrame(rows).sort_values("cohen_f2", ascending=False).reset_index(drop=True)


def fit_beta_regression_mle(X_df: pd.DataFrame, y: np.ndarray):
    """
    Beta Regression via Maximum Likelihood (Ferrari & Cribari-Neto, 2004)
    with logit link for mean mu in (0, 1) and constant precision phi > 0.
    """
    from scipy.special import expit, gammaln

    y = np.asarray(y, dtype=float)
    # Smithson & Verkuilen (2006) squeeze if any value hits 0 or 1
    n = len(y)
    if np.min(y) <= 0.0 or np.max(y) >= 1.0:
        y = (y * (n - 1) + 0.5) / n

    feat_names = list(X_df.columns)
    X_raw = X_df.to_numpy(dtype=float)
    X = np.column_stack([np.ones(n), X_raw])
    p = X.shape[1]

    # Warm start from logit-transformed OLS
    logit_y = np.log(y / (1.0 - y))
    beta_init = np.linalg.pinv(X.T @ X) @ (X.T @ logit_y)
    theta_init = np.concatenate([beta_init, [np.log(20.0)]])  # last param = log(phi)

    def neg_loglik(theta):
        b = theta[:p]
        log_phi = np.clip(theta[p], -5.0, 10.0)
        phi = np.exp(log_phi)
        eta = np.clip(X @ b, -15.0, 15.0)
        mu = np.clip(expit(eta), 1e-7, 1.0 - 1e-7)
        a = mu * phi
        b_param = (1.0 - mu) * phi
        ll = (
            gammaln(phi)
            - gammaln(a)
            - gammaln(b_param)
            + (a - 1.0) * np.log(y)
            + (b_param - 1.0) * np.log(1.0 - y)
        )
        return -float(np.sum(ll))

    res = optimize.minimize(
        neg_loglik,
        theta_init,
        method="BFGS",
        options={"maxiter": 500, "gtol": 1e-6},
    )
    theta_hat = res.x
    b_hat = theta_hat[:p]
    phi_hat = float(np.exp(theta_hat[p]))

    # Numerical Hessian for accurate standard errors
    eps = 1e-5
    dim = len(theta_hat)
    hess = np.zeros((dim, dim))
    f0 = neg_loglik(theta_hat)
    for i in range(dim):
        ei = np.zeros(dim)
        ei[i] = eps
        f_plus = neg_loglik(theta_hat + ei)
        f_minus = neg_loglik(theta_hat - ei)
        hess[i, i] = (f_plus - 2.0 * f0 + f_minus) / (eps ** 2)
        for j in range(i + 1, dim):
            ej = np.zeros(dim)
            ej[j] = eps
            f_pp = neg_loglik(theta_hat + ei + ej)
            f_pm = neg_loglik(theta_hat + ei - ej)
            f_mp = neg_loglik(theta_hat - ei + ej)
            f_mm = neg_loglik(theta_hat - ei - ej)
            h_ij = (f_pp - f_pm - f_mp + f_mm) / (4.0 * eps ** 2)
            hess[i, j] = h_ij
            hess[j, i] = h_ij

    cov = np.linalg.pinv(hess)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))[:p]
    z_vals = b_hat / se
    p_vals = 2.0 * stats.norm.sf(np.abs(z_vals))
    ci_low = b_hat - 1.96 * se
    ci_high = b_hat + 1.96 * se

    # Pseudo-R^2 (Ferrari & Cribari-Neto 2004): squared correlation between eta_hat and logit(y)
    eta_hat = X @ b_hat
    mu_hat = expit(eta_hat)
    pseudo_r2 = float(np.corrcoef(eta_hat, logit_y)[0, 1] ** 2)
    r2_mu = float(np.corrcoef(mu_hat, y)[0, 1] ** 2)

    coef_table = pd.DataFrame(
        {
            "predictor": ["Intercept"] + feat_names,
            "beta_logit": b_hat,
            "SE": se,
            "z": z_vals,
            "p_value": p_vals,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "odds_ratio_expB": np.exp(b_hat),
        }
    )
    summary = {
        "n": int(n),
        "converged": bool(res.success),
        "log_likelihood": float(-res.fun),
        "aic": float(2 * dim + 2 * res.fun),
        "bic": float(dim * np.log(n) + 2 * res.fun),
        "phi_precision": phi_hat,
        "pseudo_r2_ferrari": pseudo_r2,
        "r2_response_scale": r2_mu,
    }
    return coef_table, summary


# =============================================================================
# 3. MONTE CARLO SHAPLEY VALUES FOR RANDOM FOREST (NO EXTERNAL SHAP REQUIRED)
# =============================================================================

def compute_mc_shapley_rf(model, X_bg: np.ndarray, X_eval: np.ndarray, n_perm: int = 80, seed: int = 42):
    """
    Model-agnostic Monte Carlo Shapley values (Strumbelj & Kononenko, 2014)
    evaluated efficiently in batched predictions for RandomForestRegressor.
    Returns array of shape (n_eval, n_features).
    """
    rng = np.random.default_rng(seed)
    n_eval, n_feat = X_eval.shape
    n_bg = X_bg.shape[0]
    shap_vals = np.zeros((n_eval, n_feat), dtype=float)

    for _ in range(n_perm):
        perm = rng.permutation(n_feat)
        bg_idx = rng.integers(0, n_bg, size=n_eval)
        X_cur = X_bg[bg_idx].copy()
        prev_pred = model.predict(X_cur)
        for feat_idx in perm:
            X_cur[:, feat_idx] = X_eval[:, feat_idx]
            new_pred = model.predict(X_cur)
            shap_vals[:, feat_idx] += new_pred - prev_pred
            prev_pred = new_pred

    shap_vals /= float(n_perm)
    return shap_vals


# =============================================================================
# 4. MAIN PIPELINE
# =============================================================================

def main():
    print("=" * 72)
    print("STEP 7: PREDICTOR ENGINEERING, STATISTICAL & ML MODELING")
    print("=" * 72)

    df = pd.read_csv(DATA_DIR / "drift_spectrum_clustered.csv")
    gold = pd.read_csv(DATA_DIR / "gold_validation_350.csv")
    print(f"Loaded clustered dataset: N={len(df)} cognates")
    print(f"Loaded gold validation dataset: N={len(gold)} rows")

    # --- 4.1 Feature Engineering ---
    df["log_kor_senses"] = np.log1p(df["kor_sense_count"].astype(float))
    df["log_vie_senses"] = np.log1p(df["vie_sense_count"].astype(float))
    df["log_kor_homophones"] = np.log1p(df["kor_homophone_count"].astype(float))
    df["mean_contextual_disp"] = 0.5 * (df["bge_m3_disp_kor"] + df["bge_m3_disp_vie"])
    df["is_wasei_kango"] = df["is_wasei_kango_wikt"].astype(int)
    df["is_reversed"] = df["is_reversed"].astype(int)
    df["pos_group"] = df.apply(derive_pos_group, axis=1)
    df["semantic_domain"] = df.apply(classify_semantic_domain, axis=1)

    print("\n--- Engineered Semantic Domain Distribution ---")
    dom_stats = (
        df.groupby("semantic_domain")["ensemble_drift_z"]
        .agg(["count", "mean", "median", "std"])
        .sort_values("mean")
    )
    print(dom_stats.to_string())

    print("\n--- Engineered POS Group Distribution ---")
    pos_stats = (
        df.groupby("pos_group")["ensemble_drift_z"]
        .agg(["count", "mean", "median", "std"])
        .sort_values("mean")
    )
    print(pos_stats.to_string())

    # Save enriched predictor matrix
    df.to_csv(DATA_DIR / "step7_predictor_matrix.csv", index=False, encoding="utf-8-sig")
    print(f"\nSaved enriched predictor matrix -> {DATA_DIR / 'step7_predictor_matrix.csv'}")

    # --- 4.2 Design Matrix Construction ---
    # Reference categories:
    #   POS: Pure_Noun
    #   Semantic Domain: General_Abstract
    pos_dummies = pd.get_dummies(df["pos_group"], prefix="POS", dtype=float)
    pos_cols = [c for c in sorted(pos_dummies.columns) if c != "POS_Pure_Noun"]

    dom_dummies = pd.get_dummies(df["semantic_domain"], prefix="DOM", dtype=float)
    dom_cols = [c for c in sorted(dom_dummies.columns) if c != "DOM_General_Abstract"]

    base_num_cols = [
        "mean_log_freq",
        "freq_asymmetry",
        "log_kor_senses",
        "log_vie_senses",
        "log_kor_homophones",
        "is_reversed",
        "is_wasei_kango",
    ]

    X_1A = pd.concat([df[base_num_cols], pos_dummies[pos_cols], dom_dummies[dom_cols]], axis=1)
    X_1B = pd.concat(
        [df[base_num_cols + ["mean_contextual_disp"]], pos_dummies[pos_cols], dom_dummies[dom_cols]],
        axis=1,
    )

    y_ens = df["ensemble_drift_z"].to_numpy(dtype=float)
    y_bge = df["bge_m3_d_global"].to_numpy(dtype=float)
    y_labse = df["labse_d_global"].to_numpy(dtype=float)
    y_xlmr = df["xlmr_large_d_global"].to_numpy(dtype=float)

    # --- 4.3 Model 1A & Model 1B: OLS with HC3 Robust SE ---
    coef_1A, sum_1A, yhat_1A, resid_1A = fit_ols_hc3(X_1A, y_ens)
    coef_1B, sum_1B, yhat_1B, resid_1B = fit_ols_hc3(X_1B, y_ens)

    print("\n=== MODEL 1A: OLS HC3 (Pure Lexical/External Predictors -> ensemble_drift_z) ===")
    print(f"N={sum_1A['n']}, R2={sum_1A['r2']:.4f}, Adj-R2={sum_1A['adj_r2']:.4f}, F={sum_1A['f_stat']:.2f} (p={sum_1A['f_pval']:.2e}), Max VIF={sum_1A['max_vif']:.2f}")
    print(coef_1A.to_string(index=False))

    print("\n=== MODEL 1B: OLS HC3 (Full + Contextual Dispersion -> ensemble_drift_z) ===")
    print(f"N={sum_1B['n']}, R2={sum_1B['r2']:.4f}, Adj-R2={sum_1B['adj_r2']:.4f}, F={sum_1B['f_stat']:.2f} (p={sum_1B['f_pval']:.2e}), Max VIF={sum_1B['max_vif']:.2f}")
    print(coef_1B.to_string(index=False))

    # Block Cohen's f^2
    blocks_1A = {
        "Hangul_Homophony (H2b)": ["log_kor_homophones"],
        "Frequency_Conformity (H1)": ["mean_log_freq"],
        "Frequency_Asymmetry": ["freq_asymmetry"],
        "Dictionary_Polysemy (H2a)": ["log_kor_senses", "log_vie_senses"],
        "Semantic_Domain (H5)": dom_cols,
        "POS_Category": pos_cols,
        "Order_Reversal_ABBA (H3)": ["is_reversed"],
        "Wasei_Kango_Stratum (H4)": ["is_wasei_kango"],
    }
    f2_1A = compute_group_cohen_f2(X_1A, y_ens, blocks_1A)
    blocks_1B = dict(blocks_1A)
    blocks_1B["Contextual_Dispersion (H2a_ext)"] = ["mean_contextual_disp"]
    f2_1B = compute_group_cohen_f2(X_1B, y_ens, blocks_1B)

    print("\n--- Block Effect Sizes (Cohen's f^2, Model 1A) ---")
    print(f2_1A.to_string(index=False))

    # --- 4.4 Model 2: Beta Regression MLE on bge_m3_d_global in (0,1) ---
    coef_beta, sum_beta = fit_beta_regression_mle(X_1A, y_bge)
    print("\n=== MODEL 2: BETA REGRESSION MLE (Y = bge_m3_d_global, Pure Lexical) ===")
    print(f"Converged={sum_beta['converged']}, Pseudo-R2={sum_beta['pseudo_r2_ferrari']:.4f}, Response-R2={sum_beta['r2_response_scale']:.4f}, phi={sum_beta['phi_precision']:.2f}")
    print(coef_beta.to_string(index=False))

    # --- 4.5 Model 3: Robustness Checks (BGE-M3, LaBSE, XLM-R, Human Gold n=345) ---
    coef_bge_ols, sum_bge_ols, _, _ = fit_ols_hc3(X_1A, y_bge)
    coef_labse_ols, sum_labse_ols, _, _ = fit_ols_hc3(X_1A, y_labse)
    coef_xlmr_ols, sum_xlmr_ols, _, _ = fit_ols_hc3(X_1A, y_xlmr)

    # Merge gold_validation_350 (lexical pairs only, n=345) with engineered features
    gold_lex = gold[gold["is_proper_noun_noise"] == False].copy()
    gold_lex = gold_lex.merge(
        df[["cognate_id", "log_kor_senses", "log_vie_senses", "log_kor_homophones",
            "mean_contextual_disp", "is_wasei_kango", "pos_group", "semantic_domain"]],
        on="cognate_id",
        how="left",
        suffixes=("", "_df"),
    )
    gold_lex["human_drift_score"] = 4.0 - gold_lex["human_durel_mean"].astype(float)

    g_pos = pd.get_dummies(gold_lex["pos_group"], prefix="POS", dtype=float).reindex(columns=pos_cols, fill_value=0.0)
    g_dom = pd.get_dummies(gold_lex["semantic_domain"], prefix="DOM", dtype=float).reindex(columns=dom_cols, fill_value=0.0)
    X_gold = pd.concat([gold_lex[base_num_cols].reset_index(drop=True), g_pos.reset_index(drop=True), g_dom.reset_index(drop=True)], axis=1)
    y_gold = gold_lex["human_drift_score"].to_numpy(dtype=float)

    coef_gold, sum_gold, _, _ = fit_ols_hc3(X_gold, y_gold)
    print(f"\n=== MODEL 3D: ROBUSTNESS ON HUMAN GOLD STANDARD (n={sum_gold['n']}, Y = 4 - human_durel_mean) ===")
    print(f"R2={sum_gold['r2']:.4f}, Adj-R2={sum_gold['adj_r2']:.4f}, F={sum_gold['f_stat']:.2f} (p={sum_gold['f_pval']:.2e})")
    print(coef_gold[["predictor", "B", "beta_std", "t", "p_value"]].to_string(index=False))

    # Build consolidated robustness comparison table
    rob_df = pd.DataFrame({"predictor": coef_1A["predictor"]})
    for label, ctab in [
        ("Ensemble_Z", coef_1A),
        ("BGE_M3", coef_bge_ols),
        ("LaBSE", coef_labse_ols),
        ("XLMR", coef_xlmr_ols),
        ("Human_Gold_345", coef_gold),
    ]:
        rob_df[f"{label}_beta_std"] = ctab["beta_std"].values
        rob_df[f"{label}_p"] = ctab["p_value"].values

    # --- 4.6 Direct Hypothesis Tests (H1–H5) ---
    hyp_results = {}

    # H1: Law of Conformity (mean_log_freq vs ensemble_drift_z & human_drift_score)
    r_h1_ai, p_h1_ai = stats.spearmanr(df["mean_log_freq"], y_ens)
    r_h1_hu, p_h1_hu = stats.spearmanr(gold_lex["mean_log_freq"], y_gold)
    b_h1 = coef_1A.loc[coef_1A["predictor"] == "mean_log_freq"].iloc[0]
    hyp_results["H1_Conformity"] = {
        "spearman_ai": float(r_h1_ai),
        "spearman_ai_p": float(p_h1_ai),
        "spearman_human": float(r_h1_hu),
        "spearman_human_p": float(p_h1_hu),
        "ols_beta_std": float(b_h1["beta_std"]),
        "ols_p": float(b_h1["p_value"]),
        "supported": bool(b_h1["beta_std"] < 0 and b_h1["p_value"] < 0.05),
    }

    # H2: Law of Innovation (Polysemy + Contextual Dispersion + Hangul Homophony)
    r_h2_ks, p_h2_ks = stats.spearmanr(df["kor_sense_count"], y_ens)
    r_h2_vs, p_h2_vs = stats.spearmanr(df["vie_sense_count"], y_ens)
    r_h2_disp, p_h2_disp = stats.spearmanr(df["mean_contextual_disp"], y_ens)
    r_h2_hom, p_h2_hom = stats.spearmanr(df["kor_homophone_count"], y_ens)
    r_h2_hom_hu, p_h2_hom_hu = stats.spearmanr(gold_lex["kor_homophone_count"], y_gold)
    b_ks = coef_1A.loc[coef_1A["predictor"] == "log_kor_senses"].iloc[0]
    b_vs = coef_1A.loc[coef_1A["predictor"] == "log_vie_senses"].iloc[0]
    b_hom = coef_1A.loc[coef_1A["predictor"] == "log_kor_homophones"].iloc[0]
    b_disp = coef_1B.loc[coef_1B["predictor"] == "mean_contextual_disp"].iloc[0]
    hyp_results["H2_Innovation_Homophony"] = {
        "spearman_kor_senses": float(r_h2_ks),
        "spearman_kor_senses_p": float(p_h2_ks),
        "spearman_vie_senses": float(r_h2_vs),
        "spearman_vie_senses_p": float(p_h2_vs),
        "spearman_contextual_disp": float(r_h2_disp),
        "spearman_contextual_disp_p": float(p_h2_disp),
        "spearman_kor_homophones_ai": float(r_h2_hom),
        "spearman_kor_homophones_ai_p": float(p_h2_hom),
        "spearman_kor_homophones_human": float(r_h2_hom_hu),
        "spearman_kor_homophones_human_p": float(p_h2_hom_hu),
        "ols_beta_kor_senses": float(b_ks["beta_std"]),
        "ols_p_kor_senses": float(b_ks["p_value"]),
        "ols_beta_vie_senses": float(b_vs["beta_std"]),
        "ols_p_vie_senses": float(b_vs["p_value"]),
        "ols_beta_homophones": float(b_hom["beta_std"]),
        "ols_p_homophones": float(b_hom["p_value"]),
        "ols1B_beta_disp": float(b_disp["beta_std"]),
        "ols1B_p_disp": float(b_disp["p_value"]),
    }

    # H3: Morpheme Order Reversal (AB-BA vs AB-AB)
    g_abba = df.loc[df["is_reversed"] == 1, "ensemble_drift_z"]
    g_abab = df.loc[df["is_reversed"] == 0, "ensemble_drift_z"]
    u_h3, p_u_h3 = stats.mannwhitneyu(g_abba, g_abab, alternative="two-sided")
    t_h3, p_t_h3 = stats.ttest_ind(g_abba, g_abab, equal_var=False)
    pooled_sd_h3 = np.sqrt(((len(g_abba) - 1) * g_abba.var() + (len(g_abab) - 1) * g_abab.var()) / (len(g_abba) + len(g_abab) - 2))
    d_h3 = (g_abba.mean() - g_abab.mean()) / pooled_sd_h3
    b_h3 = coef_1A.loc[coef_1A["predictor"] == "is_reversed"].iloc[0]

    # Sub-breakdown of AB-BA: pure_reversed vs one_sided_parallel
    g_pure_rev = df.loc[df["parallel_coexistence"] == "pure_reversed", "ensemble_drift_z"]
    g_one_side = df.loc[df["parallel_coexistence"] == "one_sided_parallel", "ensemble_drift_z"]
    hyp_results["H3_Order_Reversal"] = {
        "n_abba": int(len(g_abba)),
        "mean_abba": float(g_abba.mean()),
        "n_abab": int(len(g_abab)),
        "mean_abab": float(g_abab.mean()),
        "mannwhitney_U": float(u_h3),
        "mannwhitney_p": float(p_u_h3),
        "welch_t": float(t_h3),
        "welch_p": float(p_t_h3),
        "cohen_d": float(d_h3),
        "ols_B": float(b_h3["B"]),
        "ols_beta_std": float(b_h3["beta_std"]),
        "ols_p": float(b_h3["p_value"]),
        "n_pure_reversed": int(len(g_pure_rev)),
        "mean_pure_reversed": float(g_pure_rev.mean()),
        "n_one_sided_parallel": int(len(g_one_side)),
        "mean_one_sided_parallel": float(g_one_side.mean()),
    }

    # H4: Historical Lexical Stratum (Wasei-kango vs Classical)
    g_was = df.loc[df["is_wasei_kango"] == 1, "ensemble_drift_z"]
    g_cla = df.loc[df["is_wasei_kango"] == 0, "ensemble_drift_z"]
    u_h4, p_u_h4 = stats.mannwhitneyu(g_was, g_cla, alternative="two-sided")
    t_h4, p_t_h4 = stats.ttest_ind(g_was, g_cla, equal_var=False)
    pooled_sd_h4 = np.sqrt(((len(g_was) - 1) * g_was.var() + (len(g_cla) - 1) * g_cla.var()) / (len(g_was) + len(g_cla) - 2))
    d_h4 = (g_was.mean() - g_cla.mean()) / pooled_sd_h4
    b_h4 = coef_1A.loc[coef_1A["predictor"] == "is_wasei_kango"].iloc[0]
    hyp_results["H4_Wasei_Kango"] = {
        "n_wasei": int(len(g_was)),
        "mean_wasei": float(g_was.mean()),
        "n_classical": int(len(g_cla)),
        "mean_classical": float(g_cla.mean()),
        "mannwhitney_U": float(u_h4),
        "mannwhitney_p": float(p_u_h4),
        "welch_t": float(t_h4),
        "welch_p": float(p_t_h4),
        "cohen_d": float(d_h4),
        "ols_B": float(b_h4["B"]),
        "ols_beta_std": float(b_h4["beta_std"]),
        "ols_p": float(b_h4["p_value"]),
    }

    # H5: Semantic Domain (Kruskal-Wallis + eta^2)
    dom_groups = [grp["ensemble_drift_z"].values for _, grp in df.groupby("semantic_domain")]
    kw_h5, kw_p5 = stats.kruskal(*dom_groups)
    eta2_h5 = (kw_h5 - len(dom_groups) + 1) / (len(df) - len(dom_groups))
    hyp_results["H5_Semantic_Domain"] = {
        "kruskal_H": float(kw_h5),
        "kruskal_p": float(kw_p5),
        "epsilon_sq_eta2": float(eta2_h5),
        "domain_means": dom_stats["mean"].to_dict(),
        "domain_counts": dom_stats["count"].astype(int).to_dict(),
    }

    # --- 4.7 Model 4: Random Forest (5-fold CV) + Permutation Importance + SHAP + PDP ---
    print("\n=== MODEL 4: RANDOM FOREST REGRESSOR (5-FOLD CV) + PERMUTATION + SHAP ===")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # Compare OLS vs RF in 5-fold CV on Model 1A (Pure Lexical) and Model 1B (Full)
    ols_cv_1A = cross_val_predict(Ridge(alpha=1e-6), X_1A, y_ens, cv=kf)
    ols_cv_1B = cross_val_predict(Ridge(alpha=1e-6), X_1B, y_ens, cv=kf)

    rf_1A = RandomForestRegressor(
        n_estimators=500, max_depth=12, min_samples_leaf=5, max_features="sqrt", random_state=42, n_jobs=1
    )
    rf_1B = RandomForestRegressor(
        n_estimators=500, max_depth=12, min_samples_leaf=5, max_features="sqrt", random_state=42, n_jobs=1
    )

    rf_cv_1A = cross_val_predict(rf_1A, X_1A, y_ens, cv=kf)
    rf_cv_1B = cross_val_predict(rf_1B, X_1B, y_ens, cv=kf)

    cv_metrics = {
        "OLS_1A_CV_R2": float(r2_score(y_ens, ols_cv_1A)),
        "OLS_1A_CV_RMSE": float(np.sqrt(mean_squared_error(y_ens, ols_cv_1A))),
        "RF_1A_CV_R2": float(r2_score(y_ens, rf_cv_1A)),
        "RF_1A_CV_RMSE": float(np.sqrt(mean_squared_error(y_ens, rf_cv_1A))),
        "RF_1A_CV_MAE": float(mean_absolute_error(y_ens, rf_cv_1A)),
        "Nonlinearity_Gain_1A": float(r2_score(y_ens, rf_cv_1A) - r2_score(y_ens, ols_cv_1A)),
        "OLS_1B_CV_R2": float(r2_score(y_ens, ols_cv_1B)),
        "OLS_1B_CV_RMSE": float(np.sqrt(mean_squared_error(y_ens, ols_cv_1B))),
        "RF_1B_CV_R2": float(r2_score(y_ens, rf_cv_1B)),
        "RF_1B_CV_RMSE": float(np.sqrt(mean_squared_error(y_ens, rf_cv_1B))),
        "RF_1B_CV_MAE": float(mean_absolute_error(y_ens, rf_cv_1B)),
        "Nonlinearity_Gain_1B": float(r2_score(y_ens, rf_cv_1B) - r2_score(y_ens, ols_cv_1B)),
    }
    for k_m, v_m in cv_metrics.items():
        print(f"  {k_m}: {v_m:.4f}")

    # Fit full RF_1A for Permutation Importance (OOB/CV-style) and Monte Carlo SHAP
    rf_1A.fit(X_1A, y_ens)
    # Out-of-fold permutation importance across 5 folds for unbiased importance
    perm_scores_folds = []
    for train_idx, val_idx in kf.split(X_1A):
        rf_fold = RandomForestRegressor(
            n_estimators=300, max_depth=12, min_samples_leaf=5, max_features="sqrt", random_state=42, n_jobs=1
        )
        rf_fold.fit(X_1A.iloc[train_idx], y_ens[train_idx])
        pi = permutation_importance(
            rf_fold, X_1A.iloc[val_idx], y_ens[val_idx], n_repeats=15, random_state=42, scoring="r2", n_jobs=1
        )
        perm_scores_folds.append(pi.importances_mean)
    perm_mean = np.mean(perm_scores_folds, axis=0)
    perm_sd = np.std(perm_scores_folds, axis=0)

    # Stratified sample of 400 cognates across drift deciles for Monte Carlo SHAP
    df_idx_strat = (
        df.assign(decile=pd.qcut(df["ensemble_drift_z"], 10, labels=False))
        .groupby("decile", group_keys=False)
        .apply(lambda g: g.sample(min(len(g), 40), random_state=42))
        .index.to_numpy()
    )
    X_bg = X_1A.sample(400, random_state=42).to_numpy(dtype=float)
    X_eval = X_1A.iloc[df_idx_strat].to_numpy(dtype=float)
    print(f"Computing Monte Carlo SHAP on n={len(df_idx_strat)} stratified cognates (80 permutations)...")
    shap_matrix = compute_mc_shapley_rf(rf_1A, X_bg, X_eval, n_perm=80, seed=42)
    mean_abs_shap = np.mean(np.abs(shap_matrix), axis=0)

    imp_df = pd.DataFrame(
        {
            "predictor": list(X_1A.columns),
            "perm_importance_r2_mean": perm_mean,
            "perm_importance_r2_sd": perm_sd,
            "mean_abs_shap": mean_abs_shap,
            "rf_gini_importance": rf_1A.feature_importances_,
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    print("\n--- Random Forest Feature Importance (SHAP & OOF Permutation R2) ---")
    print(imp_df.to_string(index=False))

    # Save SHAP arrays for plotting
    np.savez(
        DATA_DIR / "step7_shap_values.npz",
        shap_matrix=shap_matrix,
        X_eval=X_eval,
        feature_names=np.array(list(X_1A.columns)),
        eval_indices=df_idx_strat,
    )

    # Partial Dependence curves for 4 key continuous features
    pdp_data = {}
    for feat in ["log_kor_homophones", "mean_log_freq", "freq_asymmetry", "log_kor_senses"]:
        col_i = list(X_1A.columns).index(feat)
        grid = np.linspace(np.percentile(X_1A[feat], 2), np.percentile(X_1A[feat], 98), 25)
        X_base = X_1A.to_numpy(dtype=float)
        preds_mean = []
        preds_q25 = []
        preds_q75 = []
        for val in grid:
            X_tmp = X_base.copy()
            X_tmp[:, col_i] = val
            p_vec = rf_1A.predict(X_tmp)
            preds_mean.append(float(np.mean(p_vec)))
            preds_q25.append(float(np.percentile(p_vec, 25)))
            preds_q75.append(float(np.percentile(p_vec, 75)))
        pdp_data[feat] = {
            "grid": [float(v) for v in grid],
            "mean": preds_mean,
            "q25": preds_q25,
            "q75": preds_q75,
        }

    # --- 4.8 Top 300 Dangerous False Friends (Product 5 of Proposal) ---
    # Pedagogical Risk Index = normalized mean_log_freq * normalized ensemble_drift_z
    ff_pool = df[df["cluster_gmm3_label"] == "3_False_Friends"].copy()
    f_norm = (ff_pool["mean_log_freq"] - ff_pool["mean_log_freq"].min()) / (ff_pool["mean_log_freq"].max() - ff_pool["mean_log_freq"].min())
    d_norm = (ff_pool["ensemble_drift_z"] - ff_pool["ensemble_drift_z"].min()) / (ff_pool["ensemble_drift_z"].max() - ff_pool["ensemble_drift_z"].min())
    ff_pool["pedagogical_risk_score"] = 0.55 * f_norm + 0.45 * d_norm
    top300_cols = [
        "cognate_id", "hanja_canon", "order_type", "kor_word", "vie_word",
        "f_kor", "f_vie", "mean_log_freq", "kor_homophone_count",
        "semantic_domain", "pos_group", "ensemble_drift_z", "bge_m3_d_global",
        "labse_d_global", "prelim_mechanism_tag", "pedagogical_risk_score",
        "kor_sample_def", "vie_sample_gloss",
    ]
    top300 = ff_pool.sort_values("pedagogical_risk_score", ascending=False).head(300)[top300_cols]
    top300.insert(0, "risk_rank", range(1, len(top300) + 1))
    top300.to_csv(DATA_DIR / "top300_dangerous_false_friends.csv", index=False, encoding="utf-8-sig")
    print(f"\nSaved Top 300 Dangerous False Friends -> {DATA_DIR / 'top300_dangerous_false_friends.csv'}")

    # --- 4.9 Save All Tabular & JSON Outputs ---
    coef_1A.to_csv(DATA_DIR / "step7_ols_model1A_pure_lexical.csv", index=False, encoding="utf-8-sig")
    coef_1B.to_csv(DATA_DIR / "step7_ols_model1B_full.csv", index=False, encoding="utf-8-sig")
    coef_beta.to_csv(DATA_DIR / "step7_beta_regression_model2.csv", index=False, encoding="utf-8-sig")
    rob_df.to_csv(DATA_DIR / "step7_robustness_comparison.csv", index=False, encoding="utf-8-sig")
    f2_1A.to_csv(DATA_DIR / "step7_cohen_f2_blocks.csv", index=False, encoding="utf-8-sig")
    imp_df.to_csv(DATA_DIR / "step7_rf_importance_shap.csv", index=False, encoding="utf-8-sig")

    full_json = {
        "dataset_n": int(len(df)),
        "gold_lexical_n": int(len(gold_lex)),
        "model_1A_ols_hc3_pure": sum_1A,
        "model_1B_ols_hc3_full": sum_1B,
        "model_2_beta_mle": sum_beta,
        "model_3_robustness_summaries": {
            "bge_m3_d_global": sum_bge_ols,
            "labse_d_global": sum_labse_ols,
            "xlmr_large_d_global": sum_xlmr_ols,
            "human_gold_345": sum_gold,
        },
        "model_4_rf_cv": cv_metrics,
        "hypotheses": hyp_results,
        "pdp_curves": pdp_data,
    }
    with open(DATA_DIR / "step7_modeling_results.json", "w", encoding="utf-8") as f:
        json.dump(full_json, f, ensure_ascii=False, indent=2)

    print(f"Saved JSON summary -> {DATA_DIR / 'step7_modeling_results.json'}")
    print("\n=== HYPOTHESIS SUMMARY ===")
    print(json.dumps(hyp_results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
