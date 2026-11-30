# Phishing Website Detection — FilteredClassifier & Information Gain Benchmark

A leak-free `scikit-learn` pipeline implementation replicating WEKA's **`FilteredClassifier`** architecture for automated phishing website detection. Built on the **UCI Phishing Websites Dataset (ID 327)** expanded with **15 domain-engineered URL, lexical, and DOM security features** (**45 features total**), this repository benchmarks classical C4.5/J48 decision trees against Random Forest ensembles under **50% Information Gain dimensionality reduction**.

---

## Table of Contents
1. [Why FilteredClassifier?](#1-why-filteredclassifier)
2. [How the Pipeline Works](#2-how-the-pipeline-works)
3. [Dataset & 45-Feature Engineering](#3-dataset--45-feature-engineering)
4. [Evaluated Model Variants](#4-evaluated-model-variants)
5. [Experimental Results](#5-experimental-results)
6. [Key Findings & Architectural Takeaways](#6-key-findings--architectural-takeaways)
7. [Repository Structure](#7-repository-structure)
8. [Setup & Execution](#8-setup--execution)
9. [References](#9-references)

---

## 1. Why FilteredClassifier?

Traditional anti-phishing defenses rely on static blacklists and manual heuristics, both of which fail against zero-day phishing campaigns and dynamically obfuscated URLs. Machine learning models solve this by inspecting structural patterns in a website's URL, TLS certificate state, domain registration metadata, and Document Object Model (DOM).

However, extracting dozens of webpage attributes in real time—especially external WHOIS age, DNS records, and web traffic ranks—adds latency and network overhead. This project investigates two core questions:
1. **Can we cut the feature space by 50% using Information Gain without sacrificing detection accuracy?**
2. **How do single pruned decision trees compare against Random Forest ensembles before and after dimensionality reduction?**

### Preventing Data Leakage
A common pitfall in feature-selection experiments is ranking features across the *entire* dataset before splitting into training and test sets. Doing so allows test-set label distributions to influence which features are chosen, inflating accuracy artificially.

WEKA's **`FilteredClassifier`** (`weka.classifiers.meta.FilteredClassifier`) solves this by binding a **preprocessing filter** and a **base classifier** into a single atomic unit. In Python, `sklearn.pipeline.Pipeline` enforces the exact same guarantee:
* During **10-fold stratified cross-validation**, the Information Gain selector is fit **strictly on the 9 training folds**, selecting the top 50% features.
* The held-out validation fold is transformed using that **frozen feature mask** without recalculating scores—guaranteeing zero data leakage.

---

## 2. How the Pipeline Works

```text
┌───────────────────────────┐
│   UCI Dataset (ID 327)    │  11,055 websites × 30 ternary attributes {-1, 0, 1}
└─────────────┬─────────────┘
              │
              ▼
┌───────────────────────────┐
│    Feature Engineering    │  Appends 15 explicit URL/lexical/DOM features → 45 total
└─────────────┬─────────────┘
              │
              ▼
┌───────────────────────────┐
│   FilteredClassifier      │
│  ┌─────────────────────┐  │
│  │  Filter Step        │  │  Pass-through OR SelectKBest (Discrete InfoGain, k=23)
│  └──────────┬──────────┘  │
│             ▼             │
│  ┌─────────────────────┐  │
│  │  Base Classifier    │  │  Pruned Entropy Tree (J48) OR Random Forest (100 trees)
│  └─────────────────────┘  │
└─────────────┬─────────────┘
              │
              ▼
┌───────────────────────────┐
│  Evaluation & Artifacts   │  10-Fold CV, 80/20 Holdout, Latency, MCC, SVG Reports
└───────────────────────────┘
```

### Discrete Information Gain (`InfoGainAttributeEval`)
To rank attributes without losing predictive power, each feature $X_j$ is scored by how much uncertainty (Shannon entropy) it removes about the target class $Y \in \{0:\text{Phishing},\ 1:\text{Legitimate}\}$:

$$IG(Y, X_j) = H(Y) - H(Y \mid X_j)$$

Because all attributes in this benchmark take discrete ternary values in $\{-1, 0, 1\}$ (*Phishing*, *Suspicious*, *Legitimate*), the pipeline uses `mutual_info_classif(..., discrete_features=True)`. This computes exact discrete conditional entropy rather than continuous k-nearest-neighbor approximations, directly matching WEKA's `InfoGainAttributeEval`.

---

## 3. Dataset & 45-Feature Engineering

* **Base Dataset:** UCI Machine Learning Repository — Phishing Websites Dataset (ID 327), containing **11,055 samples** across **30 structural URL, domain, and DOM attributes**.
* **Extended Feature Space (45 Features):** Alongside the 30 base attributes, `engineer_combined_features()` in `src/train.py` constructs **15 explicit security indicators** encoded in $\{-1, 0, 1\}$:

| # | Added Feature Name | Derived From (UCI Attributes) | Signal Captured |
| :-: | :--- | :--- | :--- |
| 1 | `feat_url_length` | `url_length` | Abnormally long URLs used to hide malicious paths |
| 2 | `feat_ip_address_in_url` | `having_ip_address` | Raw IPv4/hexadecimal hostnames replacing domain names |
| 3 | `feat_url_shortening` | `shortining_service` | Obfuscated redirects via URL shorteners |
| 4 | `feat_https_protocol` | `https_token` | Deceptive `http`/`https` tokens embedded inside the domain |
| 5 | `feat_ssl_certificate` | `sslfinal_state` | HTTPS presence, certificate issuer trust, and certificate age |
| 6 | `feat_suspicious_keywords` | `abnormal_url`, `prefix_suffix`, `https_token` | Composite lexical suspicion score (`sign` aggregation) |
| 7 | `feat_num_subdomains` | `having_sub_domain` | Multi-level subdomain spoofing |
| 8 | `feat_special_characters` | `having_at_symbol`, `double_slash_redirecting`, `prefix_suffix` | Composite `@`, `//`, and hyphen `-` obfuscation score |
| 9 | `feat_domain_age` | `age_of_domain` | Short-lived throwaway domains (< 6 months) |
| 10 | `feat_domain_registration_length` | `domain_registration_length` | Domains registered for ≤ 1 year |
| 11 | `feat_favicon_analysis` | `favicon` | Favicons loaded from external third-party domains |
| 12 | `feat_external_links` | `request_url`, `url_of_anchor`, `links_in_tags`, `links_pointing_to_page` | Composite cross-domain resource and anchor ratio |
| 13 | `feat_website_redirection` | `redirect`, `double_slash_redirecting` | Composite HTTP/URL redirection chain behavior |
| 14 | `feat_login_form_detection` | `sfh`, `submitting_to_email` | Empty/external Server Form Handlers (`SFH`) and `mailto:` credential harvesting |
| 15 | `feat_dns_record_analysis` | `dnsrecord` | Missing or invalid DNS resolution records |

---

## 4. Evaluated Model Variants

1. **`FC_Default_J48` (45 Features):** Identity pass-through filter paired with an entropy-based Decision Tree (`ccp_alpha=0.001`), replicating WEKA's default `FilteredClassifier` + `J48` baseline on pre-discretized data.
2. **`FC_InfoGain50_J48` (Top 23 of 45 Features — 50% Reduction):** `SelectKBest` (discrete Information Gain, $k=23$) paired with a pruned J48-equivalent Decision Tree.
3. **`FC_InfoGain50_RF` (Top 23 of 45 Features — 50% Reduction):** `SelectKBest` (discrete Information Gain, $k=23$) paired with a 100-tree Random Forest classifier.
4. **`FC_Full45_RF` (All 45 Features):** Pass-through filter paired with a 100-tree Random Forest classifier to measure upper-bound ensemble performance on the combined feature space.

---

## 5. Experimental Results

### A. 10-Fold Stratified Cross-Validation (11,055 Samples, 45 Combined Features)

| Model | Features Used | CV Accuracy (%) | CV Precision (%) | CV Recall (%) | CV F1-Score (%) | CV MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FC_Default_J48`** | 45 | 94.22 | 94.17 | 95.55 | 94.85 | 0.8829 |
| **`FC_InfoGain50_J48`** | 23 (50%) | 93.80 | 93.94 | 95.03 | 94.47 | 0.8746 |
| **`FC_InfoGain50_RF`** | 23 (50%) | **96.54** | **96.32** | **97.53** | **96.92** | **0.9300** |
| **`FC_Full45_RF`** | 45 | **97.27** | **97.04** | **98.10** | **97.56** | **0.9447** |

### B. 80/20 Stratified Holdout Evaluation & Latency Profiling (2,211 Test Samples)

| Model | Features Used | Test Accuracy (%) | Test Precision (%) | Test Recall (%) | Test F1-Score (%) | Test MCC | Train Time (s) | Test Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FC_Default_J48`** | 45 | 94.80 | 95.07 | 95.61 | 95.34 | 0.8946 | 0.1302 | **0.0040** |
| **`FC_InfoGain50_J48`** | 23 (50%) | 94.35 | 94.38 | 95.53 | 94.95 | 0.8854 | 0.2408 | 0.0049 |
| **`FC_InfoGain50_RF`** | 23 (50%) | **96.97** | **96.71** | **97.89** | **97.30** | **0.9386** | 0.7168 | 0.0681 |
| **`FC_Full45_RF`** | 45 | **97.56** | **97.19** | **98.46** | **97.82** | **0.9505** | 0.5333 | 0.0684 |

### C. Comparison with Published Literature Benchmarks

| Study / Model | Features | Test Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | MCC | Test Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Alazaidah et al. (2024) — WEKA `FilteredClassifier` / `J48` | 30 | 90.76 | — | — | — | 0.8340 | — |
| Alazaidah et al. (2024) — `InfoGain` (50%) + Random Forest | 15 | 96.58 | — | — | — | — | — |
| Shahrivari et al. (2020) — Random Forest | 30 | 97.27 | — | — | — | — | 0.0219 |
| Shahrivari et al. (2020) — XGBoost | 30 | 98.32 | 98.72 | 98.10 | 97.68 | — | 0.0062 |
| **Ours — `FC_Default_J48`** | 45 | 94.80 | 95.07 | 95.61 | 95.34 | 0.8946 | **0.0040** |
| **Ours — `FC_InfoGain50_RF` (50% Reduced)** | 23 | **96.97** | **96.71** | **97.89** | **97.30** | **0.9386** | 0.0681 |
| **Ours — `FC_Full45_RF` (Full Combined)** | 45 | **97.56** | **97.19** | **98.46** | **97.82** | **0.9505** | 0.0684 |

---

## 6. Key Findings & Architectural Takeaways

1. **50% Dimensionality Reduction Preserves Ensemble Accuracy:**
   Compressing the 45-feature space down to the top 23 Information Gain attributes (`FC_InfoGain50_RF`) achieves **96.97% holdout accuracy**, **97.89% recall**, and a **0.9386 MCC**—exceeding Alazaidah et al.'s 50%-reduced Random Forest benchmark (**96.58%**) while cutting runtime feature requirements in half.
2. **Ensembles Are Essential After Feature Pruning:**
   Under the same 50% feature reduction, the single decision tree (`FC_InfoGain50_J48`) drops from **94.80% $\rightarrow$ 94.35%** accuracy (and **0.8946 $\rightarrow$ 0.8854** MCC). A single greedy tree loses backup split candidates when half the attributes are removed, whereas Random Forest's 100-tree bagging absorbs that variance.
3. **Domain Feature Engineering Lifts Ceiling Performance:**
   Adding the 15 domain-engineered features boosts full Random Forest holdout accuracy to **97.56%** (**0.9505 MCC**, **98.46% recall**), outperforming Shahrivari et al.'s 30-feature Random Forest baseline (**97.27%**).
4. **Latency vs. Recall Deployment Trade-Off:**
   * **`FC_Default_J48`** scores 2,211 URLs in **0.0040 seconds** (~1.8 microseconds per URL), making it ideal as an ultra-fast first-pass gatekeeper.
   * **`FC_InfoGain50_RF`** provides high-recall screening (**97.89%**) when only half the URL/DOM features are available or when slow third-party WHOIS/DNS lookups time out.

---

## 7. Repository Structure

```text
phishing-filtered-classifier/
├── models/
│   ├── .gitkeep
│   └── fc_infogain15_rf.joblib       # Serialized Top-23 InfoGain + Random Forest pipeline
├── results/
│   ├── __init__.py
│   ├── metrics.py                    # Metric helpers & literature benchmark comparison
│   ├── metrics_summary.csv           # 10-fold CV & 80/20 holdout metrics + latencies
│   ├── infogain_feature_ranking.csv  # All 45 features ranked by discrete Information Gain
│   ├── literature_comparison.csv     # Combined local vs. literature results table
│   ├── confusion_matrix.svg          # Holdout confusion matrix vector graphic
│   └── infogain_top23.svg            # Top-23 selected features bar chart (SVG)
├── src/
│   ├── __init__.py
│   ├── train.py                      # Feature engineering, 10-fold CV, holdout & serialization
│   └── evaluate.py                   # Detailed classification report & SVG chart generation
├── tests/
│   └── test_pipeline.py              # Unit test verifying 45-feature expansion & 50% reduction
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 8. Setup & Execution

### 1. Clone & Install Dependencies

```bash
git clone [https://github.com/tinaisafairy/phishing-filtered-classifier.git](https://github.com/tinaisafairy/phishing-filtered-classifier.git)
cd phishing-filtered-classifier
pip install -r requirements.txt
```

### 2. Run Unit Tests

Verifies that `engineer_combined_features()` generates all 45 columns and that the `SelectKBest` filter compresses `(N, 45) -> (N, 23)` without leakage:

```bash
python -m pytest -v
```

### 3. Train, Benchmark & Generate Reports

```bash
python src/train.py
python results/metrics.py
python -m src.evaluate
```

---

## 9. References

1. R. Alazaidah *et al.*, "Website Phishing Detection Using Machine Learning Techniques," *Journal of Statistics Applications & Probability*, vol. 13, no. 1, pp. 119–129, 2024.
2. V. Shahrivari, M. M. Darabi, and M. Izadi, "Phishing Detection Using Machine Learning Techniques," *arXiv preprint arXiv:2009.11116*, 2020.
3. L. Breiman, "Random Forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.
4. M. Hall, E. Frank, G. Holmes, B. Pfahringer, P. Reutemann, and I. H. Witten, "The WEKA Data Mining Software: An Update," *ACM SIGKDD Explorations Newsletter*, vol. 11, no. 1, pp. 10–18, 2009.