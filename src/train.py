import os
import time
from functools import partial
import joblib
import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    make_scorer,
)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

UCI_30_COLUMNS = [
    "having_ip_address", "url_length", "shortining_service", "having_at_symbol",
    "double_slash_redirecting", "prefix_suffix", "having_sub_domain", "sslfinal_state",
    "domain_registration_length", "favicon", "port", "https_token",
    "request_url", "url_of_anchor", "links_in_tags", "sfh",
    "submitting_to_email", "abnormal_url", "redirect", "on_mouseover",
    "rightclick", "popupwindow", "iframe", "age_of_domain",
    "dnsrecord", "web_traffic", "page_rank", "google_index",
    "links_pointing_to_page", "statistical_report",
]


def engineer_combined_features(X: pd.DataFrame) -> pd.DataFrame:
    """Append the 15 domain-engineered features alongside the 30 existing UCI features (45 total)."""
    df = X.copy()
    col_map = {c.lower(): c for c in df.columns}

    def col(name: str) -> pd.Series:
        return df[col_map[name.lower()]].astype(int)

    # 1-5: URL & TLS/HTTPS attributes
    df["feat_url_length"] = col("url_length")
    df["feat_ip_address_in_url"] = col("having_ip_address")
    df["feat_url_shortening"] = col("shortining_service")
    df["feat_https_protocol"] = col("https_token")
    df["feat_ssl_certificate"] = col("sslfinal_state")

    # 6-8: Lexical & structural URL signals
    df["feat_suspicious_keywords"] = np.sign(
        col("abnormal_url") + col("prefix_suffix") + col("https_token")
    ).astype(int)
    df["feat_num_subdomains"] = col("having_sub_domain")
    df["feat_special_characters"] = np.sign(
        col("having_at_symbol") + col("double_slash_redirecting") + col("prefix_suffix")
    ).astype(int)

    # 9-11: Domain registration & asset origin
    df["feat_domain_age"] = col("age_of_domain")
    df["feat_domain_registration_length"] = col("domain_registration_length")
    df["feat_favicon_analysis"] = col("favicon")

    # 12-15: DOM links, redirects, login forms & DNS
    df["feat_external_links"] = np.sign(
        col("request_url") + col("url_of_anchor") + col("links_in_tags") + col("links_pointing_to_page")
    ).astype(int)
    df["feat_website_redirection"] = np.sign(
        col("redirect") + col("double_slash_redirecting")
    ).astype(int)
    df["feat_login_form_detection"] = np.sign(
        col("sfh") + col("submitting_to_email")
    ).astype(int)
    df["feat_dns_record_analysis"] = col("dnsrecord")

    return df


def load_data():
    """Fetch UCI Dataset 327 (30 features) and append the 15 additional features (45 total)."""
    dataset = fetch_ucirepo(id=327)
    X_raw = dataset.data.features.copy()
    X = engineer_combined_features(X_raw)
    # Map {-1: Phishing, 1: Legitimate} -> {0: Phishing, 1: Legitimate}
    y = (dataset.data.targets.values.ravel() == 1).astype(int)
    return X, y


def build_pipelines(k_reduced: int = 23):
    """Construct FilteredClassifier pipelines on the 45-feature combined space (50% reduction -> k=23)."""
    exact_infogain = partial(mutual_info_classif, discrete_features=True, random_state=42)

    return {
        # 1. Default WEKA FilteredClassifier on all 45 features
        "FC_Default_J48": Pipeline([
            ("filter", FunctionTransformer(validate=False)),
            ("classifier", DecisionTreeClassifier(
                criterion="entropy",
                ccp_alpha=0.001,
                random_state=42
            )),
        ]),
        # 2. 50% InfoGain Reduction (Top 23 of 45) + J48 Decision Tree
        "FC_InfoGain50_J48": Pipeline([
            ("filter", SelectKBest(score_func=exact_infogain, k=k_reduced)),
            ("classifier", DecisionTreeClassifier(
                criterion="entropy",
                ccp_alpha=0.001,
                random_state=42
            )),
        ]),
        # 3. 50% InfoGain Reduction (Top 23 of 45) + Random Forest
        "FC_InfoGain50_RF": Pipeline([
            ("filter", SelectKBest(score_func=exact_infogain, k=k_reduced)),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )),
        ]),
        # 4. Full 45-Feature Pass-Through + Random Forest
        "FC_Full45_RF": Pipeline([
            ("filter", FunctionTransformer(validate=False)),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )),
        ]),
    }


def main():
    X, y = load_data()
    k_half = (X.shape[1] + 1) // 2  # 45 -> 23 features (~50% reduction)
    pipelines = build_pipelines(k_reduced=k_half)
    print(f"Loaded feature matrix: {X.shape[0]} samples x {X.shape[1]} features (50% InfoGain k={k_half})")

    # --- Phase 1: 10-Fold Stratified Cross-Validation ---
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "mcc": make_scorer(matthews_corrcoef),
    }

    print("Running 10-Fold Stratified Cross-Validation...")
    cv_records = []
    for name, pipe in pipelines.items():
        scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        cv_records.append({
            "Model": name,
            "CV_Accuracy (%)": round(scores["test_accuracy"].mean() * 100, 2),
            "CV_Precision (%)": round(scores["test_precision"].mean() * 100, 2),
            "CV_Recall (%)": round(scores["test_recall"].mean() * 100, 2),
            "CV_F1 (%)": round(scores["test_f1"].mean() * 100, 2),
            "CV_MCC": round(scores["test_mcc"].mean(), 4),
        })

    cv_df = pd.DataFrame(cv_records)
    print("\n=== 10-Fold Cross-Validation Summary (45 Combined Features) ===")
    print(cv_df.to_string(index=False))

    # --- Phase 2: 80/20 Holdout Split + Latency Profiling ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    holdout_records = []
    for name, pipe in pipelines.items():
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = pipe.predict(X_test)
        test_time = time.perf_counter() - t1

        holdout_records.append({
            "Model": name,
            "Test_Accuracy (%)": round(accuracy_score(y_test, y_pred) * 100, 2),
            "Test_Precision (%)": round(precision_score(y_test, y_pred) * 100, 2),
            "Test_Recall (%)": round(recall_score(y_test, y_pred) * 100, 2),
            "Test_F1 (%)": round(f1_score(y_test, y_pred) * 100, 2),
            "Test_MCC": round(matthews_corrcoef(y_test, y_pred), 4),
            "Train_Time (s)": round(train_time, 4),
            "Test_Latency (s)": round(test_time, 4),
        })

    holdout_df = pd.DataFrame(holdout_records)
    print("\n=== 80/20 Holdout & Latency Summary (45 Combined Features) ===")
    print(holdout_df.to_string(index=False))

    # Save metrics, full 45-feature InfoGain ranking, and best reduced-feature model
    summary_df = pd.merge(cv_df, holdout_df, on="Model")
    summary_df.to_csv("results/metrics_summary.csv", index=False)

    best_pipe = pipelines["FC_InfoGain50_RF"]
    mask = best_pipe.named_steps["filter"].get_support()
    scores_mi = best_pipe.named_steps["filter"].scores_

    feature_ranking = (
        pd.DataFrame({"Feature": X.columns, "InfoGain_Score": scores_mi, "Selected": mask})
        .sort_values(by="InfoGain_Score", ascending=False)
    )
    feature_ranking.to_csv("results/infogain_feature_ranking.csv", index=False)
    joblib.dump(best_pipe, "models/fc_infogain15_rf.joblib")

    print("\nSaved updated results to results/metrics_summary.csv and models/fc_infogain15_rf.joblib")


if __name__ == "__main__":
    main()