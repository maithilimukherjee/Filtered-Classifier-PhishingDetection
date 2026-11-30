import os
import joblib
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from src.train import engineer_combined_features

os.makedirs("results", exist_ok=True)


def save_confusion_matrix_svg(cm, path: str) -> None:
    tn, fp, fn, tp = cm.ravel()
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="520" height="420" font-family="Segoe UI, Arial, sans-serif">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="260" y="34" text-anchor="middle" font-size="16" font-weight="bold" fill="#1e293b">
    FilteredClassifier (InfoGain Top-23 of 45 + RF)
  </text>
  <text x="295" y="72" text-anchor="middle" font-size="13" font-weight="bold" fill="#334155">Predicted Label</text>
  <text x="220" y="96" text-anchor="middle" font-size="12" fill="#475569">Phishing (0)</text>
  <text x="370" y="96" text-anchor="middle" font-size="12" fill="#475569">Legitimate (1)</text>
  <text x="42" y="235" text-anchor="middle" font-size="13" font-weight="bold" fill="#334155" transform="rotate(-90 42 235)">Actual Label</text>
  <text x="135" y="175" text-anchor="end" font-size="12" fill="#475569">Phishing (0)</text>
  <text x="135" y="305" text-anchor="end" font-size="12" fill="#475569">Legitimate (1)</text>

  <rect x="150" y="110" width="140" height="120" fill="#1d4ed8" rx="4"/>
  <text x="220" y="168" text-anchor="middle" font-size="22" font-weight="bold" fill="#ffffff">{tn}</text>
  <text x="220" y="190" text-anchor="middle" font-size="11" fill="#dbeafe">True Negative</text>

  <rect x="300" y="110" width="140" height="120" fill="#eff6ff" stroke="#cbd5e1" rx="4"/>
  <text x="370" y="168" text-anchor="middle" font-size="22" font-weight="bold" fill="#1e293b">{fp}</text>
  <text x="370" y="190" text-anchor="middle" font-size="11" fill="#64748b">False Positive</text>

  <rect x="150" y="240" width="140" height="120" fill="#eff6ff" stroke="#cbd5e1" rx="4"/>
  <text x="220" y="298" text-anchor="middle" font-size="22" font-weight="bold" fill="#1e293b">{fn}</text>
  <text x="220" y="320" text-anchor="middle" font-size="11" fill="#64748b">False Negative</text>

  <rect x="300" y="240" width="140" height="120" fill="#1e40af" rx="4"/>
  <text x="370" y="298" text-anchor="middle" font-size="22" font-weight="bold" fill="#ffffff">{tp}</text>
  <text x="370" y="320" text-anchor="middle" font-size="11" fill="#dbeafe">True Positive</text>
</svg>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)


def save_feature_ranking_svg(df_top: pd.DataFrame, path: str) -> None:
    max_score = max(df_top["InfoGain_Score"].max(), 1e-6)
    row_h = 26
    top_pad = 55
    height = top_pad + len(df_top) * row_h + 30
    bars = []

    for idx, row in enumerate(df_top.itertuples()):
        y = top_pad + idx * row_h
        bar_w = int((row.InfoGain_Score / max_score) * 340)
        bars.append(
            f'<text x="230" y="{y + 16}" text-anchor="end" font-size="12" fill="#1e293b">{row.Feature}</text>'
            f'<rect x="240" y="{y + 3}" width="{bar_w}" height="18" fill="#2563eb" rx="2"/>'
            f'<text x="{248 + bar_w}" y="{y + 16}" font-size="11" fill="#334155">{row.InfoGain_Score:.4f}</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="680" height="{height}" font-family="Segoe UI, Arial, sans-serif">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="340" y="32" text-anchor="middle" font-size="16" font-weight="bold" fill="#1e293b">
    Top 23 Selected Features by Information Gain (30 Existing + 15 Added)
  </text>
  {''.join(bars)}
</svg>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)


def generate_reports():
    model_path = "models/fc_infogain15_rf.joblib"
    if not os.path.exists(model_path):
        raise FileNotFoundError("Run 'python src/train.py' first to generate the saved model.")

    pipe = joblib.load(model_path)
    dataset = fetch_ucirepo(id=327)
    X = engineer_combined_features(dataset.data.features.copy())
    y = (dataset.data.targets.values.ravel() == 1).astype(int)

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    y_pred = pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    print("=== Detailed Holdout Classification Report (45-Feature Pipeline) ===")
    print(classification_report(y_test, y_pred, target_names=["Phishing (0)", "Legitimate (1)"]))

    save_confusion_matrix_svg(cm, "results/confusion_matrix.svg")

    ranking_path = "results/infogain_feature_ranking.csv"
    if os.path.exists(ranking_path):
        df_top = pd.read_csv(ranking_path).head(23)
        save_feature_ranking_svg(df_top, "results/infogain_top23.svg")

    print("Saved vector plots to results/confusion_matrix.svg and results/infogain_top23.svg")


if __name__ == "__main__":
    generate_reports()