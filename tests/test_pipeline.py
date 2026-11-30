import numpy as np
import pandas as pd
from src.train import UCI_30_COLUMNS, engineer_combined_features, build_pipelines


def test_combined_45_features_and_infogain_reduction():
    rng = np.random.default_rng(42)
    X_base = pd.DataFrame(
        rng.choice([-1, 0, 1], size=(80, 30)),
        columns=UCI_30_COLUMNS,
    )
    y_dummy = rng.integers(0, 2, size=80)

    X_combined = engineer_combined_features(X_base)
    assert X_combined.shape == (80, 45), "Combined feature matrix must have 30 + 15 = 45 columns."

    pipelines = build_pipelines(k_reduced=23)
    fc_rf = pipelines["FC_InfoGain50_RF"]
    fc_rf.fit(X_combined, y_dummy)

    X_transformed = fc_rf.named_steps["filter"].transform(X_combined)
    assert X_transformed.shape == (80, 23), "50% InfoGain filter must reduce 45 features to 23."

    preds = fc_rf.predict(X_combined)
    assert preds.shape == (80,)
    assert set(np.unique(preds)).issubset({0, 1})