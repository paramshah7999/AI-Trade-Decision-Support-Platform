from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, log_loss

import mlflow

from ai_tds.config import settings
from ai_tds.data.split import time_safe_split
from ai_tds.data.preprocessing import build_preprocessor
from ai_tds.tracking.mlflow_utils import init_mlflow


def main():
    init_mlflow()
    art_dir = Path(settings.artifact_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(settings.data_path)
    if settings.time_col in df.columns:
        train, val, _ = time_safe_split(df, settings.time_col)
    else:
        train, val, _ = np.split(df.sample(frac=1.0, random_state=42), [int(.7*len(df)), int(.85*len(df))])

    target = settings.target_col
    feature_cols = [c for c in df.columns if c not in {target, settings.id_col, settings.time_col}]

    pre = build_preprocessor(feature_cols)
    X_train = pre.fit_transform(train)
    y_train = train[target].astype(int).to_numpy()

    X_val = pre.transform(val)
    y_val = val[target].astype(int).to_numpy()

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
    )

    with mlflow.start_run(run_name="train_xgb"):
        model.fit(X_train, y_train)

        p_val = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, p_val)
        ll = log_loss(y_val, p_val)

        mlflow.log_metric("val_auc", float(auc))
        mlflow.log_metric("val_logloss", float(ll))
        mlflow.log_params({k: getattr(model, k) for k in ["n_estimators", "max_depth", "learning_rate"]})

        pre_path = art_dir / "preprocessor.joblib"
        xgb_path = art_dir / "xgb_model.joblib"
        pre.save(str(pre_path))

        import joblib
        joblib.dump(model, xgb_path)

        mlflow.log_artifact(str(pre_path))
        mlflow.log_artifact(str(xgb_path))

    print(f"Saved preprocessor -> {pre_path}")
    print(f"Saved XGB model    -> {xgb_path}")


if __name__ == "__main__":
    main()
