from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import roc_auc_score, log_loss

import mlflow

from ai_tds.config import settings
from ai_tds.data.split import time_safe_split
from ai_tds.data.preprocessing import Preprocessor, build_preprocessor
from ai_tds.models.torch_model import MLP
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

    # Reuse existing preprocessor if present, else fit a new one
    pre_path = art_dir / "preprocessor.joblib"
    if pre_path.exists():
        pre = Preprocessor.load(str(pre_path))
    else:
        pre = build_preprocessor(feature_cols)
        pre.fit_transform(train)
        pre.save(str(pre_path))

    X_train = pre.transform(train)
    y_train = train[target].astype(int).to_numpy()
    X_val = pre.transform(val)
    y_val = val[target].astype(int).to_numpy()

    device = "cpu"
    model = MLP(in_dim=X_train.shape[1], hidden=64, dropout=0.10).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    dl = DataLoader(ds, batch_size=64, shuffle=True)

    with mlflow.start_run(run_name="train_torch"):
        for epoch in range(12):
            model.train()
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                logits = model(xb).squeeze(-1)
                loss = loss_fn(logits, yb)
                loss.backward()
                opt.step()

            model.eval()
            with torch.inference_mode():
                xv = torch.tensor(X_val, dtype=torch.float32, device=device)
                pv = torch.sigmoid(model(xv).squeeze(-1)).cpu().numpy()

            auc = roc_auc_score(y_val, pv)
            ll = log_loss(y_val, pv)
            mlflow.log_metric("val_auc", float(auc), step=epoch)
            mlflow.log_metric("val_logloss", float(ll), step=epoch)

        # save
        torch_path = art_dir / "torch_model.joblib"
        import joblib
        payload = {"state_dict": model.state_dict(), "in_dim": X_train.shape[1]}
        joblib.dump(payload, torch_path)
        mlflow.log_artifact(str(torch_path))

    print(f"Saved Torch model -> {torch_path}")


if __name__ == "__main__":
    main()
