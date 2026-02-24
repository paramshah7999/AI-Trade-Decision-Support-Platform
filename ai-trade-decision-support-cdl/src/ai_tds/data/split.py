from __future__ import annotations
import pandas as pd


def time_safe_split(df: pd.DataFrame, time_col: str, train_frac: float = 0.7, val_frac: float = 0.15):
    df_sorted = df.sort_values(time_col).reset_index(drop=True)
    n = len(df_sorted)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train = df_sorted.iloc[:n_train]
    val = df_sorted.iloc[n_train : n_train + n_val]
    test = df_sorted.iloc[n_train + n_val :]

    return train, val, test
