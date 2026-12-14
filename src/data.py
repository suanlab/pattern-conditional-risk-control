"""Dataset loading and preprocessing for the experiments.

Datasets:
  1. Breast Cancer (sklearn)
  2. German Credit (OpenML/UCI bridge)
  3. FICO HELOC (local CSV fallback to synthetic)
  4. Adult / Census Income (OpenML fallback to synthetic)
  5. Bank Marketing (OpenML fallback to synthetic)
  6. Heart Disease (OpenML fallback to synthetic)

All features are standardized (zero mean, unit variance).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

# Set to True to allow falling back to synthetic data when downloads fail.
# Default is False (fail-fast) for reproducible paper results.
# Callers can override: data.ALLOW_SYNTHETIC_FALLBACK = True
# or pass --allow-synthetic-fallback via CLI.
ALLOW_SYNTHETIC_FALLBACK = False
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class DatasetInfo:
    """Container for a loaded and preprocessed dataset."""

    name: str
    X_train: torch.Tensor
    X_test: torch.Tensor
    y_train: torch.Tensor
    y_test: torch.Tensor
    feature_names: list[str]
    num_features: int
    scaler: StandardScaler


def _prepare_mixed_dataframe(df):
    """Partition columns and normalize missing markers (no fitting).

    This does NOT fit any imputer or encoder — it only returns column lists
    and a cleaned copy safe for splitting. Fitting happens AFTER the split.
    """
    x = df.copy()

    numeric_cols = x.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = x.select_dtypes(exclude=[np.number]).columns.tolist()

    # Normalize missing markers (this is leak-free: purely elementwise)
    for col in cat_cols:
        if hasattr(x[col].dtype, 'categories'):
            x[col] = x[col].astype(object)
        x[col] = x[col].replace("?", "missing").fillna("missing")

    return x, numeric_cols, cat_cols


def _fit_apply_mixed_encoder(
    df_train,
    df_test,
    numeric_cols: list[str],
    cat_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Fit median imputer and OrdinalEncoder on train, apply to train and test.

    This eliminates the previous data leak where statistics were computed
    on the full (train+test) dataframe before splitting.
    """
    # Numeric: fit median on train only
    if numeric_cols:
        x_num_train = df_train[numeric_cols].values.astype(np.float64)
        x_num_test = df_test[numeric_cols].values.astype(np.float64)
        for col_idx in range(x_num_train.shape[1]):
            train_col = x_num_train[:, col_idx]
            train_median = np.nanmedian(train_col) if np.isnan(train_col).any() else None
            if train_median is None and np.isnan(x_num_test[:, col_idx]).any():
                # No NaN in train but NaN in test: fall back to train mean
                train_median = float(np.nanmean(train_col))
            if train_median is not None:
                x_num_train[np.isnan(x_num_train[:, col_idx]), col_idx] = train_median
                x_num_test[np.isnan(x_num_test[:, col_idx]), col_idx] = train_median
    else:
        x_num_train = np.empty((len(df_train), 0), dtype=np.float64)
        x_num_test = np.empty((len(df_test), 0), dtype=np.float64)

    # Categorical: fit OrdinalEncoder on train only
    if cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        x_cat_train = enc.fit_transform(df_train[cat_cols])
        x_cat_test = enc.transform(df_test[cat_cols])
        x_train_all = np.hstack([x_num_train, x_cat_train])
        x_test_all = np.hstack([x_num_test, x_cat_test])
        feature_names = numeric_cols + cat_cols
    else:
        x_train_all = x_num_train
        x_test_all = x_num_test
        feature_names = numeric_cols

    return x_train_all, x_test_all, feature_names


def _split_and_encode_mixed(
    df,
    y_raw: np.ndarray,
    test_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Leak-free pipeline: prepare → split → fit on train → apply to both."""
    df_clean, numeric_cols, cat_cols = _prepare_mixed_dataframe(df)
    df_train, df_test, y_train, y_test = train_test_split(
        df_clean, y_raw, test_size=test_size, random_state=random_state, stratify=y_raw,
    )
    x_train, x_test, feature_names = _fit_apply_mixed_encoder(
        df_train, df_test, numeric_cols, cat_cols,
    )
    return x_train, x_test, y_train, y_test, feature_names


def _load_mixed_with_split(
    df,
    y_raw: np.ndarray,
    test_size: float,
    random_state: int,
    name: str,
) -> DatasetInfo:
    """Leak-free loader for mixed-type dataframes; returns a DatasetInfo.

    Replacement for the (leaky) pattern
    ``_encode_mixed_dataframe(df)`` + ``_split_standardize_package(...)``.
    """
    x_train, x_test, y_train, y_test, feature_names = _split_and_encode_mixed(
        df, y_raw, test_size, random_state,
    )
    return _package_split(name, x_train, x_test, y_train, y_test, feature_names)


# Backwards-compat shim: REMOVED to prevent accidental reintroduction of the
# train/test preprocessing leak. Use `_split_and_encode_mixed` always.
def _encode_mixed_dataframe(df) -> tuple[np.ndarray, list[str]]:
    """REMOVED: previously fit encoder/imputer on the full dataframe (leak)."""
    raise RuntimeError(
        "_encode_mixed_dataframe was removed because it leaked test statistics into "
        "training preprocessing. Use _split_and_encode_mixed (split first, fit on "
        "train only, transform test). Nothing re-enables this path at runtime: the "
        "named escape hatch was never read, and the raise below is unconditional. "
        "If a legacy regression test genuinely needs the old behaviour, reinstate "
        "the helper locally."
    )
    # The disabled body below remains for historical reference only:
    warnings.warn(
        "_encode_mixed_dataframe is deprecated due to train/test leakage; "
        "use _split_and_encode_mixed instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    df_clean, numeric_cols, cat_cols = _prepare_mixed_dataframe(df)
    # Legacy behavior: fit on full df
    if numeric_cols:
        x_num = df_clean[numeric_cols].values.astype(np.float64)
        for col_idx in range(x_num.shape[1]):
            mask = np.isnan(x_num[:, col_idx])
            if mask.any():
                x_num[mask, col_idx] = np.nanmedian(x_num[:, col_idx])
    else:
        x_num = np.empty((len(df_clean), 0), dtype=np.float64)
    if cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        x_cat = enc.fit_transform(df_clean[cat_cols])
        x_all = np.hstack([x_num, x_cat])
        feature_names = numeric_cols + cat_cols
    else:
        x_all = x_num
        feature_names = numeric_cols
    return x_all, feature_names


def _package_split(
    name: str,
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
) -> DatasetInfo:
    """Standardize already-split arrays (train-only fit) and package."""
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    return DatasetInfo(
        name=name,
        X_train=torch.tensor(x_train, dtype=torch.float32),
        X_test=torch.tensor(x_test, dtype=torch.float32),
        y_train=torch.tensor(y_train, dtype=torch.long),
        y_test=torch.tensor(y_test, dtype=torch.long),
        feature_names=feature_names,
        num_features=x_train.shape[1],
        scaler=scaler,
    )


def _split_standardize_package(
    name: str,
    x_all: np.ndarray,
    y_raw: np.ndarray,
    feature_names: list[str],
    test_size: float,
    random_state: int,
) -> DatasetInfo:
    """Common split + standardization + tensor packaging path.

    Use only when x_all contains no leaked statistics (e.g. pure numeric
    data from sklearn bundled datasets). For mixed-type dataframes, prefer
    `_split_and_encode_mixed` + `_package_split`.
    """
    x_train, x_test, y_train, y_test = train_test_split(
        x_all,
        y_raw,
        test_size=test_size,
        random_state=random_state,
        stratify=y_raw,
    )
    return _package_split(name, x_train, x_test, y_train, y_test, feature_names)


def load_breast_cancer_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetInfo:
    """Load and preprocess the Breast Cancer Wisconsin dataset.

    569 samples, 30 numeric features, binary classification.
    """
    data = load_breast_cancer()
    X, y = data.data, data.target

    return _split_standardize_package(
        name="breast_cancer",
        x_all=X,
        y_raw=y,
        feature_names=list(data.feature_names),
        test_size=test_size,
        random_state=random_state,
    )


def load_german_credit_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetInfo:
    """Load and preprocess the German Credit dataset.

    1000 samples, 20 attributes, binary classification (good/bad credit).
    Falls back to synthetic generation if download fails.
    """
    try:
        from sklearn.datasets import fetch_openml

        credit = fetch_openml(name="credit-g", version=1, as_frame=True, parser="auto")
        df = credit.frame

        X_df = df.drop(columns=["class"])
        y_raw = (df["class"].astype(str).str.lower() == "good").astype(int).values
        x_train, x_test, y_train, y_test, feature_names = _split_and_encode_mixed(
            X_df, y_raw, test_size, random_state,
        )
        return _package_split("credit", x_train, x_test, y_train, y_test, feature_names)

    except Exception:
        if not ALLOW_SYNTHETIC_FALLBACK:
            raise
        warnings.warn(
            "WARN: Failed to load real dataset 'credit'; using synthetic fallback. "
            "Results with synthetic data are NOT valid for publication. "
            "Use --no-synthetic-fallback to fail instead.",
            UserWarning,
            stacklevel=2,
        )
        rng = np.random.RandomState(random_state)
        X_all = rng.randn(1000, 20)
        y_raw = (X_all[:, :5].sum(axis=1) > 0).astype(int)
        feature_names = [f"feature_{i}" for i in range(20)]

    return _split_standardize_package(
        name="credit",
        x_all=X_all,
        y_raw=y_raw,
        feature_names=feature_names,
        test_size=test_size,
        random_state=random_state,
    )


def load_fico_heloc_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetInfo:
    """Load and preprocess the FICO HELOC dataset.

    10459 samples, 23 features, binary classification.
    If the FICO dataset is not available locally, generates synthetic data
    matching the same dimensionality.
    """
    import os

    fico_path = os.path.join(
        os.path.dirname(__file__), "..", "data", "heloc_dataset_v1.csv"
    )

    try:
        import pandas as pd

        df = pd.read_csv(fico_path)
        y_raw = (df["RiskPerformance"] == "Good").astype(int).values
        X_raw = df.drop(columns=["RiskPerformance"]).values.astype(np.float64)
        feature_names = [c for c in df.columns if c != "RiskPerformance"]

        # Split FIRST, then impute FICO special missing markers (<= -6) using
        # train-only medians. This avoids leaking test statistics into train.
        x_train, x_test, y_train, y_test = train_test_split(
            X_raw, y_raw, test_size=test_size, random_state=random_state, stratify=y_raw,
        )
        for col in range(x_train.shape[1]):
            train_mask = x_train[:, col] < -6
            test_mask = x_test[:, col] < -6
            valid_train = x_train[~train_mask, col]
            if valid_train.size > 0 and (train_mask.any() or test_mask.any()):
                median_val = float(np.median(valid_train))
                x_train[train_mask, col] = median_val
                x_test[test_mask, col] = median_val
        return _package_split(
            "fico_heloc", x_train, x_test, y_train, y_test, feature_names,
        )
    except Exception:
        if not ALLOW_SYNTHETIC_FALLBACK:
            raise
        warnings.warn(
            "WARN: Failed to load real dataset 'fico_heloc'; using synthetic fallback. "
            "Results with synthetic data are NOT valid for publication. "
            "Use --no-synthetic-fallback to fail instead.",
            UserWarning,
            stacklevel=2,
        )
        rng = np.random.RandomState(random_state)
        X_all = rng.randn(10459, 23)
        y_raw = (X_all[:, :8].sum(axis=1) > 0).astype(int)
        feature_names = [f"feature_{i}" for i in range(23)]

    return _split_standardize_package(
        name="fico_heloc",
        x_all=X_all,
        y_raw=y_raw,
        feature_names=feature_names,
        test_size=test_size,
        random_state=random_state,
    )


def load_adult_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetInfo:
    """Load and preprocess Adult/Census Income dataset.

    Falls back to synthetic data if OpenML fetch fails.
    """
    try:
        from sklearn.datasets import fetch_openml

        adult = fetch_openml(data_id=1590, as_frame=True, parser="auto")
        df = adult.frame
        if "class" in df.columns:
            y_col = "class"
        elif "income" in df.columns:
            y_col = "income"
        else:
            y_col = df.columns[-1]

        X = df.drop(columns=[y_col])
        y_series = df[y_col].astype(str).str.replace(".", "", regex=False)
        y_raw = y_series.str.contains(">50K", regex=False).astype(int).values
        return _load_mixed_with_split(X, y_raw, test_size, random_state, "adult")
    except Exception:
        if not ALLOW_SYNTHETIC_FALLBACK:
            raise
        warnings.warn(
            "WARN: Failed to load real dataset 'adult'; using synthetic fallback. "
            "Results with synthetic data are NOT valid for publication. "
            "Use --no-synthetic-fallback to fail instead.",
            UserWarning,
            stacklevel=2,
        )
        rng = np.random.RandomState(random_state)
        X_all = rng.randn(10000, 14)
        y_raw = (X_all[:, :6].sum(axis=1) > 0).astype(int)
        feature_names = [f"feature_{i}" for i in range(14)]

    return _split_standardize_package(
        name="adult",
        x_all=X_all,
        y_raw=y_raw,
        feature_names=feature_names,
        test_size=test_size,
        random_state=random_state,
    )


def load_bank_marketing_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetInfo:
    """Load and preprocess Bank Marketing dataset.

    Falls back to synthetic data if OpenML fetch fails.
    """
    try:
        from sklearn.datasets import fetch_openml

        bank = fetch_openml(data_id=1461, as_frame=True, parser="auto")
        df = bank.frame
        y_col = "y" if "y" in df.columns else df.columns[-1]
        X = df.drop(columns=[y_col])
        # OpenML 1461 codes the target as "1"/"2" (2 = subscribed); the earlier
        # "yes" match gave all-zero labels (found 2026-10-16; not used in the paper)
        y_str = df[y_col].astype(str).str.lower()
        y_raw = (y_str.isin(["2", "yes"])).astype(int).values
        return _load_mixed_with_split(X, y_raw, test_size, random_state, "bank_marketing")
    except Exception:
        if not ALLOW_SYNTHETIC_FALLBACK:
            raise
        warnings.warn(
            "WARN: Failed to load real dataset 'bank_marketing'; using synthetic fallback. "
            "Results with synthetic data are NOT valid for publication. "
            "Use --no-synthetic-fallback to fail instead.",
            UserWarning,
            stacklevel=2,
        )
        rng = np.random.RandomState(random_state)
        X_all = rng.randn(12000, 16)
        y_raw = (X_all[:, :5].sum(axis=1) > 0).astype(int)
        feature_names = [f"feature_{i}" for i in range(16)]

    return _split_standardize_package(
        name="bank_marketing",
        x_all=X_all,
        y_raw=y_raw,
        feature_names=feature_names,
        test_size=test_size,
        random_state=random_state,
    )


def load_heart_disease_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetInfo:
    """Load and preprocess Heart Disease dataset.

    Falls back to synthetic data if OpenML fetch fails.
    """
    try:
        from sklearn.datasets import fetch_openml

        heart = fetch_openml(name="heart-disease", as_frame=True, parser="auto")
        df = heart.frame
        y_col = "class" if "class" in df.columns else df.columns[-1]
        X = df.drop(columns=[y_col])
        y_series = df[y_col]
        if y_series.dtype.kind in {"i", "u", "f"}:
            y_raw = (y_series.astype(float) > 0).astype(int).values
        else:
            y_raw = y_series.astype(str).str.contains("present|1|yes", case=False, regex=True).astype(int).values
        return _load_mixed_with_split(X, y_raw, test_size, random_state, "heart_disease")
    except Exception:
        if not ALLOW_SYNTHETIC_FALLBACK:
            raise
        warnings.warn(
            "WARN: Failed to load real dataset 'heart_disease'; using synthetic fallback. "
            "Results with synthetic data are NOT valid for publication. "
            "Use --no-synthetic-fallback to fail instead.",
            UserWarning,
            stacklevel=2,
        )
        rng = np.random.RandomState(random_state)
        X_all = rng.randn(303, 13)
        y_raw = (X_all[:, :4].sum(axis=1) > 0).astype(int)
        feature_names = [f"feature_{i}" for i in range(13)]

    return _split_standardize_package(
        name="heart_disease",
        x_all=X_all,
        y_raw=y_raw,
        feature_names=feature_names,
        test_size=test_size,
        random_state=random_state,
    )

def _load_openml_binary(
    data_id: int,
    name: str,
    positive_class: str | set[str],
    n_synthetic_samples: int,
    n_synthetic_features: int,
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetInfo:
    """Generic OpenML binary classification loader.

    Args:
        data_id: OpenML dataset ID.
        name: Internal dataset name.
        positive_class: Target value(s) mapped to label 1.
        n_synthetic_samples: Sample count for synthetic fallback.
        n_synthetic_features: Feature count for synthetic fallback.
        test_size: Fraction for test split.
        random_state: Random seed.

    Returns:
        DatasetInfo with standardized features and binary labels.
    """
    try:
        from sklearn.datasets import fetch_openml

        dataset = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
        df = dataset.frame
        target_name = (
            dataset.target_names[0]
            if isinstance(dataset.target_names, list)
            else dataset.target_names
        )
        X = df.drop(columns=[target_name])
        y_col = df[target_name].astype(str)
        if isinstance(positive_class, set):
            y_raw = y_col.isin(positive_class).astype(int).values
        else:
            y_raw = (y_col == positive_class).astype(int).values
        return _load_mixed_with_split(X, y_raw, test_size, random_state, name)
    except Exception:
        if not ALLOW_SYNTHETIC_FALLBACK:
            raise
        warnings.warn(
            f"WARN: Failed to load real dataset '{name}'; using synthetic fallback. "
            "Results with synthetic data are NOT valid for publication. "
            "Use --no-synthetic-fallback to fail instead.",
            UserWarning,
            stacklevel=2,
        )
        rng = np.random.RandomState(random_state)
        X_all = rng.randn(n_synthetic_samples, n_synthetic_features)
        k = max(1, n_synthetic_features // 4)
        y_raw = (X_all[:, :k].sum(axis=1) > 0).astype(int)
        feature_names = [f"feature_{i}" for i in range(n_synthetic_features)]

    return _split_standardize_package(
        name=name,
        x_all=X_all,
        y_raw=y_raw,
        feature_names=feature_names,
        test_size=test_size,
        random_state=random_state,
    )


def load_diabetes_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetInfo:
    """Load Pima Indians Diabetes dataset (768 samples, 8 numeric features)."""
    return _load_openml_binary(
        37, "diabetes", "tested_positive", 768, 8, test_size, random_state
    )


def load_spambase_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetInfo:
    """Load Spambase dataset (4601 samples, 57 numeric features)."""
    return _load_openml_binary(
        44, "spambase", "1", 4601, 57, test_size, random_state
    )


def load_phoneme_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetInfo:
    """Load Phoneme dataset (5404 samples, 5 numeric features)."""
    return _load_openml_binary(
        1489, "phoneme", "2", 5404, 5, test_size, random_state
    )


def load_kc1_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetInfo:
    """Load KC1 software defect dataset (2109 samples, 21 numeric features)."""
    return _load_openml_binary(
        1067, "kc1", "true", 2109, 21, test_size, random_state
    )


def load_ilpd_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetInfo:
    """Load Indian Liver Patient dataset (583 samples, 10 features)."""
    return _load_openml_binary(
        1480, "ilpd", "1", 583, 10, test_size, random_state
    )


def load_cylinder_bands_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetInfo:
    """Load Cylinder Bands manufacturing dataset (540 samples, 37 mixed features)."""
    return _load_openml_binary(
        6332, "cylinder_bands", "band", 540, 37, test_size, random_state
    )

def load_covertype_data(
    test_size: float = 0.2,
    random_state: int = 42,
    max_samples: int = 50000,
) -> DatasetInfo:
    """Load Covertype dataset (binary: class 2 vs rest).

    Original dataset has 581K samples and 54 features with 7 classes.
    We binarize (class 2 = positive) and optionally subsample for tractability.

    Args:
        test_size: Fraction for test split.
        random_state: Random seed.
        max_samples: Maximum number of samples to use (0 = all).
    """
    try:
        from sklearn.datasets import fetch_covtype

        data = fetch_covtype()
        X_all = data.data.astype(np.float64)
        y_raw = (data.target == 2).astype(int)
        feature_names = [f"cov_{i}" for i in range(X_all.shape[1])]

        # Subsample for tractability
        if max_samples > 0 and len(X_all) > max_samples:
            rng = np.random.RandomState(random_state)
            idx = rng.choice(len(X_all), size=max_samples, replace=False)
            X_all = X_all[idx]
            y_raw = y_raw[idx]
    except Exception:
        if not ALLOW_SYNTHETIC_FALLBACK:
            raise
        warnings.warn(
            "WARN: Failed to load real dataset 'covertype'; using synthetic fallback. "
            "Results with synthetic data are NOT valid for publication. "
            "Use --no-synthetic-fallback to fail instead.",
            UserWarning,
            stacklevel=2,
        )
        rng = np.random.RandomState(random_state)
        n = max_samples if max_samples > 0 else 50000
        X_all = rng.randn(n, 54)
        y_raw = (X_all[:, :10].sum(axis=1) > 0).astype(int)
        feature_names = [f"cov_{i}" for i in range(54)]

    return _split_standardize_package(
        name="covertype",
        x_all=X_all,
        y_raw=y_raw,
        feature_names=feature_names,
        test_size=test_size,
        random_state=random_state,
    )


def load_diabetes130_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetInfo:
    """Load Diabetes 130-US Hospitals dataset (readmission prediction).

    ~100K encounters, ~50 features, binary classification (readmitted < 30 days).
    Falls back to synthetic data if OpenML fetch fails.
    """
    try:
        from sklearn.datasets import fetch_openml

        dataset = fetch_openml(data_id=4541, as_frame=True, parser="auto")
        df = dataset.frame
        target_name = (
            dataset.target_names[0]
            if isinstance(dataset.target_names, list)
            else dataset.target_names
        )
        X = df.drop(columns=[target_name])
        # Positive = readmitted within 30 days
        y_series = df[target_name].astype(str)
        y_raw = y_series.str.contains("<30", regex=False).astype(int).values
        return _load_mixed_with_split(X, y_raw, test_size, random_state, "diabetes130")
    except Exception:
        if not ALLOW_SYNTHETIC_FALLBACK:
            raise
        warnings.warn(
            "WARN: Failed to load real dataset 'diabetes130'; using synthetic fallback. "
            "Results with synthetic data are NOT valid for publication. "
            "Use --no-synthetic-fallback to fail instead.",
            UserWarning,
            stacklevel=2,
        )
        rng = np.random.RandomState(random_state)
        X_all = rng.randn(10000, 50)
        y_raw = (X_all[:, :10].sum(axis=1) > 0).astype(int)
        feature_names = [f"feature_{i}" for i in range(50)]

    return _split_standardize_package(
        name="diabetes130",
        x_all=X_all,
        y_raw=y_raw,
        feature_names=feature_names,
        test_size=test_size,
        random_state=random_state,
    )
def get_dataloader(
    X: torch.Tensor,
    y: torch.Tensor,
    batch_size: int = 256,
    shuffle: bool = True,
) -> DataLoader:
    """Create a DataLoader from tensors."""
    dataset = TensorDataset(X, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


# Canonical benchmark: 9 fully post-fix datasets used in primary paper tables.
# fico_heloc is exploratory (license-gated CSV); kc1 is degenerate.
# All scripts that produce paper numbers MUST use this list.
CANONICAL_DATASETS = [
    "breast_cancer", "credit", "adult", "heart_disease",
    "diabetes", "spambase", "phoneme", "ilpd", "cylinder_bands",
]


def _sick_frame():
    """Thyroid 'sick' data (OpenML 38) with its natural missingness left in place.

    TBG is missing for every record and is dropped; the ``*_measured`` flags are
    dropped because they are the missingness indicators themselves. Positive class:
    'sick'. Lab values (TSH, T3, TT4, T4U, FTI) are missing where the test was not
    ordered.
    """
    from sklearn.datasets import fetch_openml

    df = fetch_openml(data_id=38, as_frame=True, parser="auto").frame
    target = df.columns[-1]
    X = df.drop(columns=[target])
    X = X.drop(columns=[c for c in X.columns if c == "TBG" or c.endswith("_measured")])
    y = df[target].astype(str).str.contains("sick", regex=False).astype(int).values
    return X, y


def load_sick_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetInfo:
    """Thyroid 'sick' dataset (added for a natural-missingness check; see _sick_frame)."""
    X, y = _sick_frame()
    return _load_mixed_with_split(X, y, test_size, random_state, "sick")


# Natural-missingness datasets (frozen in results/protocol_natural.json before
# any model was trained). Each frame keeps NaN where a value was not recorded.
SUPPORT2_DROP = [
    # outcome, follow-up, and scores computed after the outcome or from imputed labs
    "death", "slos", "d.time", "hday", "sfdm2", "charges", "totcst", "totmcst", "surv2m",
    "surv6m", "prg2m", "prg6m", "dnr", "dnrday", "aps", "sps", "avtisst", "adlsc",
    # about half missing, or survey items
    "glucose", "bun", "urine", "adlp", "adls", "edu", "income", "race",
]
SUPPORT2_MISSABLE = ["alb", "bili", "pafi", "ph", "wblc"]
HMEQ_MISSABLE = ["debtinc", "derog", "delinq", "mortdue", "yoj", "ninq"]
BANK_MISSABLE = ["job", "education", "contact"]


def _support2_frame():
    """SUPPORT2 (OpenML 46860), in-hospital death. Labs (albumin, bilirubin, blood gas
    pafi/ph, white cells) are missing where they were not ordered; the 68 records missing a
    vital sign, sodium or creatinine are dropped so every other column is always observed."""
    from sklearn.datasets import fetch_openml

    df = fetch_openml(data_id=46860, as_frame=True, parser="auto", target_column=None).frame
    y = df["hospdead"].astype(int).values
    X = df.drop(columns=SUPPORT2_DROP + ["hospdead"])
    keep = ~X[["scoma", "meanbp", "hrt", "resp", "temp", "sod", "crea"]].isna().any(axis=1).values
    return X[keep].reset_index(drop=True), y[keep]


def _hmeq_frame():
    """HMEQ home-equity loans (OpenML 46483), default. Credit-bureau and application fields
    are missing where unavailable; records missing value, clage, clno, job or reason are
    dropped so those columns and the loan amount are always observed."""
    from sklearn.datasets import fetch_openml

    df = fetch_openml(data_id=46483, as_frame=True, parser="auto", target_column=None).frame
    y = df["bad"].astype(int).values
    X = df.drop(columns=["bad"])
    keep = ~X[["value", "clage", "clno", "job", "reason"]].isna().any(axis=1).values
    return X[keep].reset_index(drop=True), y[keep]


def _bank_nat_frame():
    """Bank marketing (OpenML 1461), subscription (Class == '2'). 'unknown' in job,
    education and contact is missing (contact type was not recorded early in the
    campaign); poutcome 'unknown' means not previously contacted and is kept as a value."""
    from sklearn.datasets import fetch_openml

    df = fetch_openml(data_id=1461, as_frame=True, parser="auto").frame
    y = (df["Class"].astype(str) == "2").astype(int).values
    X = df.drop(columns=["Class"]).rename(columns={"V2": "job", "V4": "education", "V9": "contact"})
    for c in BANK_MISSABLE:
        X[c] = X[c].astype(object).where(X[c].astype(str) != "unknown", np.nan)
    return X, y


def _heloc_nat_frame():
    """FICO HELOC from the official CSV only (data/heloc_dataset_v1.csv), default
    (RiskPerformance == 'Bad'). Records with every value -9 are dropped; -9 (no record) and
    -8 (no usable trades) are missing; -7 (condition not met) is a value, encoded as 999."""
    import os

    import pandas as pd

    df = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "data", "heloc_dataset_v1.csv"))
    y = (df["RiskPerformance"] == "Bad").astype(int).values
    X = df.drop(columns=["RiskPerformance"]).astype(float)
    keep = ~(X == -9).all(axis=1).values
    X, y = X[keep].reset_index(drop=True), y[keep]
    return X.mask(X == -9).mask(X == -8).replace(-7, 999.0), y


def load_support2_data(test_size: float = 0.2, random_state: int = 42) -> DatasetInfo:
    X, y = _support2_frame()
    return _load_mixed_with_split(X, y, test_size, random_state, "support2")


def load_hmeq_data(test_size: float = 0.2, random_state: int = 42) -> DatasetInfo:
    X, y = _hmeq_frame()
    return _load_mixed_with_split(X, y, test_size, random_state, "hmeq")


def load_bank_nat_data(test_size: float = 0.2, random_state: int = 42) -> DatasetInfo:
    X, y = _bank_nat_frame()
    return _load_mixed_with_split(X, y, test_size, random_state, "bank_nat")


def load_heloc_nat_data(test_size: float = 0.2, random_state: int = 42) -> DatasetInfo:
    X, y = _heloc_nat_frame()
    return _load_mixed_with_split(X, y, test_size, random_state, "heloc_nat")


DATASET_LOADERS = {
    "breast_cancer": load_breast_cancer_data,
    "credit": load_german_credit_data,
    "fico_heloc": load_fico_heloc_data,
    "adult": load_adult_data,
    "bank_marketing": load_bank_marketing_data,
    "heart_disease": load_heart_disease_data,
    "diabetes": load_diabetes_data,
    "spambase": load_spambase_data,
    "phoneme": load_phoneme_data,
    "kc1": load_kc1_data,
    "ilpd": load_ilpd_data,
    "cylinder_bands": load_cylinder_bands_data,
    "covertype": load_covertype_data,
    "diabetes130": load_diabetes130_data,
    "sick": load_sick_data,
    "support2": load_support2_data,
    "hmeq": load_hmeq_data,
    "bank_nat": load_bank_nat_data,
    "heloc_nat": load_heloc_nat_data,
}
