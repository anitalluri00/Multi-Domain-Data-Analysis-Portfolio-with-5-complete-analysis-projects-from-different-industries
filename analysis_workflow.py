import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline


def autonomous_type_inference(df):
    num_cols = []
    cat_cols = []
    text_cols = []
    drop_cols = []

    n_rows = len(df)
    for col in df.columns:
        series = df[col].dropna()
        if len(series) == 0:
            drop_cols.append(col)
            continue

        unique_cnt = series.nunique()
        unique_ratio = unique_cnt / max(1, n_rows)

        if pd.api.types.is_numeric_dtype(series):
            if unique_cnt <= 2:
                cat_cols.append(col)
            elif unique_ratio > 0.95 and unique_cnt > 1000:
                drop_cols.append(col)
            else:
                num_cols.append(col)
        else:
            sample_text = series.astype(str).head(100)
            avg_word_count = sample_text.apply(lambda x: len(x.split())).mean()
            if avg_word_count > 3:
                text_cols.append(col)
            elif unique_ratio > 0.8 and unique_cnt > 500:
                drop_cols.append(col)
            else:
                cat_cols.append(col)

    return num_cols, cat_cols, text_cols, drop_cols


def autonomous_target_detection(df, drop_cols):
    if df.empty or len(df.columns) == 0:
        return None

    priority_keywords = [
        "target",
        "label",
        "class",
        "churn",
        "fraud",
        "is_fraud",
        "status",
        "price",
        "sentiment",
    ]
    candidates = [c for c in df.columns if c not in drop_cols]

    for priority in priority_keywords:
        for column in candidates:
            if priority == column.lower() or priority in column.lower().split("_"):
                return column

    for column in reversed(candidates):
        if df[column].nunique() in (2, 3):
            return column

    return candidates[-1] if candidates else df.columns[-1]


def build_preprocessing_pipeline(
    num_cols,
    cat_cols,
    text_cols=None,
    outlier_method="Keep",
    numeric_imputation="median",
    categorical_imputation="missing",
    numeric_constant=0.0,
):
    transformers = []
    if num_cols:
        numeric_imputer = (
            SimpleImputer(strategy="constant", fill_value=numeric_constant)
            if numeric_imputation == "constant"
            else SimpleImputer(strategy=numeric_imputation)
        )
        numeric_steps = [("imputer", numeric_imputer)]
        if outlier_method == "Cap":
            numeric_steps.append(("outlier_capper", IQRCapper()))
        numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(
            (
                "num",
                Pipeline(numeric_steps),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="constant", fill_value=categorical_imputation),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                                max_categories=15,
                            ),
                        ),
                    ]
                ),
                cat_cols,
            )
        )
    if text_cols:
        transformers.append(
            (
                "text",
                Pipeline(
                    [
                        (
                            "flatten",
                            FunctionTransformer(_flatten_text_column, validate=False),
                        ),
                        (
                            "tfidf",
                            TfidfVectorizer(
                                max_features=25,
                                stop_words="english",
                            ),
                        ),
                    ]
                ),
                text_cols,
            )
        )
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
    )


class IQRCapper(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        first_quartile = np.quantile(values, 0.25, axis=0)
        third_quartile = np.quantile(values, 0.75, axis=0)
        spread = third_quartile - first_quartile
        self.lower_bounds_ = first_quartile - 1.5 * spread
        self.upper_bounds_ = third_quartile + 1.5 * spread
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=float)
        return np.clip(values, self.lower_bounds_, self.upper_bounds_)


def _flatten_text_column(values):
    return (
        pd.Series(np.asarray(values).reshape(-1))
        .fillna("")
        .astype(str)
        .to_numpy()
    )
