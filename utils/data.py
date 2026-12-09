import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler
from sklearn.model_selection import train_test_split


def read(path):
    df = pd.read_csv(path) if str(path).lower().endswith('.csv') else pd.read_excel(path)
    df.columns = df.columns.map(str)
    return df.replace([np.inf, -np.inf], np.nan)


def prepare(df, columns, cats):
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f'Missing feature columns: {missing}')
    x = df[columns].copy()
    for c in columns:
        if c in cats:
            x[c] = x[c].map(lambda v: str(v) if pd.notna(v) else np.nan)
        else:
            x[c] = pd.to_numeric(x[c], errors='raise').astype(float)
    return x


def load(a):
    df = read(a.data).dropna(subset=[a.target])
    def strat(frame):
        return frame[a.target] if a.task == 'classification' else None

    if a.test_file:
        test = read(a.test_file)
        if a.target not in test or test[a.target].isna().any():
            raise ValueError('Training evaluation requires labeled test file')
        train, val = train_test_split(df, test_size=a.val_size,
            random_state=a.seed, stratify=strat(df))
    else:
        rest, test = train_test_split(df, test_size=a.test_size,
            random_state=a.seed, stratify=strat(df))
        train, val = train_test_split(rest, test_size=a.val_size / (
            1 - a.test_size), random_state=a.seed, stratify=strat(rest))
    columns = [c for c in train if c != a.target and c not in a.drop_columns]
    if not columns:
        raise ValueError('No features remain')
    cats = [c for c in columns if c in a.categorical_columns
        or not pd.api.types.is_numeric_dtype(train[c])
        or pd.api.types.is_bool_dtype(train[c])]
    nums = [c for c in columns if c not in cats]
    scaler = {'standard': StandardScaler, 'robust': RobustScaler,
        'minmax': MinMaxScaler}[a.scaler]()
    pre = ColumnTransformer([('num', make_pipeline(SimpleImputer(
        strategy='median', keep_empty_features=True), scaler), nums), ('cat',
        make_pipeline(SimpleImputer(strategy='constant',
        fill_value='__MISSING__'), OneHotEncoder(handle_unknown='ignore',
        sparse_output=False)), cats)])
    xs = [prepare(f, columns, cats) for f in (train, val, test)]
    pre.fit(xs[0])
    xs = [pre.transform(x).astype('float32') for x in xs]
    ys = [f[a.target].to_numpy() for f in (train, val, test)]
    if a.task == 'regression':
        ys = [np.asarray(y, dtype=float) for y in ys]
    return xs, ys, pre, columns, cats, [f.index.to_numpy() for f in (train, val, test)]
