import pandas as pd


def filter_dataset(df, search_text="", search_column=None, max_rows=None):
    filtered = df.copy()
    if search_text:
        if search_column and search_column in filtered.columns:
            columns = [search_column]
        else:
            columns = [
                column for column in filtered.columns
                if pd.api.types.is_string_dtype(filtered[column])
                or pd.api.types.is_object_dtype(filtered[column])
                or pd.api.types.is_numeric_dtype(filtered[column])
            ]
        mask = pd.Series(False, index=filtered.index)
        for column in columns:
            mask |= filtered[column].astype("string").str.contains(
                search_text,
                case=False,
                na=False,
                regex=False,
            )
        filtered = filtered.loc[mask]
    if max_rows is not None:
        filtered = filtered.head(max_rows)
    return filtered


def friendly_error(operation, exc):
    message = str(exc).strip()
    if not message:
        message = exc.__class__.__name__
    return f"{operation} failed: {message}"


def register_session_dataset(name, df, session_state):
    datasets = dict(session_state.setdefault("dataset_sessions", {}))
    datasets[str(name)] = df
    session_state["dataset_sessions"] = datasets
