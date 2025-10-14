import streamlit as st
import zipfile
import io
import os
import tempfile
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

st.set_page_config(layout="wide", page_title="Multi-Domain Data Analysis Portfolio")
@st.cache_data
def try_kagglehub_download(dataset_key):
    try:
        import kagglehub
        path = kagglehub.dataset_download(dataset_key)
        return path
    except Exception as e:
        return None
@st.cache_data
def try_kaggle_api_download(dataset_key):
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        tmpdir = tempfile.mkdtemp()
        api.dataset_download_files(dataset_key, path=tmpdir, unzip=True)
        return tmpdir
    except Exception:
        return None
@st.cache_data
def list_csvs_in_dir(path):
    csvs = []
    for root, _, files in os.walk(path):
        for f in files:
            if f.lower().endswith('.csv'):
                csvs.append(os.path.join(root, f))
    return csvs
@st.cache_data
def load_csv(path, nrows=None):
    return pd.read_csv(path, nrows=nrows)
def detect_column_types(df, categorical_threshold=0.05):
    """Return (numerical_cols, categorical_cols)"""
    num = df.select_dtypes(include=[np.number]).columns.tolist()
    non_num = df.select_dtypes(exclude=[np.number]).columns.tolist()
    # Heuristic: low-cardinality numeric columns may be categorical
    numeric_as_cat = [c for c in num if df[c].nunique(dropna=True) / max(1, len(df)) < categorical_threshold]
    numerical_cols = [c for c in num if c not in numeric_as_cat]
    categorical_cols = non_num + numeric_as_cat
    return numerical_cols, categorical_cols
def plot_numeric_distribution(df, col):
    fig, ax = plt.subplots(figsize=(6,3))
    ax.hist(df[col].dropna(), bins=40)
    ax.set_title(f'Histogram: {col}')
    ax.set_xlabel(col)
    ax.set_ylabel('Count')
    st.pyplot(fig)
def plot_boxplot(df, col):
    fig, ax = plt.subplots(figsize=(6,2.5))
    ax.boxplot(df[col].dropna(), vert=False)
    ax.set_title(f'Boxplot: {col}')
    st.pyplot(fig)
def plot_categorical_counts(df, col, top_n=20):
    counts = df[col].value_counts(dropna=False).nlargest(top_n)
    fig, ax = plt.subplots(figsize=(6, max(3, 0.25*len(counts))))
    ax.barh(counts.index.astype(str), counts.values)
    ax.set_title(f'Value counts: {col}')
    st.pyplot(fig)
def plot_correlation_heatmap(df, cols):
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(8,6))
    cax = ax.matshow(corr)
    fig.colorbar(cax)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90)
    ax.set_yticklabels(cols)
    ax.set_title('Correlation matrix')
    st.pyplot(fig)
def run_dataset_eda(name, root_path, sample_nrows=None):
    st.header(f"Dataset: {name}")
    csvs = list_csvs_in_dir(root_path)
    if not csvs:
        st.error('No CSV files found in dataset directory.')
        return

    st.write(f'Found {len(csvs)} CSV files. Choose which one to analyze.')
    chosen = st.selectbox('CSV files', csvs, index=0)
    with st.spinner('Loading CSV...'):
        try:
            df = load_csv(chosen, nrows=sample_nrows)
        except Exception as e:
            st.error(f'Failed to load CSV: {e}')
            return
    st.subheader('Preview & Basics')
    st.write('File:', chosen)
    st.write('Rows, columns:', df.shape)
    st.dataframe(df.head(50))
    st.subheader('Column info & missing values')
    col_info = pd.DataFrame({
        'dtype': df.dtypes.astype(str),
        'missing_count': df.isna().sum(),
        'unique_count': df.nunique(dropna=True)
    })
    st.dataframe(col_info)
    num_cols, cat_cols = detect_column_types(df)
    st.write(f'Numerical columns ({len(num_cols)}):', num_cols)
    st.write(f'Categorical columns ({len(cat_cols)}):', cat_cols)
    if num_cols:
        st.subheader('Numerical summary')
        st.write(df[num_cols].describe().T)
        selected_num = st.multiselect('Pick numeric columns to plot (hist + box)', num_cols, default=num_cols[:3])
        for col in selected_num:
            plot_numeric_distribution(df, col)
            plot_boxplot(df, col)
        topk = min(15, len(num_cols))
        variances = df[num_cols].var().sort_values(ascending=False)
        chosen_corr_cols = variances.index[:topk].tolist()
        if len(chosen_corr_cols) > 1:
            st.subheader('Correlation heatmap (top variance numeric columns)')
            plot_correlation_heatmap(df, chosen_corr_cols)
    if cat_cols:
        st.subheader('Categorical summary')
        for col in cat_cols[:6]: 
            plot_categorical_counts(df, col)
    st.subheader('Missing values')
    missing_pct = (df.isna().mean()*100).sort_values(ascending=False)
    st.write(missing_pct[missing_pct>0].head(20))
    if num_cols and len(num_cols) >= 2:
        st.subheader('PCA on numeric features')
        sample_df = df[num_cols].dropna()
        if len(sample_df) > 50000:
            sample_df = sample_df.sample(50000, random_state=42)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(sample_df)
        pca = PCA(n_components=min(10, X_scaled.shape[1]))
        pcs = pca.fit_transform(X_scaled)
        explained = pca.explained_variance_ratio_
        fig, ax = plt.subplots(figsize=(6,3))
        ax.plot(np.cumsum(explained), marker='o')
        ax.set_xlabel('Number of components')
        ax.set_ylabel('Cumulative explained variance')
        ax.set_title('PCA explained variance')
        st.pyplot(fig)
    st.subheader('Automatic baseline modeling (if target found)')
    target_guesses = [c for c in df.columns if c.lower() in ('class','label','target','fraud','is_fraud','sentiment')]
    if not target_guesses:
        for c in df.columns:
            if df[c].dropna().nunique() == 2:
                target_guesses.append(c)
    if target_guesses:
        target = st.selectbox('Choose target column for modeling', target_guesses)
        st.write('Selected target:', target)
        model_df = df.copy()
        X = model_df.drop(columns=[target])
        y = model_df[target]
        X = X.loc[:, X.isna().mean() < 0.75]
        numf = X.select_dtypes(include=[np.number]).columns.tolist()
        catf = X.select_dtypes(exclude=[np.number]).columns.tolist()
        imputer = SimpleImputer(strategy='median')
        if numf:
            X[numf] = imputer.fit_transform(X[numf])
        for c in catf:
            X[c] = X[c].astype(str).fillna('___nan___')
            X[c] = LabelEncoder().fit_transform(X[c])
        mask = y.notna()
        X = X.loc[mask]
        y = y.loc[mask]
        from sklearn.utils import resample
        balance = st.checkbox('Downsample majority class (simple balancing)', value=False)
        if balance:
            try:
                df_comb = pd.concat([X, y], axis=1)
                majority = df_comb[df_comb[target]==df_comb[target].mode().iloc[0]]
                minority = df_comb[df_comb[target]!=df_comb[target].mode().iloc[0]]
                majority_down = resample(majority, replace=False, n_samples=len(minority), random_state=42)
                df_bal = pd.concat([majority_down, minority])
                X = df_bal.drop(columns=[target])
                y = df_bal[target]
                st.write('Balanced dataset shape:', X.shape)
            except Exception as e:
                st.warning('Balancing failed: ' + str(e))
        try:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        except Exception:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        with st.spinner('Training baseline LogisticRegression...'):
            clf = LogisticRegression(max_iter=1000)
            clf.fit(X_train, y_train)
            y_pred_prob = clf.predict_proba(X_test)[:,1] if hasattr(clf, 'predict_proba') else clf.decision_function(X_test)
            y_pred = clf.predict(X_test)
            try:
                auc = roc_auc_score(y_test.astype(int), y_pred_prob)
                st.write(f'ROC AUC: {auc:.4f}')
            except Exception:
                st.write('ROC AUC not available for chosen target.')
            st.write('Classification report:')
            st.text(classification_report(y_test, y_pred, zero_division=0))
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(4,3))
            ax.matshow(cm)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            for (i, j), val in np.ndenumerate(cm):
                ax.text(j, i, val, ha='center', va='center')
            st.pyplot(fig)
    else:
        st.info('No obvious target column found automatically. If you want modeling, please ensure a target column named like class/label/target exists or has 2 unique values.')
    st.success('EDA complete for this dataset.')
st.title('🎯 Multi-Domain Data Analysis Portfolio')
st.markdown('Upload dataset zip files or attempt automatic Kaggle download. The app will run an exploratory data analysis using matplotlib and produce baseline models when possible.')
mode = st.radio('How do you want to provide datasets?', ['Auto-download from Kaggle (attempt)', 'Upload ZIP/CSV files manually'])
predefined = {
    'Credit card fraud': 'mlg-ulb/creditcardfraud',
    'Multidomain sentiment': 'jeromeblanchet/multidomain-sentiment-analysis-dataset',
    'Park biodiversity': 'nationalparkservice/park-biodiversity',
    'IEEE papers (abstracts & keywords)': 'neloybarman018/ieee-papers-abstract-and-keywords',
    'Papers by subject': 'arplusman/papers-by-subject',
    'Image characteristics': 'grassknoted/multidomain-image-characteristics-dataset'
}
if mode == 'Auto-download from Kaggle (attempt)':
    choice = st.selectbox('Choose dataset to download', list(predefined.keys()))
    ds_key = predefined[choice]
    st.write('Dataset key:', ds_key)

    with st.spinner('Attempting kagglehub download...'):
        path = try_kagglehub_download(ds_key)
    if path:
        st.success(f'Downloaded (kagglehub) to: {path}')
        run_dataset_eda(choice, path)
    else:
        st.info('kagglehub not available or download failed. Trying kaggle API...')
        path2 = try_kaggle_api_download(ds_key)
        if path2:
            st.success(f'Downloaded (kaggle API) to: {path2}')
            run_dataset_eda(choice, path2)
        else:
            st.error('Automatic download failed. Please use the Upload option instead, or configure kaggle/kagglehub.')
else:
    st.info('Upload a ZIP file (or a CSV). The app will extract ZIPs and list contained CSVs for analysis.')
    uploaded = st.file_uploader('Upload a ZIP or CSV file', type=['zip','csv'], accept_multiple_files=True)
    if uploaded:
        for up in uploaded:
            st.write('Uploaded file:', up.name)
            if up.name.lower().endswith('.zip'):
                tmpdir = tempfile.mkdtemp()
                with zipfile.ZipFile(io.BytesIO(up.read())) as zf:
                    zf.extractall(tmpdir)
                st.success(f'Extracted to {tmpdir}')
                run_dataset_eda(up.name, tmpdir)
            else:
                # single CSV
                tmpdir = tempfile.mkdtemp()
                target_path = os.path.join(tmpdir, up.name)
                with open(target_path, 'wb') as f:
                    f.write(up.read())
                run_dataset_eda(up.name, tmpdir)
