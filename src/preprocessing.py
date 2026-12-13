"""
Tien xu ly tu dong cho Customer Segmentation.

- Tu dong lay tat ca cot so (khong can khai bao danh sach feature).
- VarianceThreshold loai cot co phuong sai bang 0.
- Log1p tu dong cho cot khong am co skewness > 1.
- Parallel Analysis (Horn) tu dong xac dinh so thanh phan PCA.
- Tat ca tham so hoc duoc tren TRAIN; TEST chi duoc transform.
"""
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler


PARALLEL_ANALYSIS_ITERATIONS = 500
PARALLEL_ANALYSIS_PERCENTILE = 95
SKEWNESS_THRESHOLD = 1.0
CLIP_LOWER_QUANTILE = 0.01
CLIP_UPPER_QUANTILE = 0.99


def _numeric_feature_frame(df):
    """Lay tat ca cot so; loai ID dang chuoi tu dong."""
    numeric = df.select_dtypes(include=np.number).copy()
    numeric = numeric.replace([np.inf, -np.inf], np.nan)

    if numeric.shape[1] == 0:
        raise ValueError("Khong tim thay cot du lieu dang so de phan cum.")

    return numeric


def _parallel_analysis(X, n_iter=PARALLEL_ANALYSIS_ITERATIONS,
                       percentile=PARALLEL_ANALYSIS_PERCENTILE,
                       random_state=42):
    """
    Horn Parallel Analysis:
    So sanh eigenvalue du lieu that voi phan vi 95% eigenvalue
    tu du lieu ngau nhien (hoan vi doc lap tung cot).

    So component duoc giu la chuoi lien tiep tu PC1 ma eigenvalue
    du lieu that lon hon nguong ngau nhien.
    """
    X = np.asarray(X, dtype=float)
    n_samples, n_features = X.shape

    if n_features == 1:
        observed = np.array([1.0])
        random_threshold = np.array([1.0])
        return 1, pd.DataFrame({
            "component": ["PC1"],
            "observed_eigenvalue": observed,
            "random_eigenvalue_percentile": random_threshold,
            "retain": [True]
        })

    corr = np.corrcoef(X, rowvar=False)
    observed = np.linalg.eigvalsh(corr)[::-1]

    rng = np.random.default_rng(random_state)
    simulated = np.empty((n_iter, n_features), dtype=float)

    for i in range(n_iter):
        # Hoan vi rieng tung cot: giu phan phoi bien, pha tuong quan.
        random_matrix = np.column_stack([
            rng.permutation(X[:, j]) for j in range(n_features)
        ])
        random_corr = np.corrcoef(random_matrix, rowvar=False)
        simulated[i] = np.linalg.eigvalsh(random_corr)[::-1]

    threshold = np.percentile(simulated, percentile, axis=0)
    retain = observed > threshold

    # Chi lay cac PC lien tiep tu PC1, tranh giu PC sau neu PC truoc da rot.
    n_components = 0
    for is_retain in retain:
        if not is_retain:
            break
        n_components += 1

    # Bao ve truong hop rat hiem: khong co PC nao vuot nguong.
    if n_components == 0:
        n_components = 1

    table = pd.DataFrame({
        "component": [f"PC{i + 1}" for i in range(n_features)],
        "observed_eigenvalue": observed,
        "random_eigenvalue_percentile": threshold,
        "retain_by_parallel_analysis": retain,
        "selected_in_final_model": [
            i < n_components for i in range(n_features)
        ]
    })

    return n_components, table


def fit_preprocessor(train_df, random_state=42):
    """
    Hoc toan bo tham so tien xu ly chi tren tap TRAIN.
    Khong nhan danh sach feature do nguoi dung tu khai bao.
    """
    numeric = _numeric_feature_frame(train_df)

    # Thong ke dau vao va dien khuyet thieu bang median cua TRAIN.
    missing_count = numeric.isna().sum()
    unique_count = numeric.nunique(dropna=True)
    medians = numeric.median()
    imputed = numeric.fillna(medians)

    # Feature selection tu dong: chi loai cot khong co bien thien.
    selector = VarianceThreshold(threshold=0.0)
    selector.fit(imputed)

    selected_features = list(
        imputed.columns[selector.get_support()]
    )
    removed_features = [
        col for col in imputed.columns if col not in selected_features
    ]

    if not selected_features:
        raise ValueError("Tat ca cot deu co phuong sai bang 0.")

    data = imputed[selected_features].copy()

    # Gioi han outlier theo phan vi 1%-99%, hoc tren TRAIN.
    bounds = {}
    for col in selected_features:
        low, high = data[col].quantile([
            CLIP_LOWER_QUANTILE, CLIP_UPPER_QUANTILE
        ])
        bounds[col] = (float(low), float(high))
        data[col] = data[col].clip(low, high)

    # Log1p tu dong theo dieu kien thong ke, khong chi dinh ten cot.
    log_columns = []
    skewness = data.skew()
    for col in selected_features:
        if data[col].min() >= 0 and skewness[col] > SKEWNESS_THRESHOLD:
            data[col] = np.log1p(data[col])
            log_columns.append(col)

    # Chuan hoa truoc khi tinh ma tran tuong quan/PCA.
    scaler = StandardScaler()
    scaled = scaler.fit_transform(data.to_numpy())

    # Xac dinh so chieu bang Parallel Analysis.
    n_components, parallel_table = _parallel_analysis(
        scaled,
        n_iter=PARALLEL_ANALYSIS_ITERATIONS,
        percentile=PARALLEL_ANALYSIS_PERCENTILE,
        random_state=random_state
    )

    pca = PCA(n_components=n_components, svd_solver="full")
    pca.fit(scaled)

    # Bang kiem toan dac trung: ly do giu/loai tung cot.
    audit = pd.DataFrame({
        "feature": numeric.columns,
        "missing_values_train": missing_count.reindex(numeric.columns).values,
        "unique_values_train": unique_count.reindex(numeric.columns).values,
        "variance_after_imputation": imputed.var().reindex(numeric.columns).values,
        "skewness_before_log": numeric.fillna(medians).skew().reindex(numeric.columns).values,
        "selected_by_variance_threshold": [
            col in selected_features for col in numeric.columns
        ],
        "log1p_applied": [
            col in log_columns for col in numeric.columns
        ],
        "decision": [
            "Giu: phuong sai > 0" if col in selected_features
            else "Loai: phuong sai = 0"
            for col in numeric.columns
        ]
    })

    # Ma tran tuong quan de minh chung muc do du thua giua cac bien.
    correlation = data.corr()

    # Trong so PCA de giai thich dong gop cua cac bien goc.
    loadings = pd.DataFrame(
        pca.components_,
        index=[f"PC{i + 1}" for i in range(pca.n_components_)],
        columns=selected_features
    )

    explained = pd.DataFrame({
        "component": [f"PC{i + 1}" for i in range(pca.n_components_)],
        "eigenvalue": pca.explained_variance_,
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_explained_variance": np.cumsum(
            pca.explained_variance_ratio_
        )
    })

    return {
        "features": selected_features,
        "removed_features": removed_features,
        "dropped": [],
        "medians": medians[selected_features],
        "bounds": bounds,
        "log_columns": log_columns,
        "scaler": scaler,
        "pca": pca,
        "selector": selector,
        "feature_audit": audit,
        "parallel_analysis": parallel_table,
        "correlation": correlation,
        "loadings": loadings,
        "explained_variance": explained,
        "n_original_numeric_features": int(numeric.shape[1]),
        "n_selected_features": int(len(selected_features)),
        "n_components": int(n_components),
        "parallel_analysis_iterations": PARALLEL_ANALYSIS_ITERATIONS,
        "parallel_analysis_percentile": PARALLEL_ANALYSIS_PERCENTILE
    }


def transform(df, preprocessor):
    """Ap dung dung tham so da hoc tu TRAIN cho train/test/all."""
    columns = preprocessor["features"]
    numeric = df.reindex(columns=columns).copy()
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    numeric = numeric.fillna(preprocessor["medians"])

    for col in columns:
        low, high = preprocessor["bounds"][col]
        numeric[col] = numeric[col].clip(low, high)
        if col in preprocessor["log_columns"]:
            numeric[col] = np.log1p(numeric[col])

    scaled = preprocessor["scaler"].transform(numeric.to_numpy())
    pca_values = preprocessor["pca"].transform(scaled)

    X_scaled = pd.DataFrame(
        scaled, columns=columns, index=df.index
    )
    X_pca = pd.DataFrame(
        pca_values,
        columns=[f"PC{i + 1}" for i in range(pca_values.shape[1])],
        index=df.index
    )
    return X_scaled, X_pca
