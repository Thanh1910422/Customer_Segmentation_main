import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from src import config
from src.preprocessing import fit_preprocessor, transform
from src.utils import load_raw, save_csv, save_json, save_model


def data_quality_report(df):
    numeric = df.select_dtypes(include=np.number)
    return pd.DataFrame({
        "so_gia_tri_thieu": df.isna().sum(),
        "so_gia_tri_duy_nhat": df.nunique(dropna=True),
        "kieu_du_lieu": df.dtypes.astype(str),
        "so_gia_tri_vo_cuc": numeric.apply(lambda col: np.isinf(col).sum()),
        "min": numeric.min(),
        "median": numeric.median(),
        "max": numeric.max(),
        "skew": numeric.skew()
    })


def main():
    print("=" * 72)
    print("BUOC 1: TIEN XU LY VA GIAM CHIEU TU DONG")
    print("=" * 72)

    raw = load_raw()
    print(f"Du lieu goc: {raw.shape[0]} khach hang, {raw.shape[1]} cot.")
    print(f"Tong gia tri thieu: {int(raw.isna().sum().sum())}")

    evidence_dir = config.PREPROCESSING_RESULTS
    save_csv(raw.head(10), evidence_dir / "01_du_lieu_goc_10_dong.csv",
             index=True)
    save_csv(data_quality_report(raw),
             evidence_dir / "02_chat_luong_du_lieu.csv", index=True)

    # Chia train/test truoc khi hoc bat ky tham so nao.
    train_ids, test_ids = train_test_split(
        raw.index,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE
    )
    train_raw = raw.loc[train_ids]
    test_raw = raw.loc[test_ids]
    print(f"Train: {len(train_raw)} | Test: {len(test_raw)}")

    # Tat ca cot so duoc phat hien tu dong; khong khai bao danh sach feature.
    preprocessor = fit_preprocessor(
        train_raw, random_state=config.RANDOM_STATE
    )

    print("\n1. TU DONG CHON DAC TRUNG")
    print("So cot so ban dau:",
          preprocessor["n_original_numeric_features"])
    print("So cot sau VarianceThreshold:",
          preprocessor["n_selected_features"])
    print("Cot bi loai:", preprocessor["removed_features"] or "Khong co")
    print("Cac cot duoc bien doi Log1p:",
          preprocessor["log_columns"] or "Khong co")

    print("\n2. PARALLEL ANALYSIS")
    print("So lan mo phong:",
          preprocessor["parallel_analysis_iterations"])
    print("Nguong phan vi:",
          preprocessor["parallel_analysis_percentile"], "%")
    print("So thanh phan PCA duoc chon:",
          preprocessor["n_components"])
    pca = preprocessor["pca"]
    print("Phuong sai giai thich cua cac PC duoc giu:",
          f"{pca.explained_variance_ratio_.sum():.2%}")

    # Luu minh chung chi tiet.
    save_csv(preprocessor["feature_audit"],
             evidence_dir / "03_feature_selection_audit.csv")
    save_csv(preprocessor["parallel_analysis"],
             evidence_dir / "04_parallel_analysis.csv")
    save_csv(preprocessor["explained_variance"],
             evidence_dir / "05_pca_explained_variance.csv")
    save_csv(preprocessor["loadings"],
             evidence_dir / "06_pca_loadings.csv", index=True)
    save_csv(preprocessor["correlation"],
             evidence_dir / "07_feature_correlation_matrix.csv", index=True)

    # Bien doi train/test bang cung mot bo tham so hoc tren train.
    for split, part in (
        ("train", train_raw), ("test", test_raw), ("all", raw)
    ):
        X_scaled, X_pca = transform(part, preprocessor)
        save_csv(X_scaled, config.PROCESSED_DIR / f"{split}_scaled.csv",
                 index=True)
        save_csv(X_pca, config.PROCESSED_DIR / f"{split}_pca.csv",
                 index=True)

        if split == "train":
            save_csv(
                X_scaled.head(10),
                evidence_dir / "08_du_lieu_sau_chuan_hoa_10_dong.csv",
                index=True
            )

    save_model(preprocessor, config.PREPROCESSOR_PATH)

    info = {
        "method": "VarianceThreshold + Horn Parallel Analysis + PCA",
        "features": preprocessor["features"],
        "removed_features": preprocessor["removed_features"],
        "log_columns": preprocessor["log_columns"],
        "n_original_numeric_features":
            preprocessor["n_original_numeric_features"],
        "n_selected_features": preprocessor["n_selected_features"],
        "n_components": int(pca.n_components_),
        "explained_variance_ratio":
            pca.explained_variance_ratio_.tolist(),
        "cumulative_explained_variance":
            float(pca.explained_variance_ratio_.sum()),
        "parallel_analysis_iterations":
            preprocessor["parallel_analysis_iterations"],
        "parallel_analysis_percentile":
            preprocessor["parallel_analysis_percentile"],
        "n_train": len(train_raw),
        "n_test": len(test_raw),
        "test_size": config.TEST_SIZE,
        "random_state": config.RANDOM_STATE
    }
    save_json(info, config.PREPROCESSING_INFO)

    summary = pd.DataFrame([
        {
            "stage": "Original numeric data",
            "customers": len(raw),
            "dimensions": preprocessor["n_original_numeric_features"]
        },
        {
            "stage": "After automatic feature selection",
            "customers": len(train_raw),
            "dimensions": preprocessor["n_selected_features"]
        },
        {
            "stage": "After PCA selected by parallel analysis",
            "customers": len(train_raw),
            "dimensions": int(pca.n_components_)
        }
    ])
    save_csv(summary, evidence_dir / "09_dimension_reduction_summary.csv")

    print("\nDa luu minh chung tai:", evidence_dir)
    print("Da luu du lieu PCA tai:", config.PROCESSED_DIR)
    print("BUOC 1 HOAN TAT.")
    print("Tiep theo: python src/k_mean/select_k.py")


if __name__ == "__main__":
    main()
