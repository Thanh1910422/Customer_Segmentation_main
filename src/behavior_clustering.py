"""Phân cụm theo 4 biến hành vi (thang 0-1) để các cụm tách rõ hơn.

Chạy độc lập, không ghi đè mô hình hay kết quả của quy trình chính.
Mọi tham số được học trên train; test chỉ dùng để đánh giá.
Chỉ số ở đây đo trên không gian 4 biến, KHÔNG so trực tiếp được với chỉ số
đo trên không gian PCA 6 chiều của quy trình chính.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src import config  # noqa: E402
from src.debug import show  # noqa: E402
from src.evaluation import (  # noqa: E402
    cluster_metrics,
    cluster_profile_median,
    generalization_ari,
    silhouette_by_cluster,
    stability_ari
)
from src.gmm.model import make_gmm  # noqa: E402
from src.k_mean.model import make_kmeans, scan_k  # noqa: E402
from src.utils import load_raw, save_csv, save_model  # noqa: E402

OUT = config.RESULTS_DIR / "behavior"
MODEL_PATH = config.MODELS_DIR / "behavior.joblib"
FEATURES = ["PURCHASES_FREQUENCY", "CASH_ADVANCE_FREQUENCY",
            "PRC_FULL_PAYMENT", "CREDIT_UTILIZATION"]
LABELS_VI = ["Tần suất mua", "Tần suất rút tiền",
             "Tỷ lệ trả đủ", "Tỷ lệ dùng hạn mức"]


def build_features(raw, credit_limit_median):
    """4 biến hành vi, đều nằm trong khoảng 0-1."""
    limit = raw["CREDIT_LIMIT"].fillna(credit_limit_median)
    show(f"Bước 1: CREDIT_LIMIT sau khi điền thiếu bằng trung vị train "
         f"({credit_limit_median:.2f})", limit)
    data = raw[FEATURES[:3]].copy()
    data["CREDIT_UTILIZATION"] = raw["BALANCE"] / limit
    show("Bước 2: 4 biến hành vi (CREDIT_UTILIZATION = BALANCE / "
         "CREDIT_LIMIT) trước khi cắt", data)
    show("Bước 2b: thống kê trước khi cắt về [0, 1]",
         data.describe().T, rows=4)
    clipped = data.clip(0, 1)
    show("Bước 3: sau khi cắt về khoảng [0, 1]", clipped)
    return clipped


def plot_projection(X, labelings, pca, path):
    """Chiếu PCA 2D; hai mô hình dùng cùng một hệ trục."""
    points = pca.transform(X)
    ratio = pca.explained_variance_ratio_
    show(f"Toạ độ PC1/PC2 của {len(points)} điểm test "
         f"(phương sai giải thích: {np.round(ratio, 4)})", points)
    figure, axes = plt.subplots(1, len(labelings), figsize=(14, 6),
                                sharex=True, sharey=True)
    for axis, (name, labels) in zip(axes, labelings.items()):
        for cluster in np.unique(labels):
            mask = labels == cluster
            axis.scatter(points[mask, 0], points[mask, 1], s=10, alpha=0.5,
                         label=f"Cụm {cluster} ({mask.mean():.1%})")
        axis.set_title(f"{name} - tập test")
        axis.set_xlabel(f"PC1 ({ratio[0]:.1%} phương sai)")
        axis.set_ylabel(f"PC2 ({ratio[1]:.1%} phương sai)")
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_profile(data, labels, path):
    """Trung bình 4 biến theo cụm."""
    means = data.groupby(labels).mean().to_numpy()
    show("Trung bình 4 biến theo cụm (dữ liệu heatmap)",
         pd.DataFrame(means, columns=FEATURES), rows=len(means))
    figure, axis = plt.subplots(figsize=(9, 4.5))
    image = axis.imshow(means, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    axis.set_xticks(range(len(FEATURES)), LABELS_VI)
    axis.set_yticks(range(len(means)),
                    [f"Cụm {c}" for c in range(len(means))])
    for (row, column), value in np.ndenumerate(means):
        axis.text(column, row, f"{value:.2f}", ha="center", va="center",
                  color="white" if value > 0.6 else "black")
    axis.set_title("Trung bình theo cụm - K-Means (toàn bộ khách hàng)")
    figure.colorbar(image)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def main():
    (OUT / "plots").mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    train_ids, test_ids = train_test_split(
        raw.index, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE)
    limit_median = float(raw.loc[train_ids, "CREDIT_LIMIT"].median())
    data = build_features(raw, limit_median)
    X_train = data.loc[train_ids].to_numpy()
    X_test = data.loc[test_ids].to_numpy()
    show(f"Chia dữ liệu: train={len(X_train)}, test={len(X_test)} "
         f"(trung vị CREDIT_LIMIT train = {limit_median:.2f}) - X_train",
         X_train)
    show("X_test", X_test)

    print("== Chọn K trên train ==")
    table, k = scan_k(X_train)
    print(f"Chọn K={k}")
    save_csv(table, OUT / "k_selection.csv")

    print("== Chọn covariance_type của GMM trên train ==")
    scores = []
    for covariance_type in config.COVARIANCE_TYPES:
        model = make_gmm(k, covariance_type).fit(X_train)
        if not model.converged_:
            continue
        metrics = cluster_metrics(X_train, model.predict(X_train), k)
        scores.append({"covariance_type": covariance_type,
                       "silhouette": metrics["Silhouette"],
                       "bic": model.bic(X_train),
                       "min_cluster_share": metrics["Min_Cluster_Share"]})
    scores = pd.DataFrame(scores)
    print(scores.round(4).to_string(index=False))
    covariance = scores.loc[scores["silhouette"].idxmax(), "covariance_type"]
    save_csv(scores, OUT / "gmm_selection.csv")

    factories = {
        "K-Means": lambda seed: make_kmeans(k, seed),
        f"GMM ({covariance})": lambda seed: make_gmm(k, covariance, seed)
    }
    models, test_labels, all_labels, rows = {}, {}, {}, []
    for name, factory in factories.items():
        model = factory(config.RANDOM_STATE).fit(X_train)
        models[name] = model
        test_labels[name] = model.predict(X_test)
        all_labels[name] = model.predict(data.to_numpy())
        show(f"{name}: số khách mỗi cụm trên test / toàn bộ",
             pd.DataFrame({
                 "test": np.bincount(test_labels[name], minlength=k),
                 "all": np.bincount(all_labels[name], minlength=k)}),
             rows=k)
        metrics = cluster_metrics(X_test, test_labels[name], k)
        _, negative, _ = silhouette_by_cluster(X_test, test_labels[name], k)
        stability, stability_std = stability_ari(factory, X_train)
        rows.append({
            "Model": name, **metrics,
            "Negative_Silhouette_Share": negative,
            "Generalization_ARI": generalization_ari(
                factory, X_test, test_labels[name]),
            "Stability_ARI_Mean": stability,
            "Stability_ARI_Std": stability_std
        })
    evaluation = pd.DataFrame(rows)
    print("== Đánh giá trên test (ổn định: đo trên train) ==")
    print(evaluation.T.to_string())
    save_csv(evaluation, OUT / "evaluation.csv")

    for name, labels in all_labels.items():
        profile = cluster_profile_median(raw, labels, [
            "BALANCE", "PURCHASES", "CASH_ADVANCE", "CREDIT_LIMIT",
            "PAYMENTS"])
        behaviour = data.groupby(labels).mean()
        for column in FEATURES:
            profile[f"mean_{column}"] = behaviour[column].to_numpy()
        slug = "kmeans" if name == "K-Means" else "gmm"
        print(f"\n== Hồ sơ cụm {name} ==")
        print(profile.round(2).to_string(index=False))
        save_csv(profile, OUT / f"cluster_profiles_{slug}.csv")

    segments = data.copy()
    segments["KMeans_Cluster"] = all_labels["K-Means"]
    segments["GMM_Cluster"] = all_labels[f"GMM ({covariance})"]
    show("Bảng phân khúc toàn bộ khách hàng", segments)
    save_csv(segments.reset_index(), OUT / "customer_segments.csv")
    save_model({"models": models, "features": FEATURES,
                "credit_limit_median": limit_median}, MODEL_PATH)

    projection = PCA(n_components=2).fit(X_train)
    plot_projection(X_test, test_labels, projection,
                    OUT / "plots" / "test_clusters_pc1_pc2.png")
    plot_profile(data, all_labels["K-Means"],
                 OUT / "plots" / "kmeans_profile.png")
    print(f"\nĐã lưu kết quả tại {OUT}")


if __name__ == "__main__":
    main()
