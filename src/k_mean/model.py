"""Định nghĩa mô hình K-Means và hàm quét số cụm K."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src import config
from src.debug import show, show_line
from src.evaluation import cluster_metrics


def make_kmeans(n_clusters, random_state=config.RANDOM_STATE):
    """K-Means với tham số cố định cho toàn dự án."""
    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=50,
        max_iter=500,
        random_state=random_state
    )
    show_line("Tạo mô hình", K=n_clusters, init="k-means++", n_init=50,
              max_iter=500, random_state=random_state)
    return model


def scan_k(X, k_min=config.KMEANS_K_MIN, k_max=config.KMEANS_K_MAX,
           min_cluster_share=config.MIN_CLUSTER_SHARE,
           scan_min=config.KMEANS_SCAN_MIN):
    X = np.asarray(X)
    k_max = min(k_max, len(X) - 1)
    scan_min = min(scan_min, k_min)
    show(f"Bước 1: dữ liệu đầu vào, quét K={scan_min}..{k_max} "
         f"(dải nghiệp vụ K>={k_min})", X)
    rows = []
    for k in range(scan_min, k_max + 1):
        model = make_kmeans(k).fit(X)
        show(f"K={k}: tâm cụm sau khi huấn luyện (n_iter={model.n_iter_})",
             model.cluster_centers_, rows=k)
        metrics = cluster_metrics(X, model.labels_, k)
        rows.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette": metrics["Silhouette"],
            "davies_bouldin": metrics["Davies_Bouldin"],
            "calinski_harabasz": metrics["Calinski_Harabasz"],
            "min_cluster_share": metrics["Min_Cluster_Share"]
        })
        print(f"K={k}: Inertia={model.inertia_:.2f}, "
              f"Silhouette={metrics['Silhouette']:.4f}, "
              f"Davies-Bouldin={metrics['Davies_Bouldin']:.4f}, "
              f"Calinski-Harabasz={metrics['Calinski_Harabasz']:.2f}, "
              f"cụm nhỏ nhất={metrics['Min_Cluster_Share']:.1%}"
              + ("  [tham khảo]" if k < k_min else ""))

    table = pd.DataFrame(rows)
    show("Bước 2: bảng chỉ số theo K", table, rows=len(table))
    table["in_business_range"] = table["k"] >= k_min
    ranked = table[table["in_business_range"]]
    table["mean_metric_rank"] = (
        ranked["silhouette"].rank(ascending=False, method="average")
        + ranked["davies_bouldin"].rank(ascending=True, method="average")
        + ranked["calinski_harabasz"].rank(ascending=False, method="average")
    ) / 3
    table["eligible"] = (table["in_business_range"]
                         & (table["min_cluster_share"] >= min_cluster_share))
    show("Bước 3: thứ hạng trung bình Silhouette/DB/CH và điều kiện "
         f"cụm nhỏ nhất >= {min_cluster_share:.0%}",
         table[["k", "silhouette", "davies_bouldin", "calinski_harabasz",
                "min_cluster_share", "mean_metric_rank", "eligible"]],
         rows=len(table))
    candidates = table[table["eligible"]]
    if candidates.empty:
        print("Cảnh báo: không K nào đạt tỷ lệ cụm tối thiểu; xét cả dải nghiệp vụ.")
        candidates = table[table["in_business_range"]]
    best_k = int(
        candidates.sort_values(["mean_metric_rank", "k"]).iloc[0]["k"]
    )
    show(f"Kết quả: K tốt nhất = {best_k} (ứng viên hợp lệ: "
         f"{candidates['k'].tolist()})")
    return table, best_k
