import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import pairwise_distances, silhouette_samples  # noqa: E402

from src import config  # noqa: E402
from src.debug import show, show_line  # noqa: E402
from src.evaluation import cluster_metrics  # noqa: E402
from src.utils import load_model, load_split, save_csv  # noqa: E402

OUT = config.RESULTS_DIR / "refined_centers"
MAX_ITER = 300


def distances_to_centers(X, centers):
    distances = pairwise_distances(X, centers, metric="euclidean")
    show_line("Ma trận khoảng cách Euclid", shape=distances.shape,
              min=float(distances.min()), max=float(distances.max()))
    return distances


def compute_centers(X, labels, k):
    if np.bincount(labels, minlength=k).min() == 0:
        raise RuntimeError("Có cụm rỗng, không tính được tâm.")
    centers = np.vstack([X[labels == c].mean(axis=0) for c in range(k)])
    show_line("Tâm = trung bình điểm mỗi cụm",
              so_diem=np.bincount(labels, minlength=k))
    return centers


def refine(X, centers, initial_labels, max_iter=MAX_ITER):
    k = len(centers)
    labels = initial_labels.copy()
    show(f"Bước 0: {k} tâm khởi đầu (từ mô hình đã huấn luyện)", centers,
         rows=k)
    history = []
    for iteration in range(1, max_iter + 1):
        new_centers = compute_centers(X, labels, k)
        distances = distances_to_centers(X, new_centers)
        new_labels = distances.argmin(axis=1)
        changed = int((new_labels != labels).sum())
        history.append({
            "Iteration": iteration,
            "Changed_Customers": changed,
            "Max_Center_Shift": float(
                np.linalg.norm(new_centers - centers, axis=1).max()),
            "SSE": float((distances.min(axis=1) ** 2).sum())
        })
        show(f"Vòng {iteration}", history[-1])
        centers, labels = new_centers, new_labels
        if changed == 0:
            show(f"Hội tụ sau {iteration} vòng - tâm cuối cùng", centers,
                 rows=k)
            return centers, labels, pd.DataFrame(history)
    raise RuntimeError(f"Chưa hội tụ sau {max_iter} vòng.")


def evaluate(X, labels, k):
    metrics = cluster_metrics(X, labels, k)
    metrics["Negative_Silhouette_Share"] = float(
        (silhouette_samples(X, labels) < 0).mean())
    show("Chỉ số đánh giá", metrics)
    return metrics


def distance_table(ids, X, centers, labels):
    distances = distances_to_centers(X, centers)
    rows = np.arange(len(X))
    own = distances[rows, labels]
    others = distances.copy()
    others[rows, labels] = np.inf
    nearest_other = others.min(axis=1)
    table = pd.DataFrame(
        distances, columns=[f"Distance_{c}" for c in range(len(centers))])
    table.insert(0, "CUST_ID", ids)
    table.insert(1, "Cluster", labels)
    table["Own_Distance"] = own
    table["Nearest_Other_Distance"] = nearest_other
    table["Margin"] = 1 - own / np.maximum(nearest_other, 1e-12)
    show(f"Bảng khoảng cách tới các tâm ({len(table)} khách)", table)
    return table


def main():
    print("=" * 72)
    print("TINH CHỈNH TÂM CỤM VÀ TÍNH LẠI KHOẢNG CÁCH")
    print("=" * 72)
    X_train, X_test = load_split("train"), load_split("test")
    train, test = X_train.to_numpy(), X_test.to_numpy()

    kmeans = load_model(config.KMEANS_MODEL, "src/k_mean/train.py")
    gmm = load_model(config.GMM_MODEL, "src/gmm/train.py")
    models = {
        "kmeans": (kmeans, kmeans.cluster_centers_),
        "gmm": (gmm, gmm.means_)
    }

    summary = []
    for name, (model, start_centers) in models.items():
        k = len(start_centers)
        before = {"Train": model.predict(train), "Test": model.predict(test)}
        centers, train_labels, history = refine(
            train, start_centers, before["Train"])
        after = {
            "Train": train_labels,
            "Test": distances_to_centers(test, centers).argmin(axis=1)
        }

        print(f"\n--- {name.upper()} ---")
        print(f"Hội tụ sau {len(history)} vòng.")
        print(history.round(5).to_string(index=False))

        for split, ids, X in (("Train", X_train.index, train),
                              ("Test", X_test.index, test)):
            for stage, labels in (("Truoc", before[split]),
                                  ("Sau", after[split])):
                summary.append({
                    "Model": name, "Split": split, "Stage": stage,
                    **evaluate(X, labels, k),
                    "Changed_Customers": (
                        int((before[split] != after[split]).sum())
                        if stage == "Sau" else 0)
                })
            save_csv(distance_table(ids, X, centers, after[split]),
                     OUT / f"{name}_{split.lower()}_distances.csv")

        names = [f"Cluster_{c}" for c in range(k)]
        between = pd.DataFrame(distances_to_centers(centers, centers),
                               columns=names, index=pd.Index(names, name="From"))
        print("Khoảng cách giữa các tâm sau tinh chỉnh:")
        print(between.round(3).to_string())

        save_csv(history, OUT / f"{name}_history.csv")
        save_csv(pd.DataFrame(centers, columns=X_train.columns,
                              index=pd.Index(range(k), name="Cluster")),
                 OUT / f"{name}_centers.csv", index=True)
        save_csv(between, OUT / f"{name}_center_distances.csv", index=True)

    table = pd.DataFrame(summary)
    save_csv(table, OUT / "summary.csv")
    print("\nSO SÁNH TRƯỚC / SAU")
    print(table[["Model", "Split", "Stage", "Silhouette", "Davies_Bouldin",
                 "Calinski_Harabasz", "Negative_Silhouette_Share",
                 "Min_Cluster_Share", "Changed_Customers"]]
          .round(4).to_string(index=False))
    print(f"\nĐã lưu kết quả tại {OUT}")


if __name__ == "__main__":
    main()
