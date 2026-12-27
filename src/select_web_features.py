"""Chọn số ít biến nhập trên trang web (app.py) bằng Sequential Forward Selection.

Ý tưởng: trên web người dùng chỉ nhập m biến; các biến còn lại được ước lượng
bằng KNN imputation (trung bình của K khách hàng train giống nhất theo m biến
đã nhập, và có cùng kiểu "có/không" hành vi - vd. cùng không ứng tiền mặt), rồi đưa qua đúng pipeline PCA + K-Means đã huấn luyện.

Thuật toán (chỉ dùng tập TRAIN để chọn, tập TEST để kiểm tra):
  1. Bắt đầu với tập biến rỗng.
  2. Mỗi bước thử thêm từng biến còn lại; giữ biến làm tỷ lệ đồng thuận
     (nhãn K-Means khi chỉ nhập các biến đã chọn == nhãn khi nhập đủ 17 biến)
     tăng nhiều nhất.  Khi đánh giá trên train, loại chính khách hàng đó
     khỏi danh sách láng giềng để không "nhìn thấy đáp án".
  3. Dừng khi đồng thuận >= MIN_AGREEMENT và biến thêm tiếp theo chỉ làm
     đồng thuận tăng < MIN_GAIN (lợi ích giảm dần - điểm khuỷu).

Kết quả: results/comparison/web_feature_selection.csv và web_features.json.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from src import config
from src.preprocessing import transform
from src.utils import load_raw, require, save_csv, save_json

N_NEIGHBORS = 15        # số láng giềng dùng để ước lượng biến không nhập
MIN_AGREEMENT = 0.90    # đồng thuận tối thiểu với mô hình đủ 17 biến
MIN_GAIN = 0.01         # thêm biến mà tăng < 1 điểm % thì dừng
ZERO_SHARE = 0.05       # biến có >= 5% giá trị 0 dùng để phân tầng láng giềng
OUT_CSV = config.COMPARISON_RESULTS / "web_feature_selection.csv"
OUT_JSON = config.COMPARISON_RESULTS / "web_features.json"


def zero_mask(df, feats):
    """Ma trận True/False: giá trị bằng 0 (vd. không ứng tiền, không mua trả góp)."""
    return (df.reindex(columns=feats).fillna(-1).to_numpy() == 0)


# Ràng buộc logic giữa các biến (đúng với gần 100% khách hàng trong dữ liệu):
# một biến trong nhóm bằng 0 thì mọi biến còn lại của nhóm cũng bằng 0.
# Vd. số lần ứng tiền = 0  =>  số tiền ứng = 0 và tần suất ứng tiền = 0.
ZERO_GROUPS = [
    (["CASH_ADVANCE", "CASH_ADVANCE_FREQUENCY", "CASH_ADVANCE_TRX"],
     ["CASH_ADVANCE", "CASH_ADVANCE_FREQUENCY", "CASH_ADVANCE_TRX"]),
    (["PURCHASES", "PURCHASES_FREQUENCY", "PURCHASES_TRX"],
     ["PURCHASES", "PURCHASES_FREQUENCY", "PURCHASES_TRX", "ONEOFF_PURCHASES",
      "ONEOFF_PURCHASES_FREQUENCY", "INSTALLMENTS_PURCHASES", "PURCHASES_INSTALLMENTS_FREQUENCY"]),
    (["ONEOFF_PURCHASES", "ONEOFF_PURCHASES_FREQUENCY"],
     ["ONEOFF_PURCHASES", "ONEOFF_PURCHASES_FREQUENCY"]),
    (["INSTALLMENTS_PURCHASES", "PURCHASES_INSTALLMENTS_FREQUENCY"],
     ["INSTALLMENTS_PURCHASES", "PURCHASES_INSTALLMENTS_FREQUENCY"]),
]


def zero_rules(feats, prep):
    """Trả về (danh sách luật theo chỉ số cột, giá trị đã chuẩn hóa của số 0 cho từng cột)."""
    rules = [([feats.index(f) for f in trig if f in feats], [feats.index(f) for f in targ if f in feats])
             for trig, targ in ZERO_GROUPS]
    zero_scaled = transform(pd.DataFrame([{f: 0.0 for f in feats}]), prep)[0].to_numpy()[0]
    return rules, zero_scaled


def impute(S_query, S_ref, keep_idx, k, exclude_self=False, Z_query=None, Z_ref=None, zero_cols=(),
           rules=None, zero_scaled=None):
    """Điền các cột không nhập bằng trung bình K láng giềng gần nhất (không gian đã chuẩn hóa).

    Nếu truyền Z_query/Z_ref: láng giềng phải có CÙNG kiểu hành vi bằng 0 / khác 0 với
    khách hàng ở các biến đã nhập thuộc zero_cols (vd. đã nhập "tần suất ứng tiền = 0"
    thì chỉ lấy láng giềng cũng không ứng tiền) - KNN phân tầng theo kiểu hành vi.
    """
    hidden = [i for i in range(S_ref.shape[1]) if i not in keep_idx]
    X = S_query.copy()
    if not hidden:
        return X
    strata = [i for i in keep_idx if i in zero_cols] if Z_query is not None else []
    if strata:
        keys_q = [tuple(r) for r in Z_query[:, strata]]
        groups = {}
        for qi, key in enumerate(keys_q):
            groups.setdefault(key, []).append(qi)
    else:
        groups = {(): list(range(len(S_query)))}
    for key, rows in groups.items():
        cand = np.arange(len(S_ref))
        if strata:
            # Ưu tiên láng giềng khớp hoàn toàn kiểu 0/khác 0; nếu không đủ K người
            # (dữ liệu nhập tự mâu thuẫn) thì nới dần: cho phép lệch 1, 2, ... biến.
            miss = (Z_ref[:, strata] != np.array(key)).sum(axis=1)
            for t in range(len(strata) + 1):
                if (miss <= t).sum() >= k + int(exclude_self):
                    cand = np.where(miss <= t)[0]
                    break
        n = min(k + int(exclude_self), len(cand))
        nn = NearestNeighbors(n_neighbors=n).fit(S_ref[cand][:, keep_idx])
        _, idx = nn.kneighbors(S_query[rows][:, keep_idx])
        if exclude_self:
            idx = idx[:, 1:]
        X[np.ix_(rows, hidden)] = S_ref[cand[idx]][:, :, hidden].mean(axis=1)
    # Áp ràng buộc logic: đã nhập một biến của nhóm bằng 0 thì các biến không nhập cùng nhóm = 0.
    if rules and Z_query is not None and zero_scaled is not None:
        for trig, targ in rules:
            trig_in = [i for i in trig if i in keep_idx]
            targ_hid = [i for i in targ if i in hidden]
            if not trig_in or not targ_hid:
                continue
            rows_zero = np.where(Z_query[:, trig_in].any(axis=1))[0]
            if len(rows_zero):
                X[np.ix_(rows_zero, targ_hid)] = zero_scaled[targ_hid]
    return X


def main():
    print("=" * 72)
    print("CHON BIEN NHAP CHO WEB: SEQUENTIAL FORWARD SELECTION + KNN IMPUTATION")
    print("=" * 72)
    require(config.PREPROCESSOR_PATH, "src/prepare_data.py")
    require(config.KMEANS_MODEL, "src/k_mean/train.py")
    prep = joblib.load(config.PREPROCESSOR_PATH)
    km = joblib.load(config.KMEANS_MODEL)
    pca, feats = prep["pca"], prep["features"]

    raw = load_raw()
    tr, te = train_test_split(raw.index.to_numpy(), test_size=config.TEST_SIZE,
                              random_state=config.RANDOM_STATE)
    S_tr = transform(raw.loc[tr], prep)[0].to_numpy()
    S_te = transform(raw.loc[te], prep)[0].to_numpy()
    ref_tr = km.predict(pca.transform(S_tr))
    ref_te = km.predict(pca.transform(S_te))
    Z_tr, Z_te = zero_mask(raw.loc[tr], feats), zero_mask(raw.loc[te], feats)
    # Biến có >= 5% khách hàng bằng 0 được coi là "có/không có hành vi".
    zero_cols = [i for i in range(len(feats)) if Z_tr[:, i].mean() >= ZERO_SHARE]
    rules, zero_scaled = zero_rules(feats, prep)

    def agreement(keep, S, ref, exclude_self):
        Z = Z_tr if exclude_self else Z_te
        X = impute(S, S_tr, [feats.index(f) for f in keep], N_NEIGHBORS, exclude_self,
                   Z, Z_tr, zero_cols, rules, zero_scaled)
        return float((km.predict(pca.transform(X)) == ref).mean())

    keep, rows = [], []
    while len(keep) < len(feats):
        scores = {f: agreement(keep + [f], S_tr, ref_tr, True)
                  for f in feats if f not in keep}
        best = max(scores, key=scores.get)
        keep.append(best)
        rows.append({"step": len(keep), "added_feature": best,
                     "agreement_train": scores[best],
                     "agreement_test": agreement(keep, S_te, ref_te, False)})
        print(f"{len(keep):>2}. + {best:<34} train {scores[best]:.4f} "
              f"test {rows[-1]['agreement_test']:.4f}")

    table = pd.DataFrame(rows)
    table["gain_train"] = table["agreement_train"].diff().fillna(table["agreement_train"])
    # Dừng: đạt ngưỡng đồng thuận và bước kế tiếp tăng < MIN_GAIN.
    n_sel = len(feats)
    for i in range(len(table) - 1):
        if (table.loc[i, "agreement_train"] >= MIN_AGREEMENT
                and table.loc[i + 1, "gain_train"] < MIN_GAIN):
            n_sel = i + 1
            break
    table["selected"] = table["step"] <= n_sel
    save_csv(table, OUT_CSV)

    chosen = table.loc[table["selected"], "added_feature"].tolist()
    info = {
        "method": "Sequential Forward Selection + KNN imputation",
        "n_neighbors": N_NEIGHBORS, "zero_share": ZERO_SHARE,
        "zero_features": [feats[i] for i in zero_cols], "min_agreement": MIN_AGREEMENT, "min_gain": MIN_GAIN,
        "features": chosen,
        "agreement_train": float(table.loc[n_sel - 1, "agreement_train"]),
        "agreement_test": float(table.loc[n_sel - 1, "agreement_test"]),
    }
    save_json(info, OUT_JSON)
    print(f"\nChon {len(chosen)}/{len(feats)} bien: {chosen}")
    print(f"Dong thuan voi mo hinh du bien: train {info['agreement_train']:.2%}, "
          f"test {info['agreement_test']:.2%}")
    print("Tiep theo: python app.py")


if __name__ == "__main__":
    main()
