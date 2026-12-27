"""Trang web phân khúc khách hàng thẻ tín dụng (Flask) – chạy trên máy và trên Vercel.

Toàn bộ xử lý viết bằng Python trong tệp này; phần giao diện nằm riêng ở index.html
(bố cục) và style.css (màu, phông). Trang đọc trực tiếp mô hình đã huấn luyện trong
models/ (preprocessor, K-Means, GMM), nên luôn khớp với kết quả hiện tại.

Cách dùng trên máy:
    1. Chạy pipeline (xem README) để có models/ và results/comparison/.
    2. python src/select_web_features.py   (chọn 7 biến nhập; app.py tự chạy nếu thiếu)
    3. (Tùy chọn, cho khung hỏi đáp) tạo file .env:  GEMINI_API_KEY=khoa_cua_ban
    4. python app.py   rồi mở http://localhost:8000

Triển khai Vercel: đẩy repo lên GitHub, Import vào Vercel (Framework Preset: Flask);
khóa Gemini đặt trong Settings → Environment Variables:  GEMINI_API_KEY
"""
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("CS_VERBOSE", "0")       # tắt in dữ liệu trung gian
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import train_test_split

from src import config
from src.preprocessing import transform
from src.select_web_features import OUT_JSON as WEB_JSON, N_NEIGHBORS, impute, zero_mask, zero_rules

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
N_POINTS = 240          # số khách hàng mẫu vẽ trên mặt phẳng PC1–PC2

# ---------------------------------------------------------------------------
# 1. Nhãn hiển thị cho các biến và các phân khúc
# ---------------------------------------------------------------------------
LABELS = {
    "BALANCE": "Số dư (BALANCE)",
    "BALANCE_FREQUENCY": "Tần suất cập nhật số dư (0–1)",
    "PURCHASES": "Tổng chi tiêu (PURCHASES)",
    "ONEOFF_PURCHASES": "Mua một lần (ONEOFF_PURCHASES)",
    "INSTALLMENTS_PURCHASES": "Mua trả góp (INSTALLMENTS_PURCHASES)",
    "CASH_ADVANCE": "Ứng tiền mặt (CASH_ADVANCE)",
    "PURCHASES_FREQUENCY": "Tần suất mua sắm (0–1)",
    "ONEOFF_PURCHASES_FREQUENCY": "Tần suất mua một lần (0–1)",
    "PURCHASES_INSTALLMENTS_FREQUENCY": "Tần suất mua trả góp (0–1)",
    "CASH_ADVANCE_FREQUENCY": "Tần suất ứng tiền mặt (0–1)",
    "CASH_ADVANCE_TRX": "Số lần ứng tiền mặt",
    "PURCHASES_TRX": "Số giao dịch mua",
    "CREDIT_LIMIT": "Hạn mức tín dụng (CREDIT_LIMIT)",
    "PAYMENTS": "Tổng thanh toán (PAYMENTS)",
    "MINIMUM_PAYMENTS": "Thanh toán tối thiểu",
    "PRC_FULL_PAYMENT": "Tỷ lệ trả đủ (0–1)",
    "TENURE": "Thời gian dùng thẻ (tháng)",
}
GROUPS = [  # (tiêu đề nhóm, kiểu ô nhập)
    ("Số tiền", "money"),
    ("Số giao dịch", "count"),
    ("Tần suất và tỷ lệ (0–1)", "ratio"),
]

# tên phân khúc -> (nhãn ngắn, màu biểu đồ, màu chữ Streamlit, mô tả)
SEGMENTS = {
    "Ít hoạt động": ("Ít hoạt động", "#8a94a6", "gray",
                     "Số dư và chi tiêu thấp, gần như không ứng tiền mặt; thẻ ít được dùng."),
    "Mua sắm một lần": ("Mua một lần", "#2f7cf6", "blue",
                        "Chủ yếu mua một lần (không trả góp), tần suất mua thấp, ít ứng tiền mặt."),
    "Mua trả góp thường xuyên": ("Trả góp", "#2bb673", "green",
                                 "Mua sắm rất thường xuyên, phần lớn qua trả góp; số dư thấp, ít ứng tiền."),
    "Chi tiêu cao": ("Chi tiêu cao", "#7a4dff", "violet",
                     "Chi tiêu lớn, mua thường xuyên cả một lần lẫn trả góp; hạn mức cao."),
    "Mua sắm và ứng tiền cao": ("Mua & ứng tiền", "#e8890c", "orange",
                                "Vừa mua sắm vừa ứng tiền mặt nhiều; số dư và hạn mức lớn."),
    "Chủ yếu ứng tiền mặt": ("Ứng tiền mặt", "#e5484d", "red",
                             "Gần như không mua sắm; dùng thẻ chủ yếu để ứng tiền mặt và giữ dư nợ."),
}
SPARE_COLORS = ["#0ea5b7", "#c2410c", "#a16207", "#be185d", "#4d7c0f", "#475569"]
NUMBER_WORDS = {2: "Hai", 3: "Ba", 4: "Bốn", 5: "Năm", 6: "Sáu", 7: "Bảy",
                8: "Tám", 9: "Chín", 10: "Mười"}


def name_clusters(raw, labels):
    """Đặt tên phân khúc theo trung vị hành vi của từng cụm: {cluster id: tên}."""
    df = raw.copy()
    df["_c"] = np.asarray(labels)
    names = {}
    for c, g in df.groupby("_c"):
        med, mean = g.median(numeric_only=True), g.mean(numeric_only=True)
        lv = {col: float((raw[col] <= med[col]).mean()) for col in
              ["BALANCE", "PURCHASES", "CASH_ADVANCE", "CREDIT_LIMIT", "PURCHASES_FREQUENCY"]}
        buy, cash, bal = lv["PURCHASES"], lv["CASH_ADVANCE"], lv["BALANCE"]
        total = max(mean["PURCHASES"], 1e-9)
        inst_share = mean["INSTALLMENTS_PURCHASES"] / total
        oneoff_share = mean["ONEOFF_PURCHASES"] / total
        if buy < 0.35 and cash > 0.6:
            name = "Chủ yếu ứng tiền mặt"
        elif buy > 0.5 and cash > 0.6:
            name = "Mua sắm và ứng tiền cao"
        elif buy > 0.75 and lv["CREDIT_LIMIT"] > 0.6:
            name = "Chi tiêu cao"
        elif bal < 0.25 and buy < 0.5 and cash < 0.6:
            name = "Ít hoạt động"
        elif inst_share > 0.6 and lv["PURCHASES_FREQUENCY"] > 0.5:
            name = "Mua trả góp thường xuyên"
        elif oneoff_share > 0.6:
            name = "Mua sắm một lần"
        else:
            name = f"Cụm {int(c)}"
        base, k = name, 2
        while name in names.values():
            name = f"{base} ({k})"
            k += 1
        names[int(c)] = name
    return names


# ---------------------------------------------------------------------------
# 2. Bộ máy dự đoán: đọc mô hình, tính sẵn mọi số liệu (chạy một lần, có cache)
# ---------------------------------------------------------------------------
class ModelError(Exception):
    pass


def need(path, step):
    if not Path(path).exists():
        raise ModelError(f"Thiếu {Path(path).relative_to(ROOT)}. Hãy chạy trước: python {step}")


class Engine:
    def __init__(self):
        need(config.PREPROCESSOR_PATH, "src/prepare_data.py")
        need(config.KMEANS_MODEL, "src/k_mean/train.py")
        need(config.GMM_MODEL, "src/gmm/train.py")
        cmp_path = config.COMPARISON_RESULTS / "model_comparison.csv"
        need(cmp_path, "src/compare_models.py")

        self.prep = prep = joblib.load(config.PREPROCESSOR_PATH)
        self.km = km = joblib.load(config.KMEANS_MODEL)
        self.gm = gm = joblib.load(config.GMM_MODEL)
        self.feats = feats = prep["features"]
        self.K = K = km.n_clusters
        if gm.n_components != K:
            raise ModelError("K-Means và GMM phải cùng số cụm để hiển thị trên web.")

        raw = pd.read_csv(config.DATA_PATH).set_index("CUST_ID")
        self.n = len(raw)
        p_all = transform(raw, prep)[1].to_numpy()
        km_labels, gm_labels = km.predict(p_all), gm.predict(p_all)

        # Biến nhập trên web: chọn bằng src/select_web_features.py (SFS + KNN phân tầng).
        if not WEB_JSON.exists():
            from src.select_web_features import main as select_web_features
            select_web_features()
        web = json.loads(WEB_JSON.read_text(encoding="utf-8"))
        self.web_feats = web_feats = [f for f in feats if f in web["features"]]
        self.web_idx = [feats.index(f) for f in web_feats]
        train_ids, _ = train_test_split(raw.index.to_numpy(), test_size=config.TEST_SIZE,
                                        random_state=config.RANDOM_STATE)
        self.s_train = transform(raw.loc[train_ids], prep)[0].to_numpy()
        self.z_train = zero_mask(raw.loc[train_ids], feats)
        self.zero_cols = [feats.index(f) for f in web.get("zero_features", [])]
        self.rules, self.zero_scaled = zero_rules(feats, prep)
        p_web = prep["pca"].transform(self._impute(transform(raw, prep)[0].to_numpy(),
                                                   zero_mask(raw, feats)))
        km_web = km.predict(p_web)

        # Kiểm tra dữ liệu nhập bất thường.
        self.range = raw.loc[train_ids, feats].agg(["min", "max"])
        train_pos = raw.index.get_indexer(train_ids)
        self.ll_q01 = float(np.quantile(gm.score_samples(p_all[train_pos]), 0.01))

        # Tên phân khúc theo cụm K-Means; gán cụm GMM vào phân khúc bằng Hungarian.
        cluster_names = name_clusters(raw, km_labels)
        ct = pd.crosstab(gm_labels, km_labels).reindex(index=range(K), columns=range(K),
                                                       fill_value=0).values
        r, c = linear_sum_assignment(-ct)
        self.gmap = {int(g): int(k) for g, k in zip(r, c)}
        spare = iter(SPARE_COLORS)
        self.segments = []
        for k in range(K):
            name = cluster_names[k]
            short, color, tcolor, desc = SEGMENTS.get(
                name.split(" (")[0], (name, None, "gray", "Phân khúc do mô hình tìm ra."))
            self.segments.append({"name": name, "short": short, "color": color or next(spare),
                                  "tcolor": tcolor, "desc": desc})

        # Ô nhập: kiểu, giới hạn, bước.
        q99 = raw[feats].quantile(0.99)
        self.inputs = []
        for f in web_feats:
            if f.endswith("_FREQUENCY") or f == "PRC_FULL_PAYMENT":
                kind, mn, mx, stp = "ratio", 0.0, 1.0, 0.01
            elif f.endswith("_TRX") or f == "TENURE":
                kind, mn, stp = "count", int(raw[f].min()) if f == "TENURE" else 0, 1
                mx = int(raw[f].max()) if f == "TENURE" else int(round(q99[f]))
            else:
                kind, mn, mx = "money", 0.0, float(round(q99[f]))
                stp = float(max(1, round(mx / 300)))
            self.inputs.append({"name": f, "label": LABELS.get(f, f), "kind": kind,
                                "min": mn, "max": mx, "step": stp})

        # Mẫu cho mỗi phân khúc: trung vị 7 biến nhập của khách hàng thật được
        # K-Means, GMM và trang web (7 biến) cùng xếp vào phân khúc đó.
        gm_seg = np.array([self.gmap[int(g)] for g in gm_labels])
        agree = (km_labels == gm_seg) & (km_web == km_labels)
        self.presets = []
        for k in range(K):
            med = raw.loc[agree & (km_labels == k), web_feats].median()
            self.presets.append({inp["name"]: (int(round(med[inp["name"]])) if inp["kind"] == "count"
                                               else round(float(med[inp["name"]]), 2))
                                 for inp in self.inputs})

        self.sizes = np.bincount(km_labels, minlength=K)
        self.medians = raw.assign(_c=km_labels).groupby("_c")[feats].median()
        rng = np.random.default_rng(config.RANDOM_STATE)
        pick = rng.choice(len(p_all), size=min(N_POINTS, len(p_all)), replace=False)
        self.points = pd.DataFrame({"PC1": p_all[pick, 0], "PC2": p_all[pick, 1],
                                    "Phân khúc": [self.segments[int(k)]["short"] for k in km_labels[pick]]})
        self.ev = prep["pca"].explained_variance_ratio_[:2]
        self.n_pc = int(prep["pca"].n_components_)
        cmp_ = pd.read_csv(cmp_path, encoding="utf-8-sig").set_index("Model")
        self.metrics = {m: {"sil": float(cmp_.loc[m, "Silhouette"]),
                            "db": float(cmp_.loc[m, "Davies_Bouldin"]),
                            "ch": float(cmp_.loc[m, "Calinski_Harabasz"]),
                            "ari": float(cmp_.loc[m, "Stability_ARI_Mean"])}
                        for m in ("K-Means", "GMM")}
        self.agree_ari = float(cmp_.loc["K-Means", "Agreement_ARI"])

    def _impute(self, S, Z):
        return impute(S, self.s_train, self.web_idx, N_NEIGHBORS, False, Z, self.z_train,
                      self.zero_cols, self.rules, self.zero_scaled)

    def contradictions(self, v):
        """Các tổ hợp nhập tự mâu thuẫn (gần như không có khách hàng thật nào như vậy)."""
        g = lambda f: float(v[f]) if f in v and f in self.web_feats else None
        trx, one = g("PURCHASES_TRX"), g("ONEOFF_PURCHASES_FREQUENCY")
        inst, bal, bf = g("PURCHASES_INSTALLMENTS_FREQUENCY"), g("BALANCE"), g("BALANCE_FREQUENCY")
        out = []
        if trx == 0 and ((one or 0) > 0 or (inst or 0) > 0):
            out.append("Số giao dịch mua = 0 nhưng tần suất mua một lần/trả góp > 0")
        if trx is not None and trx > 0 and one == 0 and inst == 0:
            out.append("Có giao dịch mua nhưng tần suất mua một lần và trả góp đều = 0")
        if bal is not None and bf is not None and bal > 1000 and bf < 0.2:
            out.append("Số dư lớn nhưng tần suất cập nhật số dư gần 0")
        return out

    def predict(self, values):
        """Dự đoán phân khúc cho một khách hàng bằng đúng pipeline đã huấn luyện."""
        row = pd.DataFrame([{f: float(values[f]) if f in self.web_feats and f in values else np.nan
                             for f in self.feats}])
        S = transform(row, self.prep)[0].to_numpy()
        p = self.prep["pca"].transform(self._impute(S, zero_mask(row, self.feats)))
        k = int(self.km.predict(p)[0])
        seg_prob = [0.0] * self.K
        for g, v in enumerate(self.gm.predict_proba(p)[0]):
            seg_prob[self.gmap[g]] += float(v)
        gk = int(np.argmax(seg_prob))
        warn = [f"Dữ liệu tự mâu thuẫn (không có khách hàng thật như vậy): {c}"
                for c in self.contradictions(values)]
        out = [LABELS.get(f, f) for f in self.web_feats if f in values and not
               (self.range.loc["min", f] <= float(values[f]) <= self.range.loc["max", f])]
        if out:
            warn.append("Ngoài phạm vi dữ liệu huấn luyện (đã cắt về mức 1%–99%): " + ", ".join(out))
        if float(self.gm.score_samples(p)[0]) < self.ll_q01:
            warn.append("Tổ hợp thông tin rất hiếm: ít hơn 1% khách hàng thật có hồ sơ như vậy, "
                        "kết quả chỉ mang tính tham khảo")
        return {"k": k, "gk": gk, "gc": seg_prob[gk], "g": seg_prob,
                "p": (float(p[0, 0]), float(p[0, 1])), "warn": warn}


_ENGINE = None


def get_engine():
    """Nạp mô hình một lần cho mỗi tiến trình (Vercel giữ lại giữa các lần gọi)."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = Engine()
    return _ENGINE


# ---------------------------------------------------------------------------
# 3. Hỏi đáp Gemini (khóa API chỉ nằm ở máy chủ)
# ---------------------------------------------------------------------------
SYSTEM = (
    "Bạn là trợ lý phân tích phân khúc khách hàng thẻ tín dụng. Trả lời bằng tiếng Việt, "
    "ngắn gọn, rõ ràng, dùng gạch đầu dòng khi cần. Chỉ dựa trên NGỮ CẢNH được cung cấp "
    "(khách hàng đang nhập, kết quả K-Means/GMM, đặc điểm các phân khúc, chất lượng mô hình). "
    "Không bịa số liệu; nếu ngữ cảnh không đủ thì nói rõ. Có thể gợi ý hướng chăm sóc/quản trị rủi ro "
    "nhưng nêu đó là gợi ý, không phải kết luận chắc chắn."
)


def load_key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("GEMINI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"\'')
    return key


def ask_gemini(key, question, context, history):
    contents = [{"role": "model" if m["role"] == "assistant" else "user",
                 "parts": [{"text": str(m["text"])[:2000]}]} for m in history[-8:]]
    contents.append({"role": "user", "parts": [{"text": question[:2000]}]})
    body = {
        "system_instruction": {"parts": [{"text": SYSTEM + "\n\nNGỮ CẢNH:\n" + context[:8000]}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 800},
    }
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.load(r)
    return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])


def fmt(v, d=2):
    """Định dạng số kiểu Việt Nam: 1.234,56"""
    s = f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s.rstrip("0").rstrip(",") if "," in s else s


def context_text(E, x, r):
    seg = E.segments
    lines = ["Khách hàng đang nhập:"] + [f"- {i['label']}: {x[i['name']]}" for i in E.inputs]
    lines += ["", f"K-Means xếp: {seg[r['k']]['name']} ({seg[r['k']]['desc']})",
              f"GMM ({E.gm.covariance_type}) xếp: {seg[r['gk']]['name']} với độ chắc chắn "
              f"{fmt(r['gc'] * 100)}%; xác suất từng phân khúc: "
              + ", ".join(f"{s['short']} {fmt(v * 100)}%" for s, v in zip(seg, r["g"])),
              "Hai mô hình " + ("đồng thuận." if r["k"] == r["gk"] else "khác nhau (khách gần ranh giới)."),
              "", "Các phân khúc K-Means (tỷ lệ khách; trung vị chi tiêu/ứng tiền mặt/hạn mức/trả đủ):"]
    for i, s in enumerate(seg):
        d = E.medians.loc[i]
        lines.append(f"- {s['name']}: {fmt(E.sizes[i] / E.n * 100)}%; {s['desc']} Trung vị: "
                     f"{fmt(d.PURCHASES)}/{fmt(d.CASH_ADVANCE)}/{fmt(d.CREDIT_LIMIT)}/"
                     f"{fmt(d.PRC_FULL_PAYMENT * 100)}%")
    m = E.metrics
    lines.append(f"\nChất lượng mô hình (test): K-Means Silhouette {m['K-Means']['sil']:.3f}, "
                 f"GMM {m['GMM']['sil']:.3f}; ARI đồng thuận {E.agree_ari:.3f}.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Máy chủ web (Flask): trang chính + 2 API
# ---------------------------------------------------------------------------
PAGE = ROOT / "index.html"
STYLE = ROOT / "style.css"
PORT = int(os.environ.get("PORT", 8000))


def page_data(E):
    """Mọi số liệu cố định mà giao diện cần, gửi kèm trang một lần."""
    m = E.metrics
    segs = []
    for i, s in enumerate(E.segments):
        d = E.medians.loc[i]
        segs.append({**s, "share": fmt(E.sizes[i] / E.n * 100),
                     "median": f"Trung vị: chi tiêu {fmt(d.PURCHASES)} · ứng tiền {fmt(d.CASH_ADVANCE)} · "
                               f"hạn mức {fmt(d.CREDIT_LIMIT)} · trả đủ {fmt(d.PRC_FULL_PAYMENT * 100, 0)}%"})
    groups = [{"title": t, "inputs": [i for i in E.inputs if i["kind"] == k]} for t, k in GROUPS]
    return {
        "kpis": [[fmt(E.n, 0), "khách hàng được phân khúc"], [str(E.K), "phân khúc hành vi"],
                 [f"{m['K-Means']['sil']:.3f}", "Silhouette K-Means"],
                 [f"{fmt(E.agree_ari * 100, 1)}%", "đồng thuận K-Means–GMM (ARI)"]],
        "groups": [g for g in groups if g["inputs"]],
        "presets": E.presets, "segments": segs, "cov": E.gm.covariance_type,
        "segTitle": f"{NUMBER_WORDS.get(E.K, E.K)} phân khúc (K-Means)",
        "points": [[round(float(a), 3), round(float(b), 3), int(E.segments.index(
            next(s for s in E.segments if s["short"] == c)))]
                   for a, b, c in E.points.itertuples(index=False)],
        "nPoints": len(E.points),
        "axis": [f"PC1 ({fmt(E.ev[0] * 100)}% phương sai)", f"PC2 ({fmt(E.ev[1] * 100)}%)"],
        "metrics": [["K-Means", f"{m['K-Means']['sil']:.3f}", f"{m['K-Means']['db']:.3f}",
                     fmt(m["K-Means"]["ch"]), f"{m['K-Means']['ari']:.3f}"],
                    [f"GMM ({E.gm.covariance_type})", f"{m['GMM']['sil']:.3f}", f"{m['GMM']['db']:.3f}",
                     fmt(m["GMM"]["ch"]), f"{m['GMM']['ari']:.3f}"],
                    ["Đồng thuận K-Means–GMM (ARI)", "", "", "", f"{E.agree_ari:.3f}"]],
        "metricsNote": f"Silhouette khoảng {fmt(round(m['K-Means']['sil'], 2))} cho thấy các cụm nằm trên "
                       "một phổ hành vi liên tục, không tách biệt hoàn toàn; khách hàng gần ranh giới "
                       "có thể được hai mô hình xếp khác nhau.",
    }


def read_values(E, payload):
    """Lấy 7 giá trị nhập từ yêu cầu; thiếu hoặc sai kiểu thì dùng mẫu thứ nhất."""
    vals = payload.get("values", payload) if isinstance(payload, dict) else {}
    out = {}
    for inp in E.inputs:
        try:
            v = max(0.0, float(vals.get(inp["name"])))
        except (TypeError, ValueError):
            v = float(E.presets[0][inp["name"]])
        out[inp["name"]] = min(v, 1.0) if inp["kind"] == "ratio" else v
    return out


def predict_json(E, x):
    r = E.predict(x)
    seg = E.segments
    r["agree"] = ("Hai mô hình đồng thuận" if r["k"] == r["gk"] else
                  "Hai mô hình khác nhau: khách hàng nằm gần ranh giới giữa hai phân khúc")
    r["gcText"] = fmt(r["gc"] * 100)
    r["gText"] = [fmt(v * 100) for v in r["g"]]
    r["status"] = f"Đang xét: {seg[r['k']]['name']} (K-Means) · GMM {r['gcText']}%"
    return r


app = Flask(__name__)


@app.get("/")
def index():
    try:
        E = get_engine()
    except ModelError as e:
        return Response(f"<h3>{e}</h3>", status=500, mimetype="text/html")
    html = PAGE.read_text(encoding="utf-8").replace(
        "__DATA__", json.dumps(page_data(E), ensure_ascii=False).replace("</", "<\\/"))
    return Response(html, mimetype="text/html")


@app.get("/style.css")
def style():
    return Response(STYLE.read_text(encoding="utf-8"), mimetype="text/css")


@app.post("/api/predict")
def api_predict():
    E = get_engine()
    return jsonify(predict_json(E, read_values(E, request.get_json(silent=True) or {})))


@app.post("/api/chat")
def api_chat():
    E = get_engine()
    data = request.get_json(silent=True) or {}
    key = load_key()
    if not key:
        return jsonify(error="Chưa có GEMINI_API_KEY (file .env, hoặc Environment Variables trên Vercel)."), 500
    x = read_values(E, data)
    try:
        answer = ask_gemini(key, str(data.get("question", "")), context_text(E, x, E.predict(x)),
                            data.get("history", []))
        return jsonify(answer=answer)
    except urllib.error.HTTPError as e:
        return jsonify(error=f"Gemini trả lỗi {e.code}: {e.read().decode('utf-8', 'ignore')[:300]}"), 502
    except Exception as e:  # noqa: BLE001
        return jsonify(error=f"Lỗi: {e}"), 500


if __name__ == "__main__":
    import webbrowser
    get_engine()                                    # nạp mô hình trước khi mở trang
    print(f"Mở trình duyệt tại http://localhost:{PORT}  (Ctrl+C để dừng)")
    webbrowser.open(f"http://localhost:{PORT}")
    app.run(host="0.0.0.0", port=PORT, debug=False)
