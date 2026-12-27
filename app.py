"""Trang web phân khúc khách hàng thẻ tín dụng, chạy bằng Python.

Thay cho index.html + build_web.py + server.py cũ: trang đọc trực tiếp
mô hình đã huấn luyện trong models/ (preprocessor, K-Means, GMM), nên luôn
khớp với kết quả hiện tại (số cụm K, dạng hiệp phương sai GMM, tập biến).
Chỉ dùng thư viện chuẩn của Python và các thư viện có sẵn trong requirements.txt.

Cách dùng:
    1. Chạy pipeline (xem README) để có models/ và results/comparison/.
    2. python src/select_web_features.py  (chọn biến nhập; app.py tự chạy nếu thiếu)
    3. (Tùy chọn, cho khung hỏi đáp) tạo file .env:  GEMINI_API_KEY=khoa_cua_ban
    4. python app.py
    5. Mở http://localhost:8000 (trang tự mở trong trình duyệt)
"""
import json
import os
import sys
import threading
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("CS_VERBOSE", "0")       # tắt in dữ liệu trung gian
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import train_test_split

from src import config
from src.preprocessing import transform
from src.select_web_features import OUT_JSON as WEB_JSON, N_NEIGHBORS, impute, zero_mask, zero_rules

PORT = int(os.environ.get("PORT", 8000))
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
    ("Tần suất và tỷ lệ (0–1)", "ratio"),
    ("Số giao dịch", "count"),
]

# tên phân khúc -> (nhãn ngắn, màu, mô tả)
SEGMENTS = {
    "Ít hoạt động": ("Ít hoạt động", "#8a94a6",
                     "Số dư và chi tiêu thấp, gần như không ứng tiền mặt; thẻ ít được dùng."),
    "Mua sắm một lần": ("Mua một lần", "#2f7cf6",
                        "Chủ yếu mua một lần (không trả góp), tần suất mua thấp, ít ứng tiền mặt."),
    "Mua trả góp thường xuyên": ("Trả góp", "#2bb673",
                                 "Mua sắm rất thường xuyên, phần lớn qua trả góp; số dư thấp, ít ứng tiền."),
    "Chi tiêu cao": ("Chi tiêu cao", "#7a4dff",
                     "Chi tiêu lớn, mua thường xuyên cả một lần lẫn trả góp; hạn mức cao."),
    "Mua sắm và ứng tiền cao": ("Mua & ứng tiền", "#e8890c",
                                "Vừa mua sắm vừa ứng tiền mặt nhiều; số dư và hạn mức lớn."),
    "Chủ yếu ứng tiền mặt": ("Ứng tiền mặt", "#e5484d",
                             "Gần như không mua sắm; dùng thẻ chủ yếu để ứng tiền mặt và giữ dư nợ."),
}
SPARE_COLORS = ["#0ea5b7", "#c2410c", "#a16207", "#be185d", "#4d7c0f", "#475569"]
NUMBER_WORDS = {2: "Hai", 3: "Ba", 4: "Bốn", 5: "Năm", 6: "Sáu", 7: "Bảy",
                8: "Tám", 9: "Chín", 10: "Mười"}


def name_clusters(raw, labels):
    """Trả về {cluster id: tên phân khúc}.

    raw: DataFrame biến gốc (đơn vị gốc); labels: nhãn cụm của từng khách hàng.
    """
    df = raw.copy()
    df["_c"] = np.asarray(labels)
    names = {}
    for c, g in df.groupby("_c"):
        med, mean = g.median(numeric_only=True), g.mean(numeric_only=True)
        lv = {col: float((raw[col] <= med[col]).mean()) for col in ["BALANCE", "PURCHASES", "CASH_ADVANCE", "CREDIT_LIMIT", "PURCHASES_FREQUENCY"]}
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
# 2. Đọc mô hình, tính sẵn mọi số liệu cho trang
# ---------------------------------------------------------------------------
def need(path, step):
    if not Path(path).exists():
        raise SystemExit(f"Thiếu {Path(path).relative_to(ROOT)}. Hãy chạy trước: python {step}")


need(config.PREPROCESSOR_PATH, "src/prepare_data.py")
need(config.KMEANS_MODEL, "src/k_mean/train.py")
need(config.GMM_MODEL, "src/gmm/train.py")
CMP_PATH = config.COMPARISON_RESULTS / "model_comparison.csv"
need(CMP_PATH, "src/compare_models.py")

PREP = joblib.load(config.PREPROCESSOR_PATH)
KM = joblib.load(config.KMEANS_MODEL)
GM = joblib.load(config.GMM_MODEL)
FEATS = PREP["features"]
K = KM.n_clusters
if GM.n_components != K:
    raise SystemExit("K-Means và GMM phải cùng số cụm để hiển thị trên web.")

RAW = pd.read_csv(config.DATA_PATH).set_index("CUST_ID")
_, P_ALL = transform(RAW, PREP)
P_ALL = P_ALL.to_numpy()
KM_LABELS = KM.predict(P_ALL)
GM_LABELS = GM.predict(P_ALL)

# Biến hiển thị trên web: chọn bằng src/select_web_features.py (SFS + KNN imputation).
if not WEB_JSON.exists():
    print("Chưa có web_features.json - đang chạy src/select_web_features.py ...")
    from src.select_web_features import main as select_web_features
    select_web_features()
WEB = json.loads(WEB_JSON.read_text(encoding="utf-8"))
WEB_FEATS = [f for f in FEATS if f in WEB["features"]]
WEB_IDX = [FEATS.index(f) for f in WEB_FEATS]
TRAIN_IDS, _ = train_test_split(RAW.index, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE)
S_TRAIN = transform(RAW.loc[TRAIN_IDS], PREP)[0].to_numpy()
S_ALL = transform(RAW, PREP)[0].to_numpy()
Z_TRAIN = zero_mask(RAW.loc[TRAIN_IDS], FEATS)
ZERO_COLS = [FEATS.index(f) for f in WEB.get("zero_features", [])]
RULES, ZERO_SCALED = zero_rules(FEATS, PREP)
P_WEB = PREP["pca"].transform(impute(S_ALL, S_TRAIN, WEB_IDX, N_NEIGHBORS, False,
                                     zero_mask(RAW, FEATS), Z_TRAIN, ZERO_COLS, RULES, ZERO_SCALED))
KM_WEB = KM.predict(P_WEB)

# Kiểm tra dữ liệu nhập bất thường:
#  - giá trị nằm ngoài khoảng [nhỏ nhất, lớn nhất] của tập train;
#  - tổ hợp hiếm: log-likelihood GMM thấp hơn phân vị 1% của khách hàng tập train.
RANGE = RAW.loc[TRAIN_IDS, FEATS].agg(["min", "max"])

# Các tổ hợp nhập tự mâu thuẫn (gần như không có khách hàng thật nào như vậy).
def contradictions(v):
    out = []
    g = lambda f: float(v[f]) if f in v and f in WEB_FEATS else None
    trx, one, inst = g("PURCHASES_TRX"), g("ONEOFF_PURCHASES_FREQUENCY"), g("PURCHASES_INSTALLMENTS_FREQUENCY")
    bal, bf = g("BALANCE"), g("BALANCE_FREQUENCY")
    if trx == 0 and ((one or 0) > 0 or (inst or 0) > 0):
        out.append("Số giao dịch mua = 0 nhưng tần suất mua một lần/trả góp > 0")
    if trx is not None and trx > 0 and one == 0 and inst == 0:
        out.append("Có giao dịch mua nhưng tần suất mua một lần và trả góp đều = 0")
    if bal is not None and bf is not None and bal > 1000 and bf < 0.2:
        out.append("Số dư lớn nhưng tần suất cập nhật số dư gần 0")
    return out
TRAIN_POS = RAW.index.get_indexer(TRAIN_IDS)
LL_Q01 = float(np.quantile(GM.score_samples(P_ALL[TRAIN_POS]), 0.01))

# Tên phân khúc theo cụm K-Means; gán cụm GMM vào phân khúc bằng Hungarian.
CLUSTER_NAMES = name_clusters(RAW, KM_LABELS)
ct = pd.crosstab(GM_LABELS, KM_LABELS).reindex(index=range(K), columns=range(K), fill_value=0).values
r, c = linear_sum_assignment(-ct)
GMAP = {int(g): int(k) for g, k in zip(r, c)}          # cụm GMM -> cụm K-Means

seg_info, spare = [], iter(SPARE_COLORS)
for k in range(K):
    name = CLUSTER_NAMES[k]
    short, color, desc = SEGMENTS.get(name.split(" (")[0], (name, None, "Phân khúc do mô hình tìm ra."))
    seg_info.append({"name": name, "short": short, "color": color or next(spare), "desc": desc})

# Ô nhập: kiểu, giới hạn thanh trượt, giá trị mẫu.
q99 = RAW[FEATS].quantile(0.99)
inputs = []
for f in WEB_FEATS:
    if f.endswith("_FREQUENCY") or f == "PRC_FULL_PAYMENT":
        kind, mn, mx, st = "ratio", 0, 1, 0.01
    elif f.endswith("_TRX") or f == "TENURE":
        kind = "count"
        mn = int(RAW[f].min()) if f == "TENURE" else 0
        mx, st = int(RAW[f].max()) if f == "TENURE" else int(round(q99[f])), 1
    else:
        kind, mn, mx = "money", 0, float(round(q99[f]))
        st = max(1, round(mx / 300))
    inputs.append({"name": f, "label": LABELS.get(f, f), "kind": kind, "min": mn, "max": mx, "step": st})

GM_SEG = np.array([GMAP[int(g)] for g in GM_LABELS])
# Khoảng thường gặp (phân vị 25%–75%) của 7 biến nhập trong từng phân khúc, tính trên
# khách hàng thật được K-Means, GMM và trang web (7 biến) cùng xếp vào phân khúc đó.
_AGREE = (KM_LABELS == GM_SEG) & (KM_WEB == KM_LABELS)
TYPICAL = {k: RAW.loc[_AGREE & (KM_LABELS == k), WEB_FEATS].quantile([0.25, 0.5, 0.75])
           for k in range(K)}

# Mẫu cho mỗi phân khúc: trung vị 7 biến nhập của khách hàng thật thuộc phân khúc đó
# (cùng nhóm khách hàng dùng để tính khoảng thường gặp ở bảng "Vì sao thuộc phân khúc này?").
presets = []
for k in range(K):
    med = TYPICAL[k].loc[0.5]
    presets.append({f: (round(float(med[f]), 2) if inp["kind"] != "count" else int(round(med[f])))
                    for f, inp in zip(WEB_FEATS, inputs)})

sizes = np.bincount(KM_LABELS, minlength=K).tolist()
medians = RAW.assign(_c=KM_LABELS).groupby("_c")[FEATS].median().round(2)
rng = np.random.default_rng(config.RANDOM_STATE)
pick = rng.choice(len(P_ALL), size=min(N_POINTS, len(P_ALL)), replace=False)
points = [[round(float(P_ALL[i, 0]), 2), round(float(P_ALL[i, 1]), 2), int(KM_LABELS[i])] for i in pick]

cmp_ = pd.read_csv(CMP_PATH, encoding="utf-8-sig").set_index("Model")


def metrics(row):
    m = cmp_.loc[row]
    return {"sil": float(m["Silhouette"]), "db": float(m["Davies_Bouldin"]),
            "ch": float(m["Calinski_Harabasz"]), "ari": float(m["Stability_ARI_Mean"])}


DATA = {
    "inputs": inputs, "groups": GROUPS, "segments": seg_info, "presets": presets,
    "sizes": sizes, "medians": {k: medians.loc[k].to_dict() for k in range(K)},
    "pts": points, "ev": PREP["pca"].explained_variance_ratio_[:2].tolist(),
    "n_pc": int(PREP["pca"].n_components_), "n_feats": len(FEATS), "K": K,
    "web": {"n": len(WEB_FEATS), "k": N_NEIGHBORS, "test": WEB["agreement_test"]},
    "cov": GM.covariance_type, "word": NUMBER_WORDS.get(K, str(K)),
    "metrics": {"kmeans": metrics("K-Means"), "gmm": metrics("GMM"),
                "agree_ari": float(cmp_.loc["K-Means", "Agreement_ARI"]), "n": int(len(RAW))},
}


def predict(values):
    """Dự đoán phân khúc cho một khách hàng bằng đúng pipeline đã huấn luyện."""
    # Biến không nhập: để trống rồi ước lượng bằng KNN theo các biến đã nhập.
    row = pd.DataFrame([{f: float(values[f]) if f in WEB_FEATS and f in values else np.nan
                         for f in FEATS}])
    S = transform(row, PREP)[0].to_numpy()
    p = PREP["pca"].transform(impute(S, S_TRAIN, WEB_IDX, N_NEIGHBORS, False,
                                     zero_mask(row, FEATS), Z_TRAIN, ZERO_COLS, RULES, ZERO_SCALED))
    k = int(KM.predict(p)[0])
    prob = GM.predict_proba(p)[0]
    seg_prob = [0.0] * K
    for g, v in enumerate(prob):
        seg_prob[GMAP[g]] += float(v)
    gk = int(np.argmax(seg_prob))
    warn = [f"Dữ liệu tự mâu thuẫn (không có khách hàng thật như vậy): {c}" for c in contradictions(values)]
    out = [LABELS.get(f, f) for f in WEB_FEATS if f in values and not
           (RANGE.loc["min", f] <= float(values[f]) <= RANGE.loc["max", f])]
    if out:
        warn.append("Ngoài phạm vi dữ liệu huấn luyện (đã cắt về mức 1%–99%): " + ", ".join(out))
    if float(GM.score_samples(p)[0]) < LL_Q01:
        warn.append("Tổ hợp thông tin rất hiếm: ít hơn 1% khách hàng thật có hồ sơ như vậy, "
                    "kết quả chỉ mang tính tham khảo")
    return {"k": k, "gk": gk, "gc": seg_prob[gk], "g": seg_prob,
            "p": [float(p[0, 0]), float(p[0, 1])], "warn": warn, "why": explain(values, k)}


def explain(values, k):
    """So từng giá trị nhập với khoảng thường gặp (25%–75%) của phân khúc K-Means dự đoán."""
    q, rows = TYPICAL[k], []
    for f in WEB_FEATS:
        v = float(values.get(f, np.nan))
        lo, med, hi = (float(q.loc[a, f]) for a in (0.25, 0.5, 0.75))
        st = "in" if lo <= v <= hi else ("hi" if v > hi else "lo")
        rows.append({"label": LABELS.get(f, f), "v": v, "lo": lo, "med": med, "hi": hi, "st": st})
    return rows


# ---------------------------------------------------------------------------
# 3. Hỏi đáp Gemini (API key chỉ nằm ở server)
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
    contents = []
    for m in history[-8:]:
        role = "model" if m.get("role") == "model" else "user"
        contents.append({"role": role, "parts": [{"text": str(m.get("text", ""))[:2000]}]})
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
    parts = data["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts)


# ---------------------------------------------------------------------------
# 4. Giao diện (giữ nguyên phông chữ, màu, hiệu ứng của index.html cũ)
# ---------------------------------------------------------------------------
PAGE = r"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Phân khúc khách hàng thẻ tín dụng</title>
<style>
:root{--bg:#f5f6f8;--card:#fff;--tx:#151a22;--mut:#5f6978;--bd:#e1e5eb;--ac:#2f5bea;box-sizing:border-box;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0f131a;--card:#171d27;--tx:#e8ebf1;--mut:#9aa4b5;--bd:#293241;--ac:#86a2ff;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#0f131a;--card:#171d27;--tx:#e8ebf1;--mut:#9aa4b5;--bd:#293241;--ac:#86a2ff;color-scheme:dark}
html{scroll-padding-top:env(safe-area-inset-top,0px)}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.w{max-width:1080px;margin:0 auto;padding:20px 16px 40px}
h1{font-size:clamp(30px,4.5vw,44px);font-weight:800;letter-spacing:-.5px;line-height:1.15;color:var(--ac);margin:0 0 8px}h2{font-size:15px;margin:0 0 12px}
.sub{color:var(--mut);margin:0 0 18px;font-size:13px}
.g{display:grid;gap:16px;grid-template-columns:1fr}
@media(min-width:860px){.g{grid-template-columns:360px 1fr}}
.c{background:var(--card);border:1px solid var(--bd);border-radius:14px;padding:16px}
.f{margin-bottom:12px}.f label{display:flex;justify-content:space-between;font-size:13px;color:var(--mut);margin-bottom:4px}
.f input[type=number]{width:104px;font:inherit;padding:3px 6px;border:1px solid var(--bd);border-radius:7px;background:var(--bg);color:var(--tx);text-align:right}
.f input[type=range]{width:100%;accent-color:var(--ac)}
.pr{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:14px}
button{font:inherit;font-size:12.5px;padding:5px 10px;border:1px solid var(--bd);border-radius:999px;background:var(--bg);color:var(--tx);cursor:pointer}
button:hover{border-color:var(--ac)}
.res{display:grid;gap:12px;grid-template-columns:1fr}
@media(min-width:620px){.res{grid-template-columns:1fr 1fr}}
.b{border-radius:12px;padding:12px 14px;border:1px solid var(--bd);border-left-width:5px}
.b small{color:var(--mut);display:block;font-size:12px}.b strong{font-size:16px;display:block;margin:2px 0}
.b p{margin:4px 0 0;font-size:13px;color:var(--mut)}
.pb{display:flex;align-items:center;gap:8px;font-size:12px;margin:3px 0}.pb span:first-child{width:108px;color:var(--mut)}
.pb i{flex:1;height:7px;border-radius:4px;background:var(--bd);overflow:hidden}.pb i b{display:block;height:100%}
.pb span:last-child{width:40px;text-align:right}
.tag{display:inline-block;font-size:12px;padding:2px 9px;border-radius:999px;margin:10px 0 0;border:1px solid var(--bd)}
.ch{overflow-x:auto}svg{width:100%;height:auto;display:block;min-width:360px}
.sg{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));margin-top:6px}
.sc{border:1px solid var(--bd);border-top-width:4px;border-radius:10px;padding:10px 12px;font-size:12.5px;color:var(--mut)}
.sc.on{outline:2px solid var(--ac)}.sc strong{display:block;color:var(--tx);font-size:14px}
.t{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:6px 8px;border-bottom:1px solid var(--bd);text-align:right}th:first-child,td:first-child{text-align:left}
.n{font-size:12.5px;color:var(--mut);margin-top:10px}
/* ===== Giao diện nâng cấp ===== */
:root{--sh:0 1px 2px rgba(16,24,40,.05),0 8px 24px rgba(16,24,40,.06)}
body{background:radial-gradient(900px 400px at 85% -100px,rgba(47,91,234,.14),transparent 70%),radial-gradient(700px 360px at 0% -80px,rgba(43,182,115,.10),transparent 70%),var(--bg);background-attachment:fixed;font-size:15.5px;-webkit-font-smoothing:antialiased}
.w{max-width:1180px;padding:32px 20px 56px}
h1{background:linear-gradient(90deg,#2f5bea,#7a4dff 60%,#e5484d);-webkit-background-clip:text;background-clip:text;color:transparent;-webkit-text-fill-color:transparent;margin-bottom:10px}
.sub{font-size:15px;max-width:900px;line-height:1.65;margin-bottom:26px}
h2{font-size:17px;font-weight:700;display:flex;align-items:center;gap:10px;margin-bottom:16px}
h2::before{content:"";width:5px;height:18px;border-radius:3px;background:linear-gradient(180deg,#2f5bea,#7a4dff)}
.g{gap:22px}
.c{border-radius:18px;padding:22px;box-shadow:var(--sh);transition:box-shadow .2s,transform .2s}
.c:hover{box-shadow:0 2px 4px rgba(16,24,40,.06),0 14px 34px rgba(16,24,40,.10)}
.f{margin-bottom:16px}.f label{font-size:13.5px;font-weight:500;align-items:center}
.f input[type=number]{border-radius:9px;padding:5px 9px;font-weight:600;transition:border-color .15s,box-shadow .15s}
.f input[type=number]:focus{outline:none;border-color:var(--ac);box-shadow:0 0 0 3px rgba(47,91,234,.18)}
.f input[type=range]{height:6px;cursor:pointer}
button{font-size:13px;padding:6px 13px;font-weight:500;transition:all .15s}
button:hover{background:var(--ac);border-color:var(--ac);color:#fff;transform:translateY(-1px);box-shadow:0 4px 10px rgba(47,91,234,.25)}
.b{border-radius:14px;padding:16px 18px;border-left-width:6px;background:var(--card);box-shadow:0 1px 2px rgba(16,24,40,.04)}
.b small{font-size:12.5px}.b strong{font-size:20px;margin:4px 0 6px}.b p{font-size:13.5px;line-height:1.5}
.pb{font-size:12.5px;margin:5px 0}.pb i{height:9px;border-radius:5px}.pb i b{border-radius:5px;transition:width .4s ease}
.tag{font-size:12.5px;padding:4px 12px;font-weight:600;background:var(--bg)}
.sg{gap:14px}
.sc{border-radius:14px;padding:14px 16px;font-size:13px;line-height:1.5;transition:transform .15s,box-shadow .15s}
.sc:hover{transform:translateY(-3px);box-shadow:var(--sh)}
.sc strong{font-size:15.5px;margin-bottom:4px}
table{font-size:14px}th{font-weight:700;color:var(--mut);font-size:12.5px;text-transform:uppercase;letter-spacing:.4px}
td,th{padding:10px 12px}tbody tr:hover td{background:rgba(47,91,234,.05)}
.n{font-size:13px;line-height:1.6}
/* ===== Hero + KPI + legend ===== */
.hero{position:relative;padding:30px 30px 26px;border-radius:24px;margin-bottom:22px;background:linear-gradient(135deg,rgba(47,91,234,.10),rgba(122,77,255,.08) 55%,rgba(229,72,77,.07));border:1px solid var(--bd);box-shadow:var(--sh);overflow:hidden}
.hero::after{content:"";position:absolute;right:-60px;top:-60px;width:220px;height:220px;border-radius:50%;background:radial-gradient(circle,rgba(122,77,255,.22),transparent 70%);pointer-events:none}
.bdg{display:inline-block;font-size:12px;font-weight:600;letter-spacing:.5px;text-transform:uppercase;color:var(--ac);background:var(--card);border:1px solid var(--bd);padding:5px 12px;border-radius:999px;margin-bottom:12px}
.thm{position:absolute;right:20px;top:18px;z-index:2;width:40px;height:40px;padding:0;font-size:18px;border-radius:50%;background:var(--card)}
.kp{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));margin-top:18px;position:relative;z-index:1}
.kp div{background:var(--card);border:1px solid var(--bd);border-radius:14px;padding:12px 16px}
.kp b{display:block;font-size:26px;font-weight:800;line-height:1.2;color:var(--ac)}
.kp span{font-size:12.5px;color:var(--mut)}
.lg{display:flex;flex-wrap:wrap;gap:6px 16px;margin-top:12px;font-size:12.5px;color:var(--mut)}
.lg i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
.b{position:relative}
/* ===== Nhóm ô nhập (17 biến) ===== */
.gh{font-size:12px;font-weight:700;letter-spacing:.4px;text-transform:uppercase;color:var(--ac);margin:18px 0 10px;padding-top:12px;border-top:1px solid var(--bd)}
.gh:first-child{margin-top:0;padding-top:0;border-top:0}
.sg{grid-template-columns:repeat(auto-fit,minmax(160px,1fr))}
/* ===== Chat Gemini ===== */
.cf{position:fixed;right:22px;bottom:22px;z-index:50;width:60px;height:60px;padding:0;font-size:26px;border-radius:50%;color:#fff;border:0;background:linear-gradient(135deg,#4285f4,#9b72cb 55%,#d96570);box-shadow:0 8px 24px rgba(66,133,244,.45)}
.cf:hover{transform:scale(1.08);background:linear-gradient(135deg,#4285f4,#9b72cb 55%,#d96570)}
.cp{position:fixed;right:22px;bottom:96px;z-index:50;width:min(400px,calc(100vw - 32px));height:min(560px,calc(100vh - 120px));display:none;flex-direction:column;background:var(--card);border:1px solid var(--bd);border-radius:20px;box-shadow:0 20px 60px rgba(16,24,40,.28);overflow:hidden}
.cp.open{display:flex}
.ch1{display:flex;align-items:center;gap:10px;padding:13px 16px;border-bottom:1px solid var(--bd);background:linear-gradient(135deg,rgba(47,91,234,.10),rgba(122,77,255,.08))}
.ch1 .av{width:34px;height:34px;border-radius:50%;display:grid;place-items:center;color:#fff;background:linear-gradient(135deg,#4285f4,#9b72cb 55%,#d96570)}
.ch1 b{font-size:15px;display:block;line-height:1.2}.ch1 small{color:var(--mut);font-size:12px}
.ch1 button{margin-left:auto;border:0;background:transparent;font-size:18px;padding:4px 8px}.ch1 button:hover{background:var(--bg);color:var(--tx);transform:none;box-shadow:none}
.cx{padding:8px 16px;font-size:12px;color:var(--mut);border-bottom:1px solid var(--bd);background:var(--bg)}
.cl{flex:1;overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:10px}
.cm{max-width:86%;padding:9px 13px;border-radius:14px;white-space:pre-wrap;font-size:14px;line-height:1.5;word-break:break-word}
.cm.u{align-self:flex-end;background:var(--ac);color:#fff;border-bottom-right-radius:4px}
.cm.a{align-self:flex-start;background:var(--bg);border:1px solid var(--bd);border-bottom-left-radius:4px}
.cm.e{align-self:flex-start;background:rgba(229,72,77,.10);border:1px solid rgba(229,72,77,.4);color:#c4343a}
.cs{display:flex;flex-wrap:wrap;gap:6px;padding:0 14px 10px}.cs button{font-size:12px;padding:4px 10px}
.cfm{display:flex;gap:8px;padding:10px 14px;border-top:1px solid var(--bd)}
.cfm input{flex:1;min-width:0;font:inherit;font-size:14px;padding:9px 13px;border:1px solid var(--bd);border-radius:999px;background:var(--bg);color:var(--tx)}
.cfm input:focus{outline:none;border-color:var(--ac);box-shadow:0 0 0 3px rgba(47,91,234,.18)}
.cfm button{background:var(--ac);color:#fff;border-color:var(--ac);font-weight:600;padding:0 16px}
.cfm button:disabled{opacity:.5;cursor:wait}
.sc.on{outline:none;box-shadow:0 0 0 2px var(--ac),var(--sh);transform:translateY(-2px)}
button:active{transform:scale(.96)}
/* ===== Cỡ chữ lớn hơn ===== */
body{font-size:17px}
@media(min-width:860px){.g{grid-template-columns:390px 1fr}}
h2{font-size:19px}.bdg{font-size:13px}
.kp b{font-size:30px}.kp span{font-size:14px}
.f label{font-size:15px}.f input[type=number]{font-size:15px;width:118px}
.gh{font-size:13px}
button{font-size:14.5px}
.b small{font-size:14px}.b strong{font-size:23px}.b p{font-size:15px}
.pb{font-size:14px}.pb span:first-child{width:112px}.pb span:last-child{width:54px}
.tag{font-size:14px}
.lg{font-size:14px}.n{font-size:14.5px}
.sc{font-size:14.5px}.sc strong{font-size:17px}
table{font-size:15.5px}th{font-size:13.5px}
.ch1 b{font-size:16px}.ch1 small,.cx{font-size:13px}.cm,.cfm input{font-size:15px}.cs button{font-size:13px}
@media(max-width:600px){.hero{padding:22px 18px}.c{padding:16px}.thm{top:12px;right:12px}}
</style></head><body><div class="w">
<div class="hero"><button id="th" class="thm" title="Đổi giao diện sáng/tối">🌙</button>
<span class="bdg">Machine Learning · K-Means &amp; GMM</span>
<h1>Phân khúc khách hàng thẻ tín dụng</h1>
<div class="kp" id="kp"></div></div>
<div class="g">
<div class="c"><h2>Thông tin khách hàng</h2>
<div class="pr" id="pr"></div><div id="inp"></div><div class="n" id="inn"></div></div>
<div style="display:grid;gap:16px;align-content:start">
<div class="c"><h2>Kết quả phân khúc</h2><div class="res" id="res"></div><div id="ag"></div></div>
<div class="c t"><h2>Vì sao thuộc phân khúc này?</h2><div id="why"></div></div>
<div class="c ch"><h2>Vị trí trên mặt phẳng PC1–PC2</h2><div id="sv"></div>
<div class="n" id="svn"></div></div>
</div></div>
<div class="c" style="margin-top:16px"><h2 id="sgt"></h2><div class="sg" id="sg"></div></div>
<div class="c t" style="margin-top:16px"><h2>Chất lượng mô hình (đo trên tập test)</h2><table id="mt"></table>
<div class="n" id="mtn"></div></div>
</div>
<script>
const M=__DATA__;
const SEG=M.segments,N=SEG.map(s=>s.name),S=SEG.map(s=>s.short),D=SEG.map(s=>s.desc),C=SEG.map(s=>s.color);
const IN=M.inputs,L=IN.map(f=>f.label);
const F=new Intl.NumberFormat("vi-VN",{maximumFractionDigits:2});
const $=id=>document.getElementById(id);
const COVN={full:"full",tied:"tied",diag:"diag",spherical:"spherical"}[M.cov]||M.cov;
let x={...M.presets[0]},CUR=null,seq=0,timer=null;
$("inn").textContent=`Chỉ nhập ${M.web.n}/${M.n_feats} biến, chọn bằng Sequential Forward Selection; ${M.n_feats-M.web.n} biến còn lại được ước lượng từ ${M.web.k} khách hàng giống nhất và có cùng kiểu hành vi (KNN phân tầng; vd. đã nhập không ứng tiền thì chỉ so với khách không ứng tiền). Kết quả trùng với mô hình nhập đủ ${M.n_feats} biến ở ${F.format(M.web.test*100)}% khách hàng tập test.`;
$("svn").textContent=`Chấm mờ là mẫu ${M.pts.length} khách hàng, màu theo cụm K-Means; vòng tròn lớn là khách hàng đang nhập.`;
$("sgt").textContent=`${M.word} phân khúc (K-Means)`;
function build(){let h="";M.groups.forEach(([t,kind])=>{const fs=IN.map((f,i)=>[f,i]).filter(([f])=>f.kind===kind);if(!fs.length)return;
h+=`<div class="gh">${t}</div>`+fs.map(([f,i])=>`<div class="f"><label>${f.label}<input type="number" id="n${i}" min="${f.min}" step="${f.step}" value="${x[f.name]}"></label><input type="range" id="r${i}" min="${f.min}" max="${f.max}" step="${f.step}" value="${x[f.name]}"></div>`).join("")});
$("inp").innerHTML=h;
IN.forEach((f,i)=>{const n=$("n"+i),r=$("r"+i);n.oninput=()=>{x[f.name]=parseFloat(n.value)||0;r.value=x[f.name];run()};r.oninput=()=>{x[f.name]=parseFloat(r.value);n.value=x[f.name];run()}});
$("pr").innerHTML="<span class='sub' style='margin:5px 4px 0 0'>Mẫu:</span>"+S.map((s,k)=>`<button data-k="${k}">${s}</button>`).join("");
$("pr").querySelectorAll("button").forEach(b=>b.onclick=()=>{x={...M.presets[+b.dataset.k]};build();run()})}
function run(){clearTimeout(timer);timer=setTimeout(predict,60)}
async function predict(){const my=++seq;let r;
try{const res=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(x)});r=await res.json();if(!res.ok)throw new Error(r.error||res.status)}
catch(e){$("res").innerHTML=`<div class="b" style="border-left-color:#e5484d"><small>Lỗi</small><strong>Không tính được</strong><p>${e.message}. Hãy chạy <b>python app.py</b> rồi mở http://localhost:8000.</p></div>`;return}
if(my!==seq)return;show(r)}
function show(r){const{k,gk,gc,g,p}=r;
$("res").innerHTML=`<div class="b" style="border-left-color:${C[k]};background:linear-gradient(135deg,${C[k]}1f,transparent 70%)"><small>K-Means</small><strong>${N[k]}</strong><p>${D[k]}</p></div>
<div class="b" style="border-left-color:${C[gk]};background:linear-gradient(135deg,${C[gk]}1f,transparent 70%)"><small>GMM (${COVN}) · độ chắc chắn ${F.format(gc*100)}%</small><strong>${N[gk]}</strong>
${g.map((v,j)=>`<div class="pb"><span>${S[j]}</span><i><b style="width:${v*100}%;background:${C[j]}"></b></i><span>${F.format(v*100)}%</span></div>`).join("")}</div>`;
$("ag").innerHTML=(gk===k?`<span class="tag">Hai mô hình đồng thuận</span>`:`<span class="tag">Hai mô hình khác nhau: khách hàng nằm gần ranh giới giữa hai phân khúc</span>`)+(r.warn||[]).map(w=>` <span class="tag" style="border-color:#e8890c;color:#b45309;background:rgba(232,137,12,.10)">⚠ ${w}</span>`).join("");
why(r.why||[],k);chart(p,k);cards(k);CUR={k,gk,gc,g};cctx()}
function why(rows,k){const n=rows.filter(x=>x.st==="in").length,ic={in:"✓ trong khoảng",hi:"↑ cao hơn",lo:"↓ thấp hơn"},cl={in:"#1f9d55",hi:"#b45309",lo:"#b45309"};
$("why").innerHTML=`<p class="n" style="margin-top:0">So giá trị bạn nhập với <b>khoảng thường gặp (25%–75%)</b> của khách hàng thật thuộc nhóm <b style="color:${C[k]}">${N[k]}</b>: <b>${n}/${rows.length}</b> thông tin nằm trong khoảng.</p>
<table><tr><th>Thông tin</th><th>Giá trị nhập</th><th>Khoảng thường gặp</th><th>Trung vị nhóm</th><th>Nhận xét</th></tr>${rows.map(x=>`<tr><td>${x.label}</td><td>${F.format(x.v)}</td><td>${F.format(x.lo)} – ${F.format(x.hi)}</td><td>${F.format(x.med)}</td><td style="color:${cl[x.st]};font-weight:600">${ic[x.st]}</td></tr>`).join("")}</table>
<div class="n">${n>=Math.ceil(rows.length*0.7)?"Hồ sơ nhập khớp với hành vi điển hình của nhóm.":"Nhiều thông tin nằm ngoài khoảng điển hình: mô hình chọn nhóm gần nhất trong không gian 5 thành phần chính, khách hàng này có thể là trường hợp biên hoặc hồ sơ không thực tế."}</div>`}
function chart(p,k){const W=520,H=330,m=28,pts=M.pts,xs=pts.map(a=>a[0]).concat(p[0]),ys=pts.map(a=>a[1]).concat(p[1]);
const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
const X=v=>m+(v-x0)/(x1-x0)*(W-2*m),Y=v=>H-m-(v-y0)/(y1-y0)*(H-2*m);
$("sv").innerHTML=`<svg viewBox="0 0 ${W} ${H}"><line x1="${m}" y1="${H-m}" x2="${W-m}" y2="${H-m}" stroke="currentColor" opacity=".25"/><line x1="${m}" y1="${m}" x2="${m}" y2="${H-m}" stroke="currentColor" opacity=".25"/>
<text x="${W/2}" y="${H-6}" font-size="13" text-anchor="middle" fill="currentColor" opacity=".6">PC1 (${F.format(M.ev[0]*100)}% phương sai)</text><text x="14" y="${H/2}" font-size="13" fill="currentColor" opacity=".6" transform="rotate(-90 14 ${H/2})" text-anchor="middle">PC2 (${F.format(M.ev[1]*100)}%)</text>
${pts.map(a=>`<circle cx="${X(a[0])}" cy="${Y(a[1])}" r="3" fill="${C[a[2]]}" opacity=".5"/>`).join("")}
<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="9" fill="${C[k]}" stroke="#fff" stroke-width="2.5"/><circle cx="${X(p[0])}" cy="${Y(p[1])}" r="13" fill="none" stroke="${C[k]}" stroke-width="1.5"/></svg>`}
function cards(k){$("sg").innerHTML=N.map((n,i)=>{const d=M.medians[i];return `<div class="sc${i===k?" on":""}" style="border-top-color:${C[i]}"><strong>${n}</strong>${F.format(M.sizes[i]/M.metrics.n*100)}% khách hàng<br>${D[i]}<br>Trung vị: chi tiêu ${F.format(d.PURCHASES)} · ứng tiền ${F.format(d.CASH_ADVANCE)} · hạn mức ${F.format(d.CREDIT_LIMIT)} · trả đủ ${F.format(d.PRC_FULL_PAYMENT*100)}%</div>`}).join("")}
const q=M.metrics;$("mt").innerHTML="<tr><th>Mô hình</th><th>Silhouette</th><th>Davies–Bouldin</th><th>Calinski–Harabasz</th><th>Độ ổn định (ARI)</th></tr>"+
[["K-Means",q.kmeans],[`GMM (${COVN})`,q.gmm]].map(([n,m])=>`<tr><td>${n}</td><td>${m.sil.toFixed(3)}</td><td>${m.db.toFixed(3)}</td><td>${F.format(m.ch)}</td><td>${m.ari.toFixed(3)}</td></tr>`).join("")+
`<tr><td>Đồng thuận K-Means–GMM (ARI)</td><td colspan="4">${q.agree_ari.toFixed(3)}</td></tr>`;
$("mtn").textContent=`Silhouette khoảng ${F.format(Math.round(q.kmeans.sil*100)/100)} cho thấy các cụm nằm trên một phổ hành vi liên tục, không tách biệt hoàn toàn; khách hàng gần ranh giới có thể được hai mô hình xếp khác nhau.`;
$("kp").innerHTML=[[F.format(q.n),"khách hàng được phân khúc"],[N.length,"phân khúc hành vi"],[q.kmeans.sil.toFixed(3),"Silhouette K-Means"],[F.format(q.agree_ari*100)+"%","đồng thuận K-Means–GMM (ARI)"]].map(([v,t])=>`<div><b>${v}</b><span>${t}</span></div>`).join("");
$("sv").insertAdjacentHTML("afterend",`<div class="lg">${S.map((s,i)=>`<span><i style="background:${C[i]}"></i>${s}</span>`).join("")}</div>`);
const root=document.documentElement,th=$("th"),dk=()=>root.dataset.theme==="dark"||(!root.dataset.theme&&matchMedia("(prefers-color-scheme:dark)").matches);
const sync=()=>th.textContent=dk()?"☀️":"🌙";sync();
th.onclick=()=>{root.dataset.theme=dk()?"light":"dark";sync()};
const chatHTML=`<button class="cf" id="cf" title="Hỏi đáp với Gemini">✦</button>
<div class="cp" id="cp"><div class="ch1"><div class="av">✦</div><div><b>Trợ lý Gemini</b><small>Hỏi đáp về khách hàng &amp; phân khúc</small></div><button id="cc" title="Đóng">✕</button></div>
<div class="cx" id="cx"></div><div class="cl" id="cl"></div><div class="cs" id="cs"></div>
<form class="cfm" id="cfm"><input id="cq" placeholder="Hỏi về khách hàng này..." autocomplete="off"><button id="cb">Gửi</button></form></div>`;
document.body.insertAdjacentHTML("beforeend",chatHTML);
const cmsgs=[];
function ctxText(){if(!CUR)return"";const{k,gk,gc,g}=CUR;
return `Khách hàng đang nhập:\n${IN.map(f=>`- ${f.label}: ${x[f.name]}`).join("\n")}\n\nK-Means xếp: ${N[k]} (${D[k]})\nGMM (${COVN}) xếp: ${N[gk]} với độ chắc chắn ${F.format(gc*100)}%; xác suất từng phân khúc: ${g.map((v,j)=>`${S[j]} ${F.format(v*100)}%`).join(", ")}\nHai mô hình ${gk===k?"đồng thuận":"khác nhau (khách gần ranh giới)"}.\n\nCác phân khúc K-Means (tỷ lệ khách; trung vị chi tiêu/ứng tiền mặt/hạn mức/trả đủ):\n${N.map((n,i)=>{const d=M.medians[i];return `- ${n}: ${F.format(M.sizes[i]/M.metrics.n*100)}%; ${D[i]} Trung vị: ${F.format(d.PURCHASES)}/${F.format(d.CASH_ADVANCE)}/${F.format(d.CREDIT_LIMIT)}/${F.format(d.PRC_FULL_PAYMENT*100)}%`}).join("\n")}\n\nChất lượng mô hình (test): K-Means Silhouette ${q.kmeans.sil.toFixed(3)}, GMM ${q.gmm.sil.toFixed(3)}; ARI đồng thuận ${q.agree_ari.toFixed(3)}. Silhouette thấp nghĩa là các cụm nằm trên phổ hành vi liên tục.`}
function cadd(t,c){const d=document.createElement("div");d.className="cm "+c;d.textContent=t;$("cl").appendChild(d);$("cl").scrollTop=1e9;return d}
function cctx(){$("cx").textContent=CUR?`Đang xét: ${N[CUR.k]} (K-Means) · GMM ${F.format(CUR.gc*100)}%`:""}
async function cask(t){t=t.trim();if(!t)return;cadd(t,"u");$("cb").disabled=true;const w=cadd("Đang trả lời…","a");
try{const r=await fetch("/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({question:t,context:ctxText(),history:cmsgs})});
const j=await r.json();if(!r.ok)throw new Error(j.error||r.status);w.textContent=j.answer;cmsgs.push({role:"user",text:t},{role:"model",text:j.answer})}
catch(e){w.className="cm e";w.textContent="Lỗi: "+e.message}
$("cb").disabled=false;$("cl").scrollTop=1e9}
$("cf").onclick=()=>{$("cp").classList.toggle("open");cctx();if($("cp").classList.contains("open"))$("cq").focus()};
$("cc").onclick=()=>$("cp").classList.remove("open");
$("cfm").onsubmit=e=>{e.preventDefault();const v=$("cq").value;$("cq").value="";cask(v)};
["Vì sao khách này thuộc nhóm này?","Nên chăm sóc nhóm này thế nào?","Khách này có rủi ro không?"].forEach(s=>{const b=document.createElement("button");b.type="button";b.textContent=s;b.onclick=()=>cask(s);$("cs").appendChild(b)});
cadd("Xin chào! Mình giải thích được vì sao khách hàng đang nhập thuộc phân khúc này và gợi ý cách chăm sóc. Bạn muốn hỏi gì?","a");
build();predict();
</script></body></html>"""
HTML = PAGE.replace("__DATA__", json.dumps(DATA, ensure_ascii=False)).encode("utf-8")


# ---------------------------------------------------------------------------
# 5. Máy chủ web
# ---------------------------------------------------------------------------
def api(path, payload):
    """Xử lý /api/predict và /api/chat; trả về (mã HTTP, dict). Dùng chung cho máy chủ
    chạy trên máy (Handler) và bản triển khai Vercel (Flask, biến app)."""
    try:
        if path == "/api/predict":
            return 200, predict(payload)
        if path == "/api/chat":
            key = load_key()
            if not key:
                return 500, {"error": "Chưa có GEMINI_API_KEY (file .env hoặc biến môi trường trên Vercel)."}
            answer = ask_gemini(key, payload.get("question", ""), payload.get("context", ""),
                                payload.get("history", []))
            return 200, {"answer": answer}
        return 404, {"error": "Không có đường dẫn này."}
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")[:300]
        return 502, {"error": f"Gemini trả lỗi {e.code}: {detail}"}
    except Exception as e:  # noqa: BLE001
        return 500, {"error": f"Lỗi server: {e}"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):     # không in mỗi lần trượt thanh
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self):
        if self.path.split("?")[0] in ("/", "/index.html"):
            return self._send(200, HTML, "text/html; charset=utf-8")
        self.send_error(404)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        if n > 100_000:
            raise ValueError("Yêu cầu quá lớn.")
        return json.loads(self.rfile.read(n) or b"{}")

    def do_POST(self):
        try:
            payload = self._body()
        except Exception as e:  # noqa: BLE001
            return self._json(400, {"error": f"Dữ liệu gửi lên không hợp lệ: {e}"})
        self._json(*api(self.path, payload))


# Bản triển khai Vercel: Vercel tìm biến `app` (ứng dụng Flask) trong app.py.
# Chạy trên máy vẫn dùng `python app.py` như cũ (không cần Flask).
try:
    from flask import Flask, Response, request
except ImportError:          # máy chưa cài Flask: bỏ qua, không ảnh hưởng chạy local
    Flask = None

if Flask is not None:
    app = Flask(__name__)

    @app.get("/")
    def _index():
        return Response(HTML, mimetype="text/html; charset=utf-8")

    @app.post("/api/<name>")
    def _api(name):
        code, obj = api("/api/" + name, request.get_json(silent=True) or {})
        return Response(json.dumps(obj, ensure_ascii=False), status=code,
                        mimetype="application/json; charset=utf-8")


if __name__ == "__main__":
    # Tìm cổng trống: nếu 8000 đang bị chương trình khác (vd. server.py cũ) chiếm,
    # tự chuyển sang 8001, 8002... để không mở nhầm trang cũ.
    server = None
    for port in range(PORT, PORT + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            print(f"Cổng {port} đang bị chương trình khác dùng (có thể là server.py cũ), thử cổng khác...")
    if server is None:
        raise SystemExit("Không tìm được cổng trống. Hãy tắt các server cũ rồi chạy lại.")
    url = f"http://localhost:{port}"
    print(f"Mô hình: K={K}, GMM covariance='{GM.covariance_type}', {len(FEATS)} biến, "
          f"PCA {PREP['pca'].n_components_} thành phần")
    print("Phân khúc:", ", ".join(s["name"] for s in seg_info))
    print(f"Biến nhập trên web ({len(WEB_FEATS)}/{len(FEATS)}):", ", ".join(WEB_FEATS))
    print(f"Key Gemini: {'đã có' if load_key() else 'CHƯA CÓ (tạo file .env)'} · model: {MODEL}")
    print(f"Mở {url}  (Ctrl+C để dừng)")
    if os.environ.get("NO_BROWSER") != "1":
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng.")
