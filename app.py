"""Trang web phân khúc khách hàng thẻ tín dụng, viết hoàn toàn bằng Python (Streamlit).

Trang đọc trực tiếp mô hình đã huấn luyện trong models/ (preprocessor, K-Means, GMM),
nên luôn khớp với kết quả hiện tại (số cụm K, dạng hiệp phương sai GMM, tập biến).

Cách dùng trên máy:
    1. Chạy pipeline (xem README) để có models/ và results/comparison/.
    2. python src/select_web_features.py   (chọn 7 biến nhập; app.py tự chạy nếu thiếu)
    3. (Tùy chọn, cho khung hỏi đáp) tạo file .env:  GEMINI_API_KEY=khoa_cua_ban
    4. streamlit run app.py      (hoặc: python app.py)

Triển khai: Streamlit Community Cloud (share.streamlit.io), chọn repo và tệp app.py;
khóa Gemini đặt trong mục Secrets:  GEMINI_API_KEY = "khoa_cua_ban"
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

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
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


@st.cache_resource(show_spinner="Đang nạp mô hình…")
def get_engine():
    return Engine()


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
    if not key:
        try:
            key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        except Exception:  # noqa: BLE001 - không có secrets.toml
            key = ""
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
# 4. Giao diện Streamlit (màu, phông, bo góc lấy từ style.css và .streamlit/config.toml)
# ---------------------------------------------------------------------------
STYLE = ROOT / "style.css"


def apply_preset(E, k):
    for name, v in E.presets[k].items():
        st.session_state[name] = v


def input_widget(inp):
    """Tần suất/tỷ lệ (0–1): thanh kéo. Số tiền, số giao dịch: ô nhập số có nút − / +."""
    name, lab = inp["name"], inp["label"]
    if inp["kind"] == "ratio":
        st.slider(lab, min_value=0.0, max_value=1.0, step=0.01, key=name)
    elif inp["kind"] == "count":
        st.number_input(lab, min_value=0, step=1, key=name)
    else:
        st.number_input(lab, min_value=0.0, step=inp["step"], format="%.2f", key=name)


def card_title(text):
    st.markdown(f"#### {text}")


def scatter(E, p, k):
    seg = E.segments
    scale = alt.Scale(domain=[s["short"] for s in seg], range=[s["color"] for s in seg])
    base = alt.Chart(E.points).mark_circle(size=36, opacity=0.5).encode(
        x=alt.X("PC1", title=f"PC1 ({fmt(E.ev[0] * 100)}% phương sai)",
                axis=alt.Axis(grid=False, labelFontSize=19, titleFontSize=19)),
        y=alt.Y("PC2", title=f"PC2 ({fmt(E.ev[1] * 100)}%)",
                axis=alt.Axis(grid=False, labelFontSize=19, titleFontSize=19)),
        color=alt.Color("Phân khúc", scale=scale,
                        legend=alt.Legend(orient="bottom", title=None, symbolType="circle", columns=3,
                                          labelLimit=260, labelFontSize=19, symbolSize=180)),
        tooltip=["Phân khúc"])
    me = pd.DataFrame({"PC1": [p[0]], "PC2": [p[1]], "Phân khúc": [seg[k]["short"]],
                       "Nhãn": ["Khách hàng đang nhập"]})
    dot = alt.Chart(me).mark_point(size=360, filled=True, opacity=1, stroke="white",
                                   strokeWidth=2.5).encode(
        x="PC1", y="PC2", color=alt.Color("Phân khúc", scale=scale, legend=None),
        tooltip=["Nhãn", "Phân khúc"])
    ring = alt.Chart(me).mark_point(size=800, filled=False, color=seg[k]["color"],
                                    strokeWidth=1.5).encode(x="PC1", y="PC2")
    return (base + ring + dot).properties(height=460, background="transparent").configure_view(
        stroke=None, fill=None)


def chat_panel(E, x, r):
    with st.sidebar:
        with st.container(key="chathead"):
            st.markdown("**✦ Trợ lý Gemini**")
            st.caption("Hỏi đáp về khách hàng & phân khúc")
        st.caption(f"Đang xét: {E.segments[r['k']]['name']} (K-Means) · GMM {fmt(r['gc'] * 100)}%")
        if "chat" not in st.session_state:
            st.session_state.chat = [{"role": "assistant", "text": (
                "Xin chào! Mình giải thích được vì sao khách hàng đang nhập thuộc phân khúc này "
                "và gợi ý cách chăm sóc. Bạn muốn hỏi gì?")}]
        for m in st.session_state.chat:
            st.chat_message(m["role"], avatar=":material/auto_awesome:" if m["role"] == "assistant" else None).write(m["text"])
        question = None
        with st.container(key="suggest"):
            for s in ("Vì sao khách này thuộc nhóm này?", "Nên chăm sóc nhóm này thế nào?",
                      "Khách này có rủi ro không?"):
                if st.button(s, key="q_" + s, width="stretch"):
                    question = s
        question = st.chat_input("Hỏi về khách hàng này…") or question
        if question:
            st.chat_message("user").write(question)
            key = load_key()
            if not key:
                answer = "Lỗi: chưa có GEMINI_API_KEY (file .env, hoặc mục Secrets trên Streamlit Cloud)."
            else:
                try:
                    with st.spinner("Đang trả lời…"):
                        answer = ask_gemini(key, question, context_text(E, x, r),
                                            st.session_state.chat[1:])
                except urllib.error.HTTPError as e:
                    answer = f"Lỗi: Gemini trả lỗi {e.code}: {e.read().decode('utf-8', 'ignore')[:300]}"
                except Exception as e:  # noqa: BLE001
                    answer = f"Lỗi: {e}"
            st.chat_message("assistant", avatar=":material/auto_awesome:").write(answer)
            st.session_state.chat += [{"role": "user", "text": question},
                                      {"role": "assistant", "text": answer}]


def main():
    st.set_page_config(page_title="Phân khúc khách hàng thẻ tín dụng", page_icon="💳",
                       layout="wide")
    if STYLE.exists():
        st.html(STYLE)
    try:
        E = get_engine()
    except ModelError as e:
        st.error(str(e))
        st.stop()
    seg, m = E.segments, E.metrics

    # Khung tiêu đề + 4 chỉ số
    with st.container(key="hero"):
        st.title("Phân khúc khách hàng thẻ tín dụng")
        with st.container(key="badge"):
            st.markdown("Machine Learning · K-Means & GMM")
        cols = st.columns(4)
        kpis = [(fmt(E.n, 0), "khách hàng được phân khúc"), (str(E.K), "phân khúc hành vi"),
                (f"{m['K-Means']['sil']:.3f}", "Silhouette K-Means"),
                (f"{fmt(E.agree_ari * 100, 1)}%", "đồng thuận K-Means–GMM (ARI)")]
        for i, (v, t) in enumerate(kpis):
            with cols[i].container(key=f"kpi{i}"):
                st.markdown(f"**{v}**")
                st.caption(t)

    if E.inputs[0]["name"] not in st.session_state:           # lần đầu: nạp mẫu thứ nhất
        apply_preset(E, 0)

    left, right = st.columns([1, 2.3], gap="medium")
    with left, st.container(key="card_input"):
        card_title("Thông tin khách hàng")
        with st.container(horizontal=True, key="presets", vertical_alignment="center"):
            st.caption("Mẫu:")
            for k, s in enumerate(seg):
                st.button(s["short"], key=f"preset_{k}", on_click=apply_preset, args=(E, k))
        for title, kind in GROUPS:
            group = [i for i in E.inputs if i["kind"] == kind]
            if group:
                with st.container(key=f"gh_{kind}"):
                    st.markdown(title)
                for inp in group:
                    input_widget(inp)

    x = {i["name"]: st.session_state[i["name"]] for i in E.inputs}
    r = E.predict(x)
    k, gk = r["k"], r["gk"]

    with right:
        with st.container(key="card_result"):
            card_title("Kết quả phân khúc")
            a, b = st.columns(2)
            with a, st.container(key=f"res_{seg[k]['tcolor']}_km"):
                st.caption("K-Means")
                st.markdown(f"### {seg[k]['name']}")
                st.caption(seg[k]["desc"])
            with b, st.container(key=f"res_{seg[gk]['tcolor']}_gm"):
                st.caption(f"GMM ({E.gm.covariance_type}) · độ chắc chắn {fmt(r['gc'] * 100)}%")
                st.markdown(f"### {seg[gk]['name']}")
                for j, (s, v) in enumerate(zip(seg, r["g"])):
                    with st.container(horizontal=True, key=f"pb_{s['tcolor']}_{j}",
                                      vertical_alignment="center"):
                        st.caption(s["short"])
                        st.progress(min(max(v, 0.0), 1.0))
                        st.caption(f"{fmt(v * 100)}%")
            with st.container(horizontal=True, key="tags"):
                with st.container(key="tag_ok", width="content"):
                    st.markdown("Hai mô hình đồng thuận" if k == gk else
                                "Hai mô hình khác nhau: khách hàng nằm gần ranh giới giữa hai phân khúc")
                for i, w in enumerate(r["warn"]):
                    with st.container(key=f"tag_warn{i}", width="content"):
                        st.markdown("⚠ " + w)

        with st.container(key="card_chart"):
            card_title("Vị trí trên mặt phẳng PC1–PC2")
            st.altair_chart(scatter(E, r["p"], k), width="stretch")
            st.caption(f"Chấm mờ là mẫu {len(E.points)} khách hàng, màu theo cụm K-Means; "
                       "vòng tròn lớn là khách hàng đang nhập.")

    with st.container(key="card_segments"):
        card_title(f"{NUMBER_WORDS.get(E.K, E.K)} phân khúc (K-Means)")
        cols = st.columns(3)
        for i, s in enumerate(seg):
            d = E.medians.loc[i]
            with cols[i % 3], st.container(key=f"sc_{s['tcolor']}" + ("_on" if i == k else "")):
                st.markdown(f"**{s['name']}**")
                st.caption(f"{fmt(E.sizes[i] / E.n * 100)}% khách hàng  \n{s['desc']}  \n"
                           f"Trung vị: chi tiêu {fmt(d.PURCHASES)} · ứng tiền {fmt(d.CASH_ADVANCE)} · "
                           f"hạn mức {fmt(d.CREDIT_LIMIT)} · trả đủ {fmt(d.PRC_FULL_PAYMENT * 100, 0)}%")

    with st.container(key="card_metrics"):
        card_title("Chất lượng mô hình (đo trên tập test)")
        table = pd.DataFrame(
            [["K-Means", f"{m['K-Means']['sil']:.3f}", f"{m['K-Means']['db']:.3f}",
              fmt(m["K-Means"]["ch"]), f"{m['K-Means']['ari']:.3f}"],
             [f"GMM ({E.gm.covariance_type})", f"{m['GMM']['sil']:.3f}", f"{m['GMM']['db']:.3f}",
              fmt(m["GMM"]["ch"]), f"{m['GMM']['ari']:.3f}"],
             ["Đồng thuận K-Means–GMM (ARI)", "", "", "", f"{E.agree_ari:.3f}"]],
            columns=["Mô hình", "Silhouette", "Davies–Bouldin", "Calinski–Harabasz",
                     "Độ ổn định (ARI)"]).set_index("Mô hình")
        st.table(table)
        st.caption(f"Silhouette khoảng {fmt(round(m['K-Means']['sil'], 2))} cho thấy các cụm nằm trên "
                   "một phổ hành vi liên tục, không tách biệt hoàn toàn; khách hàng gần ranh giới "
                   "có thể được hai mô hình xếp khác nhau.")

    chat_panel(E, x, r)


if __name__ == "__main__":
    try:
        from streamlit.runtime import exists as _in_streamlit
    except ImportError:
        _in_streamlit = lambda: False  # noqa: E731
    if _in_streamlit():
        main()
    else:                                  # python app.py  ->  streamlit run app.py
        from streamlit.web import cli as stcli
        sys.argv = ["streamlit", "run", str(Path(__file__).resolve())]
        sys.exit(stcli.main())
