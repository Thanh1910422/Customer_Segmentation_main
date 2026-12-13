"""Hàm tiện ích đọc/ghi dùng chung giữa các bước."""
import json
from pathlib import Path

import joblib
import pandas as pd

from src import config
from src.debug import show, show_line


def _rel(path):
    """Đường dẫn tương đối so với thư mục dự án (để in cho gọn)."""
    path = Path(path)
    try:
        return path.relative_to(config.ROOT)
    except ValueError:
        return path


def require(path, step):
    """Dừng với hướng dẫn rõ ràng nếu bước trước chưa được chạy."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(
            f"Thiếu file {path.relative_to(config.ROOT)}.\n"
            f"Hãy chạy bước trước: python {step}"
        )
    show_line("File tồn tại", path=str(_rel(path)))


def save_csv(df, path, index=False):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index, encoding="utf-8-sig")
    show_line("Đã ghi CSV", path=str(_rel(path)), shape=df.shape)


def save_json(data, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
    show(f"Đã ghi JSON {_rel(path)} với nội dung", data)


def load_json(path, step):
    require(path, step)
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    show(f"Đọc JSON {_rel(path)}", data)
    return data


def save_model(model, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    show_line("Đã lưu mô hình", path=str(_rel(path)),
              kieu=type(model).__name__)


def load_model(path, step):
    require(path, step)
    model = joblib.load(path)
    show(f"Đọc mô hình {_rel(path)}", model)
    return model


def load_raw():
    """Dữ liệu gốc, index = CUST_ID."""
    require(config.DATA_PATH, "(đặt file CC GENERAL.csv vào thư mục dự án)")
    raw = pd.read_csv(config.DATA_PATH).set_index("CUST_ID")
    show("Dữ liệu gốc sau khi đọc CSV (index = CUST_ID)", raw)
    return raw


def load_split(split, kind="pca"):
    """Đọc dữ liệu đã xử lý: split = train/test/all, kind = pca/scaled."""
    path = config.PROCESSED_DIR / f"{split}_{kind}.csv"
    require(path, "src/prepare_data.py")
    data = pd.read_csv(path, index_col="CUST_ID")
    if kind == "pca":
        info = load_json(config.PREPROCESSING_INFO, "src/prepare_data.py")
        data.attrs["explained_variance_ratio_"] = (
            info["explained_variance_ratio"]
        )
    show(f"Dữ liệu đã xử lý: split='{split}', kind='{kind}'", data)
    return data
