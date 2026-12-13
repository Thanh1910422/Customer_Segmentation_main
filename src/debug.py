"""In dữ liệu trung gian sau từng bước xử lý.

Dùng: show("Mô tả bước", du_lieu)
- Tự ghi tên hàm đang gọi, ví dụ: [fit_preprocessor] Bước 3: ...
- DataFrame/Series: in kích thước + config.PRINT_ROWS dòng đầu.
- Mảng numpy: in kích thước, kiểu dữ liệu + vài dòng đầu.
- dict / list / số: in giá trị (rút gọn nếu dài).

Tắt toàn bộ phần in thêm: đặt VERBOSE = False trong src/config.py
hoặc chạy với biến môi trường CS_VERBOSE=0.
"""
import sys

import numpy as np
import pandas as pd

from src import config

_INDENT = "    "


def _indent(text):
    return "\n".join(_INDENT + line for line in str(text).splitlines())


def _short(value, rows):
    """Biểu diễn ngắn gọn một giá trị (dùng trong dict/list)."""
    if isinstance(value, pd.DataFrame):
        return f"DataFrame {value.shape}"
    if isinstance(value, pd.Series):
        return f"Series ({len(value)},)"
    if isinstance(value, np.ndarray):
        if value.size <= rows * 2:
            return np.array2string(value, precision=4, suppress_small=True)
        return f"ndarray {value.shape}"
    if isinstance(value, (float, np.floating)):
        return f"{value:.4f}"
    if isinstance(value, (list, tuple)) and len(value) > rows * 2:
        return f"{type(value).__name__} gồm {len(value)} phần tử: " \
               f"{list(value[:rows])} ..."
    if hasattr(value, "get_params"):
        return type(value).__name__
    return repr(value)


def format_data(data, rows=None):
    rows = rows or config.PRINT_ROWS
    if isinstance(data, pd.DataFrame):
        head = data.head(rows)
        numeric = head.select_dtypes(include=np.number).columns
        head = head.copy()
        head[numeric] = head[numeric].round(4)
        more = f" (hiển thị {rows} dòng đầu)" if len(data) > rows else ""
        return (f"DataFrame {data.shape[0]} dòng x {data.shape[1]} cột{more}\n"
                + head.to_string())
    if isinstance(data, pd.Series):
        more = f" (hiển thị {rows} giá trị đầu)" if len(data) > rows else ""
        values = data.head(rows)
        if pd.api.types.is_numeric_dtype(values):
            values = values.round(4)
        return f"Series {len(data)} giá trị{more}\n" + values.to_string()
    if isinstance(data, np.ndarray):
        head = data[:rows]
        more = f" (hiển thị {rows} phần tử/dòng đầu)" if len(data) > rows else ""
        text = np.array2string(head, precision=4, suppress_small=True,
                               max_line_width=110)
        return f"ndarray shape={data.shape}, dtype={data.dtype}{more}\n{text}"
    if isinstance(data, dict):
        if not data:
            return "{} (rỗng)"
        width = max(len(str(k)) for k in data)
        return "\n".join(f"{str(k):<{width}} : {_short(v, rows)}"
                         for k, v in data.items())
    if isinstance(data, (list, tuple)):
        if len(data) == 0:
            return "(rỗng)"
        items = list(data)
        more = f" ... (còn {len(items) - rows * 2} phần tử)" \
            if len(items) > rows * 2 else ""
        lines = [f"- {_short(item, rows)}" for item in items[:rows * 2]]
        return f"{type(data).__name__} gồm {len(items)} phần tử\n" \
            + "\n".join(lines) + more
    if hasattr(data, "get_params"):
        params = {k: v for k, v in data.get_params().items()
                  if k in ("n_clusters", "n_components", "covariance_type",
                           "init", "n_init", "max_iter", "random_state",
                           "reg_covar", "tol", "init_params")}
        return f"{type(data).__name__}({params})"
    if isinstance(data, (float, np.floating)):
        return f"{data:.6f}"
    return str(data)


def show(title, data=None, rows=None):
    """In tiêu đề bước (kèm tên hàm gọi) và dữ liệu tương ứng."""
    if not config.VERBOSE:
        return
    caller = sys._getframe(1).f_code.co_name
    print(f"\n[{caller}] {title}")
    if data is not None:
        print(_indent(format_data(data, rows)))


def show_line(title, **values):
    """In một dòng ngắn: dùng cho hàm được gọi lặp lại nhiều lần."""
    if not config.VERBOSE:
        return
    caller = sys._getframe(1).f_code.co_name
    parts = ", ".join(f"{k}={_short(v, config.PRINT_ROWS)}"
                      for k, v in values.items())
    print(f"  [{caller}] {title}" + (f": {parts}" if parts else ""))
