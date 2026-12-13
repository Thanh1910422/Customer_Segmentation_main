from src.debug import show

# Thứ tự này khớp với const N / const D trong index.html.
SEGMENT_NAMES = [
    "Ít hoạt động",
    "Chi tiêu đều đặn",
    "Hạn mức cao, mua sắm và rút tiền",
    "Chuyên rút tiền mặt",
    "Chi tiêu chủ động, trả đủ nợ"
]

_RULES = [  # (tên phân khúc, biến, chọn lớn nhất?)
    ("Chuyên rút tiền mặt", "PURCHASES_FREQUENCY", False),
    ("Chi tiêu chủ động, trả đủ nợ", "PRC_FULL_PAYMENT", True),
    ("Hạn mức cao, mua sắm và rút tiền", "CASH_ADVANCE", True),
    ("Ít hoạt động", "PURCHASES", False),
]


def segment_order(profile):
    """Trả về danh sách cluster id theo thứ tự SEGMENT_NAMES,
    hoặc None nếu số cụm khác 5 (khi đó dùng tên chung "Cụm i").

    profile: DataFrame có cột "Cluster" và trung bình các biến gốc.
    """
    if len(profile) != len(SEGMENT_NAMES):
        show(f"Có {len(profile)} cụm, khác {len(SEGMENT_NAMES)} tên phân khúc"
             " -> dùng tên chung 'Cụm i'")
        return None
    remaining = profile.set_index("Cluster")
    assigned = {}
    for step, (name, column, largest) in enumerate(_RULES, start=1):
        cluster = (remaining[column].idxmax() if largest
                   else remaining[column].idxmin())
        show(f"Bước {step}: '{name}' = cụm có {column} "
             f"{'LỚN' if largest else 'NHỎ'} nhất trong các cụm còn lại -> "
             f"cụm {int(cluster)}", remaining[column].round(4),
             rows=len(remaining))
        assigned[name] = int(cluster)
        remaining = remaining.drop(index=cluster)
    assigned["Chi tiêu đều đặn"] = int(remaining.index[0])
    show(f"Bước {len(_RULES) + 1}: cụm còn lại -> 'Chi tiêu đều đặn'",
         assigned)
    order = [assigned[name] for name in SEGMENT_NAMES]
    show("Kết quả: thứ tự cụm theo SEGMENT_NAMES", order)
    return order


def segment_names(profile):
    """Ánh xạ {cluster id: tên phân khúc}."""
    order = segment_order(profile)
    if order is None:
        names = {int(c): f"Cụm {int(c)}" for c in profile["Cluster"]}
    else:
        names = {cluster: SEGMENT_NAMES[i] for i, cluster in enumerate(order)}
    show("Ánh xạ {cụm: tên phân khúc}", names)
    return names
