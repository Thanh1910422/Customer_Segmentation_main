"""Chạy web + proxy hỏi đáp Gemini. Chỉ dùng thư viện chuẩn của Python.

Cách dùng:
    1. Tạo file .env cùng thư mục với nội dung:  GEMINI_API_KEY=khoa_cua_ban
    2. python server.py
    3. Mở http://localhost:8000

API key chỉ nằm ở server, không bao giờ gửi xuống trình duyệt.
"""
import json
import os
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get("PORT", 8000))
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
BLOCKED = {".env", "server.py"}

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


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def _json(self, code, obj):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if Path(self.path.split("?")[0]).name.lower() in BLOCKED:
            return self.send_error(404)
        super().do_GET()

    def do_POST(self):
        if self.path != "/api/chat":
            return self.send_error(404)
        key = load_key()
        if not key:
            return self._json(500, {"error": "Chưa có GEMINI_API_KEY. Tạo file .env (xem server.py)."})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 100_000:
                return self._json(413, {"error": "Yêu cầu quá lớn."})
            p = json.loads(self.rfile.read(n))
            answer = ask_gemini(key, p.get("question", ""), p.get("context", ""), p.get("history", []))
            self._json(200, {"answer": answer})
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")[:300]
            self._json(502, {"error": f"Gemini trả lỗi {e.code}: {detail}"})
        except Exception as e:  # noqa: BLE001
            self._json(500, {"error": f"Lỗi server: {e}"})


if __name__ == "__main__":
    print(f"Key Gemini: {'đã có' if load_key() else 'CHƯA CÓ (tạo file .env)'} · model: {MODEL}")
    print(f"Mở http://localhost:{PORT}  (Ctrl+C để dừng)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
