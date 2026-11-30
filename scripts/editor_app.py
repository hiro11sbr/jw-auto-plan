"""1/100 の編集画面（壁を描く・動かす・吸着グリッド）を開くサーバー。PC の中だけ（127.0.0.1）で待ち受ける。

usage: editor_app.py [--no-browser]
データは plan-interchange（docs/plan-interchange.md）。保存先は work/plans/<名前>.plan.json。
ふだんは JW DRAFT（draft_app.py、ポート 8766）の /edit/ で開く。route() を draft_app.py が呼ぶ。
このファイルを直接起動すると、編集画面だけが単独で開く（ポート 8766。確認用）。
"""
import json
import os
import re
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))  # 「-I」で起動すると、この場所が入らない（draft_read・plan_pdf を読み込むため）
PLANS = ROOT / "work" / "plans"
SAMPLES = ROOT / "docs" / "samples"
PORT = 8766


def safe_name(name):
    name = (name or "").strip()
    if not name or re.search(r'[\\/:*?"<>|]', name) or name.startswith("."):
        raise ValueError("名前に使えない文字があります")
    return name


def plan_list():
    PLANS.mkdir(parents=True, exist_ok=True)
    mine = sorted(p.name[: -len(".plan.json")] for p in PLANS.glob("*.plan.json"))
    samples = sorted("見本：" + p.name[: -len(".plan.json")] for p in SAMPLES.glob("*.plan.json"))
    return mine + samples


def plan_path(name):
    if name.startswith("見本："):
        return SAMPLES / (safe_name(name[3:]) + ".plan.json")
    return PLANS / (safe_name(name) + ".plan.json")


TMP_SPEC = "作図用_保存なし"  # オートドロウが一時に使う仕様の名前（一覧に出さない）


def spec_list():
    """1/50 を作る時に選ぶ仕様（05_設定/仕様/*.json）と、前回の仕様（05_設定/現在の仕様.txt）"""
    names = sorted(p.stem for p in (ROOT / "05_設定" / "仕様").glob("*.json") if p.stem != TMP_SPEC)
    f = ROOT / "05_設定" / "現在の仕様.txt"
    cur = f.read_text(encoding="utf-8-sig").strip() if f.exists() else ""
    return {"names": names, "current": cur if cur in names else (names[0] if names else "")}


def prefs_path():
    """編集画面の設定（拡大縮小の向き・グリッドの濃さ・吸着など）の保存先。このパソコンの、このユーザーのフォルダ（プランのデータには入れない）。
    %APPDATA%\\JW DRAFT\\editor_settings.json（ブラウザや窓が変わっても同じ）"""
    base = os.environ.get("APPDATA")
    d = Path(base) / "JW DRAFT" if base else ROOT / "work" / "設定"
    d.mkdir(parents=True, exist_ok=True)
    return d / "editor_settings.json"


def parts_json():
    """住設の形（work/editor_parts.json）。なければ部品集から書き出す（export_fixture_parts.py）"""
    p = ROOT / "work" / "editor_parts.json"
    if not p.exists():
        import subprocess
        subprocess.run([*pycmd(), str(HERE / "export_fixture_parts.py")], check=False)
    return p.read_bytes() if p.exists() else b'{"parts": []}'


def pycmd():
    """別のプログラムを動かす時の Python。配る版は、一緒に入れた Python（ROOT/python）"""
    b = ROOT / "python" / "python.exe"
    return [str(b), "-I"] if b.exists() else [sys.executable, "-I"]


def route(h, method, path, q):
    """編集画面の処理。h は BaseHTTPRequestHandler（h.send(code, body, ctype, headers) を持つ）。
    path は編集画面の中のパス（"/"・"/api/…"）。扱ったら True。
    単独（このファイルを直接起動）でも、オートドロウのサーバー（app.py の /editor/…）からでも使う"""
    try:
        if path.startswith("/edit/") or path == "/edit":  # 編集画面は /edit/ の下（相対パスで api/… を呼ぶ）
            if path == "/edit":
                h.send_response(301)
                h.send_header("Location", "/edit/")
                h.end_headers()
                return True
            path = path[len("/edit"):]
            is_edit = True
        else:
            is_edit = False
        if method == "GET":
            if path == "/":
                h.send(200, (HERE / "editor.html").read_bytes(), "text/html; charset=utf-8")
                return True
            if path.startswith("/ui/"):  # 画面の部品（起動時の動くロゴ ui/intro.html など）。scripts/ui_draft の中のファイルだけ
                p = HERE / "ui_draft" / Path(path[4:]).name
                if not p.is_file() and p.name == "bg.png":  # 背景の図面だけ、オートドロウの部品（scripts/ui）を借りる（ロゴは借りない）
                    p = HERE / "ui" / Path(path[4:]).name
                ct = {".html": "text/html; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg",
                      ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".json": "application/json"}.get(p.suffix.lower())
                if not ct or not p.is_file():
                    h.send(404, {"error": "not found"})
                else:
                    h.send(200, p.read_bytes(), ct)
                return True
            if path == "/api/plans":
                h.send(200, {"plans": plan_list()})
                return True
            if path == "/api/prefs":
                f = prefs_path()
                h.send(200, json.loads(f.read_text(encoding="utf-8")) if f.exists() else {})
                return True
            if path == "/api/specs":
                h.send(200, spec_list())
                return True
            if path == "/api/parts":
                h.send(200, parts_json())
                return True
            if path == "/api/plan":
                p = plan_path(q.get("name", [""])[0])
                h.send(200, json.loads(p.read_text(encoding="utf-8")))
                return True
            return False
        if path == "/api/prefs":
            body = json.loads(h.rfile.read(int(h.headers.get("Content-Length", 0))).decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("設定の形が違います")
            prefs_path().write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
            h.send(200, {"ok": True})
            return True
        if path == "/api/plan":
            name = q.get("name", [""])[0]
            if name.startswith("見本："):
                raise ValueError("見本には上書きできません。別の名前で保存してください")
            body = json.loads(h.rfile.read(int(h.headers.get("Content-Length", 0))).decode("utf-8"))
            if body.get("format") != "plan-interchange":
                raise ValueError("plan-interchange の形ではありません")
            p = plan_path(name)
            p.parent.mkdir(parents=True, exist_ok=True)
            # UTF-8（BOM なし）
            p.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
            h.send(200, {"ok": True, "plans": plan_list()})
            return True
        if path == "/api/jww":
            # 保存したプランから 1/50 の .jww を作る（plan_to_jww.py → make_plan.py）。出力は work/jww_from_plan/<名前>
            import subprocess
            name = q.get("name", [""])[0]
            src = plan_path(name)
            if not src.exists():
                raise ValueError("先に保存してください")
            out = ROOT / "work" / "jww_from_plan" / safe_name(name.replace("見本：", "見本_"))
            cmd = [*pycmd(), str(HERE / "plan_to_jww.py"), str(src), str(out)]
            spec = q.get("spec", [""])[0]  # 1/50 を作る時に選んだ仕様（1/100 の後。なければ前回の仕様）
            if spec:
                if spec not in spec_list()["names"]:
                    raise ValueError("その仕様がありません")
                cmd.append(str(ROOT / "05_設定" / "仕様" / f"{spec}.json"))
                (ROOT / "05_設定" / "現在の仕様.txt").write_text(spec, encoding="utf-8")
            r = subprocess.run(cmd,
                               capture_output=True, text=True, encoding="utf-8", errors="replace",
                               env=dict(__import__("os").environ, PYTHONUTF8="1"), timeout=600,
                               creationflags=getattr(__import__("subprocess"), "CREATE_NO_WINDOW", 0))
            h.send(200, {"ok": r.returncode == 0, "out": str(out), "log": (r.stdout + r.stderr)[-3000:],
                         "files": sorted(p.name for p in out.glob("*.jww")) if out.exists() else []})
            return True
        if path == "/api/pdf":
            # 1/100 の PDF（白黒）。線と文字は編集画面が紙の mm にして送る（plan_pdf.py）
            body = json.loads(h.rfile.read(int(h.headers.get("Content-Length", 0))).decode("utf-8"))
            sys.path.insert(0, str(HERE))
            import plan_pdf
            if body.get("composed"):  # 編集画面が紙の mm で並べ終えたページ（A4 に 1 枚ずつ／A3 に横並び・印刷範囲）
                pdf, names = plan_pdf.make_pdf_composed(body.get("pages") or [])
                paper = "・".join(dict.fromkeys(names))
                body["pages"] = None
            elif body.get("pages"):  # 全部の階を 1 つの PDF に
                pdf, names = plan_pdf.make_pdf_pages([(str(pg.get("title", "")), pg.get("items") or []) for pg in body["pages"]])
                paper = "・".join(dict.fromkeys(names))
                body["title"] = body.get("title") or (body["pages"][0].get("title", "") if body["pages"] else "")
            else:
                pdf, paper = plan_pdf.make_pdf(str(body.get("title", "")), body.get("items") or [])
            # 控えを work/pdf に残す（後から探せる・確かめられる）
            out = ROOT / "work" / "pdf"
            out.mkdir(parents=True, exist_ok=True)
            fn = re.sub(r'[\\/:*?"<>|\s　]+', "_", str(body.get("title", "")) or "plan").strip("_") + "_1-100.pdf"
            (out / fn).write_bytes(pdf)
            h.send(200, pdf, "application/pdf", {"X-Paper": paper})
            return True
        return False
    except (OSError, ValueError) as e:
        h.send(400, {"error": str(e)})
        return True


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json; charset=utf-8", headers=None):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":  # 単独で起動した時（確認用）：編集画面へ。ふだんは draft_app.py（JW DRAFT）が入口
            self.send_response(301)
            self.send_header("Location", "/edit/")
            self.end_headers()
            return
        if not route(self, "GET", "/edit" + u.path if u.path.startswith(("/api/", "/ui/")) else u.path, parse_qs(u.query)):
            self.send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        if not route(self, "POST", u.path, parse_qs(u.query)):
            self.send(404, {"error": "not found"})


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    url = f"http://127.0.0.1:{PORT}/"
    print(f"編集画面：{url}（この窓を閉じると止まります）")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    srv.serve_forever()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
