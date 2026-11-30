"""JW DRAFT を、専用の窓（アプリ）で開く。ブラウザは使わない。窓を閉じると、プログラムも終わる。

中身は draft_app.py（127.0.0.1 だけで待ち受けるサーバー）と同じ。窓の部品（pywebview）が入っていない時は、これまでどおりブラウザで開く。
使い方：JW DRAFT.bat（エラーが見える）か JW DRAFT（窓なし）.vbs をダブルクリック
"""
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import subprocess  # noqa: E402

if sys.platform == "win32":   # 窓なしで動かす時、別のプログラムを動かすたびに黒い窓が出ないようにする
    _popen = subprocess.Popen.__init__

    def _popen_nowin(self, *a, **kw):
        kw["creationflags"] = kw.get("creationflags", 0) | 0x08000000   # CREATE_NO_WINDOW
        _popen(self, *a, **kw)
    subprocess.Popen.__init__ = _popen_nowin
import draft_app  # noqa: E402

URL = f"http://127.0.0.1:{draft_app.PORT}/"


def wait_server(sec=20):
    t0 = time.time()
    while time.time() - t0 < sec:
        try:
            urllib.request.urlopen(URL + "api/ping", timeout=1).read()
            return True
        except Exception:
            time.sleep(0.2)
    return False


class Api:
    """画面（JavaScript）から呼ぶ、パソコン側の操作。ファイルの保存先を選んで保存する"""

    def save_bytes(self, name, b64):
        import base64
        import webview
        try:
            kind = getattr(getattr(webview, "FileDialog", None), "SAVE", None) or webview.SAVE_DIALOG
            r = webview.windows[0].create_file_dialog(kind, save_filename=name, file_types=("PDF (*.pdf)", "すべてのファイル (*.*)"))
            if not r:
                return {"ok": False}   # 保存先を選ばずに閉じた
            path = r if isinstance(r, str) else r[0]
            Path(path).write_bytes(base64.b64decode(b64))
            return {"ok": True, "path": str(path)}
        except Exception as e:
            return {"ok": False, "error": str(e)[:200]}


def main():
    try:
        import webview
    except Exception:
        print("窓の部品（pywebview）がないので、ブラウザで開きます")
        draft_app.main()
        return
    if "--auto-exit" in sys.argv:
        sys.argv.remove("--auto-exit")   # 窓を閉じれば終わるので、ブラウザ用の見張りは使わない
    if "--no-browser" not in sys.argv:
        sys.argv.append("--no-browser")
    threading.Thread(target=draft_app.main, daemon=True).start()
    if not wait_server():
        print("サーバーが始まりませんでした（すでに Jw-DRAFT が開いていませんか）")
        return
    try:
        webview.settings["ALLOW_DOWNLOADS"] = True   # PDF などの保存
    except Exception:
        pass
    webview.create_window("Jw-DRAFT", URL, width=1560, height=940, min_size=(1000, 640), background_color="#0b0d11", js_api=Api())
    webview.start()


if __name__ == "__main__":
    main()
