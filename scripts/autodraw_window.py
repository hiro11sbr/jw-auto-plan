"""JW AUTO DRAW（オートドロウ）を、専用の窓（アプリ）で開く。ブラウザは使わない。窓を閉じると、プログラムも終わる。

中身は app.py（127.0.0.1 だけで待ち受けるサーバー）と同じ。窓の部品（pywebview）が入っていない時は、これまでどおりブラウザで開く。
使い方：JW AUTO DRAW.bat（エラーが見える）か JW AUTO DRAW（窓なし）.vbs をダブルクリック
（JW DRAFT の draft_window.py と同じ作り。11/25）
"""
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import app  # noqa: E402

URL = f"http://127.0.0.1:{app.PORT}/"


def wait_server(sec=20):
    t0 = time.time()
    while time.time() - t0 < sec:
        try:
            urllib.request.urlopen(URL + "api/ping", timeout=1).read()
            return True
        except Exception:
            time.sleep(0.2)
    return False


def main():
    try:
        import webview
    except Exception:
        print("窓の部品（pywebview）がないので、ブラウザで開きます")
        app.main()
        return
    if "--auto-exit" in sys.argv:
        sys.argv.remove("--auto-exit")   # 窓を閉じれば終わるので、ブラウザ用の見張りは使わない
    if "--no-browser" not in sys.argv:
        sys.argv.append("--no-browser")
    threading.Thread(target=app.main, daemon=True).start()
    if not wait_server():
        print("サーバーが始まりませんでした（すでに JW AUTO DRAW が開いていませんか）")
        return
    try:
        webview.settings["ALLOW_DOWNLOADS"] = True                # 納品のファイルの保存
        webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = False  # 確認画像のリンクも、ブラウザではなく窓で開く
    except Exception:
        pass
    webview.create_window("JW AUTO DRAW", URL, width=1440, height=900, min_size=(1000, 640), background_color="#0b0d11")
    webview.start()
    os._exit(0)   # 窓を閉じたら、作図中のスレッドが残っていても終わる


if __name__ == "__main__":
    main()
