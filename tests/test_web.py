"""Web routes: landing page at "/", simulator at "/app" and "/index.html", every asset served with the
right content type, the benchmark PNG route, and path traversal attempts.

Run with pytest, or as a plain script:   python tests/test_web.py
"""
import http.client
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = dict(http=8920, cmd=5390, telem=5391)      # used only by this test


def fetch(path):
    c = http.client.HTTPConnection("127.0.0.1", P["http"], timeout=10)
    try:
        c.request("GET", path)      # http.client sends the path as given (no normalisation)
        r = c.getresponse()
        return r.status, r.getheader("Content-Type", ""), r.read()
    finally:
        c.close()


def start():
    proc = subprocess.Popen([sys.executable, "server.py", "--no-browser", "--port", str(P["http"]),
                             "--cmd-port", str(P["cmd"]), "--telem-port", str(P["telem"])],
                            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(150):
        if proc.poll() is not None:
            raise AssertionError("server exited early")
        try:
            if fetch("/api/catalog")[0] == 200:
                return proc
        except OSError:
            time.sleep(0.2)
    proc.terminate()
    raise AssertionError("server did not start")


def test_pages_and_assets():
    proc = start()
    try:
        st, ct, body = fetch("/")
        assert st == 200 and ct.startswith("text/html") and b"Vision-Guided" in body and b'id="world"' in body
        landing = body.decode()
        for path in ("/app", "/index.html"):
            st, ct, body = fetch(path)
            assert st == 200 and ct.startswith("text/html") and b'id="btn-start"' in body, path
        sim = body.decode()

        # every local asset referenced by the two pages
        assets = set(re.findall(r'(?:href|src)="(/(?:static|results)/[^"]+)"', landing + sim))
        assets |= {"/static/hero3d.js", "/static/vendor/three.module.js", "/static/scene3d.js", "/static/app.js"}
        assert len(assets) >= 14, assets
        for a in sorted(assets):
            st, ct, body = fetch(a)
            assert st == 200 and body, (a, st)
            want = {"css": "text/css", "js": "javascript", "png": "image/png"}[a.rsplit(".", 1)[1]]
            assert want in ct, (a, ct)
        assert any(a.endswith(".png") for a in assets)

        # path traversal / odd names must not leak files
        for bad in ("/results/../server.py", "/results/%2e%2e/server.py", "/results/..%5cserver.py", "/results/..\\server.py",
                    "/results/a/../../server.py", "/results/E2_dynamic_summary.csv", "/results/", "/results/nothere.png",
                    "/results/E2_dynamic.png%00.txt", "/results/%2e%2e%2fserver.py",
                    "/static/../server.py", "/static/..%2fserver.py", "/static/%2e%2e/server.py", "/static/..\\server.py"):
            st, ct, body = fetch(bad)
            assert st in (403, 404) and b"import argparse" not in body, (bad, st)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        print(t.__name__)
        t()
    print(f"\nALL {len(tests)} TESTS PASSED")


if __name__ == "__main__":
    main()
