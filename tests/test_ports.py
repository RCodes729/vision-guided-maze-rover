"""Port handling: no silent sharing of UDP / HTTP ports, two servers can run side by side.

Run with pytest, or as a plain script:   python tests/test_ports.py
"""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sim import config as C   # noqa: E402

# ports used only by this test (the demo uses 8000 / 5105 / 5106, smoke_test 8765 / 5205 / 5206)
A = dict(http=8771, cmd=5301, telem=5302)
B = dict(http=8772, cmd=5303, telem=5304)


def start(p, extra=()):
    return subprocess.Popen([sys.executable, "server.py", "--no-browser", "--port", str(p["http"]),
                             "--cmd-port", str(p["cmd"]), "--telem-port", str(p["telem"]), *extra],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def wait_up(port, proc, timeout=40):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/catalog", timeout=2) as r:
                return bool(json.loads(r.read())["algorithms"])
        except Exception:
            time.sleep(0.3)
    return False


def stop(*procs):
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()


def test_udp_bind_is_exclusive():
    s1 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s2 = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        C.bind_udp(s1, 5399)
        try:
            C.bind_udp(s2, 5399)
        except C.PortInUse as e:
            assert "UDP port 5399 is already in use" in str(e) and "--cmd-port" in str(e)
        else:
            raise AssertionError("second bind of the same UDP port must fail")
    finally:
        s1.close()
        s2.close()


def test_two_servers_side_by_side():
    a, b = start(A), start(B)
    try:
        assert wait_up(A["http"], a), "server A did not start"
        assert wait_up(B["http"], b), "server B did not start"
    finally:
        stop(a, b)


def test_second_server_on_same_ports_exits_with_message():
    a = start(A)
    try:
        assert wait_up(A["http"], a), "server A did not start"
        # same UDP ports, other HTTP port
        c = start(dict(http=8773, cmd=A["cmd"], telem=A["telem"]))
        out, _ = c.communicate(timeout=60)
        assert c.returncode not in (0, None) and "UDP port" in out and "already in use" in out, out
        # same HTTP port, other UDP ports
        d = start(dict(http=A["http"], cmd=5305, telem=5306))
        out, _ = d.communicate(timeout=60)
        assert d.returncode not in (0, None) and "HTTP port" in out and "already in use" in out, out
        assert a.poll() is None, "the first server must keep running"
    finally:
        stop(a)


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        print(t.__name__)
        t()
    print(f"\nALL {len(tests)} TESTS PASSED")


if __name__ == "__main__":
    main()
