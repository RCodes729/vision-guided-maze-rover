"""Download three.js once so the 3D view also works without internet.

    python get_three.py

Saves web/vendor/three.module.js (the page loads it from there first and
falls back to the internet copy if it is missing).
"""
import os
import urllib.request

URL = "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"
dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "vendor", "three.module.js")
os.makedirs(os.path.dirname(dst), exist_ok=True)
print("downloading", URL)
with urllib.request.urlopen(URL, timeout=60) as r:
    data = r.read()
with open(dst, "wb") as f:
    f.write(data)
print(f"saved {len(data) / 1e6:.1f} MB to {dst}")
