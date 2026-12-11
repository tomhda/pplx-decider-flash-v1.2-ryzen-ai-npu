"""Send a request, optionally attaching local images as data URIs."""
import argparse
import base64
import json
import mimetypes
from pathlib import Path
import time
import urllib.error
import urllib.request

def main():
    p = argparse.ArgumentParser(); p.add_argument("request", type=Path)
    p.add_argument("--image", type=Path, action="append", default=[])
    p.add_argument("--url", default="http://127.0.0.1:8742/v1/decide")
    a = p.parse_args(); value = json.loads(a.request.read_text(encoding="utf-8"))
    for image in a.image:
        media = mimetypes.guess_type(image.name)[0] or "image/png"
        value.setdefault("images", []).append(f"data:{media};base64," + base64.b64encode(image.read_bytes()).decode())
    request = urllib.request.Request(a.url, data=json.dumps(value).encode(), headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            status, body = response.status, response.read()
    except urllib.error.HTTPError as exc:
        status, body = exc.code, exc.read()
    print(json.dumps({"status": status, "seconds": time.perf_counter()-start,
                      "response": json.loads(body)}, indent=2))
    if status != 200: raise SystemExit(1)

if __name__ == "__main__": main()
