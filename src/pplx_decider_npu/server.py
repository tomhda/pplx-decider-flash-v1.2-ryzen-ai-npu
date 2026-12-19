"""A serial loopback HTTP interface using only the standard library."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import traceback
from urllib.parse import parse_qs, urlsplit

def handler_for(decider):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, value):
            data = json.dumps(value, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers(); self.wfile.write(data)

        def error(self, status, exc):
            self.reply(status, {"error": {"type": type(exc).__name__, "message": str(exc)}})

        def do_GET(self):
            if urlsplit(self.path).path == "/health":
                self.reply(200, {"status": "ok", "model": "pplx-decider-flash-v1.2", "max_length": decider.max_length})
            else: self.error(404, ValueError("Unknown route"))

        def do_POST(self):
            url = urlsplit(self.path)
            if url.path not in ("/v1/decide", "/v1/logits"):
                self.error(404, ValueError("Unknown route")); return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0: raise ValueError("Negative Content-Length")
                value = json.loads(self.rfile.read(length).decode("utf-8"),
                                   parse_constant=lambda s: (_ for _ in ()).throw(ValueError("Nonfinite JSON number")))
            except (ValueError, UnicodeError) as exc:
                self.error(400, exc); return
            try:
                if url.path == "/v1/logits":
                    if not isinstance(value, list): raise ValueError("/v1/logits requires an array")
                    response = decider.logits(value)
                else:
                    if not isinstance(value, (dict, list)): raise ValueError("Expected a request object or array")
                    query = parse_qs(url.query, keep_blank_values=True)
                    temperature = query.get("temperature")
                    if temperature is not None and len(temperature) != 1:
                        raise ValueError("temperature must occur once")
                    response = decider.decide(value, temperature=None if temperature is None else float(temperature[0]))
                self.reply(200, response)
            except ValueError as exc:
                self.error(422, exc)
            except Exception as exc:
                self.error(500, exc)
    return Handler

def main():
    import ctypes
    import signal
    # Clear the ignore flag inherited from noninteractive Windows launchers.
    ctypes.WinDLL("kernel32").SetConsoleCtrlHandler(None, False)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if hasattr(signal, "SIGBREAK"): signal.signal(signal.SIGBREAK, signal.default_int_handler)
    p = argparse.ArgumentParser(); p.add_argument("--config", type=Path, required=True)
    p.add_argument("--parts", type=Path, help="Use another parts folder for this server process")
    p.add_argument("--standard-attention", action="store_true", help="Use the original CPU GroupQueryAttention")
    p.add_argument("--partial-fusion", action="store_true", help="Experimental language graph with known mismatches")
    p.add_argument("--fast-prefill", action="store_true", help="Parallel CPU gates and final-layer marker queries")
    p.add_argument("--max-pixels", type=int, help="Override the checkpoint's image area limit")
    p.add_argument("--port", type=int, default=8742); a = p.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8-sig"))
    from . import NpuDecider, runtime
    status = 0; server = None
    try:
        decider = NpuDecider.from_pretrained(
            cfg["model_path"], parts=a.parts or cfg["parts_path"], deployment=cfg["deployment"],
            tiled_attention=not a.standard_attention, partial_fusion=a.partial_fusion, max_pixels=a.max_pixels,
            fast_prefill=a.fast_prefill,
        )
        decider.warmup()
        server = HTTPServer(("127.0.0.1", a.port), handler_for(decider))
        print(f"pplx-decider-flash-v1.2 ready on http://127.0.0.1:{a.port}/v1/decide", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    except BaseException:
        traceback.print_exc(); status = 1
    finally:
        if server is not None: server.server_close()
        runtime.leave(status)

if __name__ == "__main__": main()
