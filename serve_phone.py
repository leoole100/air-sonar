#!/usr/bin/env python3
"""Serve the phone sonar app over HTTPS on the local network (browsers allow the microphone only on secure pages).
The start page is a guided experiment controlled by experiment.py; tool.html is the manual tool.
Only the webapp/ folder and the experiment's own pictures are served. Measurements sent by the phone are saved in recordings/ as .wav plus a .json with
the settings, readable by sonar0d.py analyse. Stop with Ctrl+C."""
import http.server, json, re, shutil, socket, ssl, subprocess, sys, threading
from datetime import datetime
from functools import partial
from pathlib import Path
from urllib.parse import unquote
import experiment
ROOT = Path(__file__).resolve().parent; PORT = 8443; REC = ROOT/"recordings"; LOCK = threading.Lock(); DATA = ROOT/"datasets"; DLOCK = threading.Lock()
MAX_BYTES, MAX_FILES = 5_000_000, 2000                     # anyone on the Wi-Fi can reach this page, so keep limits
def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try: s.connect(("192.0.2.1", 9)); return s.getsockname()[0]        # picks the outgoing interface; sends nothing
    except OSError: return "127.0.0.1"
    finally: s.close()
ip = sys.argv[1] if len(sys.argv) > 1 else lan_ip()
crt = ROOT/".cert"; crt.mkdir(mode=0o700, exist_ok=True); pem = crt/f"{ip}.pem"
if not pem.exists():
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "365", "-keyout", str(pem), "-out", str(crt/"c"), "-subj", "/CN=phone-sonar",
                    "-addext", f"subjectAltName=IP:{ip},DNS:localhost"], check=True, capture_output=True)
    pem.write_text(pem.read_text()+(crt/"c").read_text()); (crt/"c").unlink(); pem.chmod(0o600)
class H(http.server.SimpleHTTPRequestHandler):
    timeout = 30
    def reply(self, code, text):
        b = text.encode(); self.send_response(code); self.send_header("Content-Type", "text/plain; charset=utf-8"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def send(self, code, kind, b):
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/state": return self.send(200, "application/json", json.dumps(experiment.current()).encode())
        if self.path == "/dataset-config": return self.send(200, "application/json", json.dumps(experiment.dataset_config()).encode())
        m = re.fullmatch(r"/picture\?([0-9]+o(?:-clean)?)", self.path); f = ROOT/"experiment/layout.png" if self.path == "/layout.png" else ROOT/f"scans/{m[1]}-phone.png" if m else None
        if f: return self.send(200, "image/png", f.read_bytes()) if f.exists() else self.reply(404, "no picture yet")
        super().do_GET()
    def do_next(self):
        try: n = int(self.headers.get("Content-Length") or 0); info = json.loads(unquote(self.headers.get("X-Info", "{}")))
        except ValueError: return self.reply(400, "bad request")
        if not 0 <= n <= MAX_BYTES or not isinstance(info, dict): return self.reply(413, "recording too large")
        data = self.rfile.read(n)
        if len(data) != n: return self.reply(400, "incomplete")
        if n and sum(1 for _ in REC.glob("*.wav")) >= MAX_FILES: return self.reply(507, "recordings folder is full")
        try: d = experiment.advance(info, data)
        except ValueError as e: return self.reply(400, str(e))
        self.send(200, "application/json", json.dumps(d).encode())
    def do_dataset(self):
        """One numbered piece of a handheld recording. Sending a piece twice is harmless."""
        m = re.fullmatch(r"/dataset\?id=(\d{8}-\d{6})&n=(\d{1,3})(&last=1)?", self.path)
        try: n = int(self.headers.get("Content-Length", ""))
        except ValueError: n = -1
        if not m or not 4 < n <= 24_000_000: return self.reply(400, "bad piece")
        d = DATA/m[1]; raw = d/"raw"
        if not raw.exists() and (sum(1 for _ in DATA.glob("*")) >= 200 or shutil.disk_usage(ROOT).free < 10e9): return self.reply(507, "The computer has no room for more recordings.")
        data = self.rfile.read(n)
        if len(data) != n: return self.reply(500, "incomplete")
        raw.mkdir(parents=True, exist_ok=True); f = raw/f"{int(m[2]):05d}.bin"; t = raw/f"{f.name}.{threading.get_ident()}.tmp"; t.write_bytes(data); t.replace(f)
        if not m[3]: return self.send(200, "application/json", b"{}")
        with DLOCK:
            p = subprocess.run([sys.executable, str(ROOT/"dataset.py"), "check", m[1]], capture_output=True, text=True)
            try: res = json.loads(p.stdout.splitlines()[-1])
            except (ValueError, IndexError): print("dataset check failed:", p.stderr[-600:], flush=True); res = dict(ok=False, lines=["All data has arrived."], advice="The automatic check failed. The recording is saved; tell Claude.")
            if res.get("clipped", 0) > 1e-5: experiment.dataset_quieter(m[1])
        print("dataset", m[1], res["lines"], res["advice"], flush=True); self.send(200, "application/json", json.dumps(res).encode())
    def do_POST(self):
        self.close_connection = True
        if self.path == "/next": return self.do_next()
        if self.path.startswith("/dataset?"): return self.do_dataset()
        if self.path != "/upload": return self.reply(404, "unknown address")
        try: n = int(self.headers.get("Content-Length", "")); info = json.loads(unquote(self.headers.get("X-Info", "{}")))
        except ValueError: return self.reply(400, "bad request")
        if not 44 < n <= MAX_BYTES or not isinstance(info, dict): return self.reply(413, "recording too large or empty")
        data = self.rfile.read(n)
        if len(data) != n or data[:4] != b"RIFF" or data[8:12] != b"WAVE": return self.reply(400, "not a WAV recording")
        label = re.sub(r"[^A-Za-z0-9.]+", "-", str(info.get("label", ""))).strip("-.")[:40]
        with LOCK:
            REC.mkdir(exist_ok=True)
            if sum(1 for _ in REC.glob("*.wav")) >= MAX_FILES: return self.reply(507, "recordings folder is full")
            name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]+(f"-{label}" if label else "")
            (REC/f"{name}.wav").write_bytes(data); (REC/f"{name}.json").write_text(json.dumps(info, indent=1))
        print("saved", f"recordings/{name}.wav", flush=True); self.reply(200, f"{name}.wav")
    def end_headers(self): self.send_header("Cache-Control", "no-store"); super().end_headers()
srv = http.server.ThreadingHTTPServer((ip, PORT), partial(H, directory=str(ROOT/"webapp")))
c = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); c.load_cert_chain(pem); srv.socket = c.wrap_socket(srv.socket, server_side=True, do_handshake_on_connect=False)   # a stalled phone must not block others
print(f"On the phone (same Wi-Fi) open:  https://{ip}:{PORT}\nThe browser will warn that the certificate is unknown: that is expected, it was made by this script. Ctrl+C stops.", flush=True)
try: srv.serve_forever()
except KeyboardInterrupt: pass
