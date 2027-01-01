"""Локальный сайт Crowply: раздаёт страницу и запускает UCI-движки с этого компьютера.

Запуск: python server.py [порт]. Нужен только Python 3.8+, без дополнительных пакетов.
Сервер доступен только с этого компьютера и запускает лишь движки из папки engines.
"""
import http.server
import json
import os
import queue
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SITE, ENGINES = ROOT / "site", ROOT / "engines"
TOKEN = secrets.token_urlsafe(24)
MAX_UPLOAD = 1 << 30
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml",
        ".wasm": "application/wasm", ".woff2": "font/woff2", ".bin": "application/octet-stream", ".txt": "text/plain; charset=utf-8"}
sessions = {}
lock = threading.Lock()


class Engine:
    """Процесс движка; строки его вывода складываются в очередь."""

    def __init__(self, path):
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        self.lines = queue.Queue()
        self.process = subprocess.Popen([str(path)], cwd=str(path.parent), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1, **flags)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            self.lines.put(line.strip())
        self.lines.put(None)

    def send(self, line):
        self.process.stdin.write(line.replace("\n", " ").replace("\r", " ") + "\n")
        self.process.stdin.flush()

    def close(self):
        try:
            self.send("quit")
            self.process.wait(1)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait()
        finally:
            try:
                self.process.stdin.close()
            except OSError:
                pass


def check(path):
    """Возвращает имя движка или бросает ValueError, если это не UCI-движок."""
    try:
        engine = Engine(path)
    except OSError as e:
        raise ValueError(f"файл не запускается: {e.strerror or e}")
    name, deadline = path.stem, time.time() + 15
    try:
        engine.send("uci")
        while True:
            line = engine.lines.get(timeout=max(0.01, deadline - time.time()))
            if line is None:
                raise ValueError("программа сразу закрылась")
            if line.startswith("id name "):
                name = line[8:]
            if line == "uciok":
                return name
    except queue.Empty:
        raise ValueError("программа не отвечает по протоколу UCI")
    except OSError:
        raise ValueError("программа сразу закрылась")
    finally:
        engine.close()


def registry():
    """engines/<папка>/engine.json хранит имя движка и его файл."""
    found = []
    for meta in sorted(ENGINES.glob("*/engine.json")):
        try:
            data = json.loads(meta.read_text("utf-8"))
            path = meta.parent / Path(data["file"]).name
            if path.is_file():
                found.append({"id": meta.parent.name, "name": data["name"], "path": path})
        except (OSError, ValueError, KeyError):
            continue
    return found


def register(path):
    if os.name != "nt":
        path.chmod(0o755)
    name = check(path)
    (path.parent / "engine.json").write_text(json.dumps({"name": name, "file": path.name}, ensure_ascii=False), "utf-8")
    return {"id": path.parent.name, "name": name}


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, code, body, kind="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def trusted(self):
        # Чужие сайты не должны управлять движками: проверяются адрес, источник и секрет.
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin in {"http://" + h for h in hosts})

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        if not self.trusted():
            return self.reply(403, {"error": "доступ запрещён"})
        if url.path == "/api/hello":
            return self.reply(200, {"token": TOKEN, "engines": [{"id": e["id"], "name": e["name"]} for e in registry()]})
        if url.path == "/api/stream":
            args = dict(urllib.parse.parse_qsl(url.query))
            engine = sessions.get(args.get("session"))
            if not secrets.compare_digest(args.get("token", ""), TOKEN) or not engine:
                return self.reply(403, {"error": "нет такого сеанса"})
            return self.stream(args["session"], engine)
        name = urllib.parse.unquote(url.path).lstrip("/") or "index.html"
        path = SITE / name
        if "/" in name or "\\" in name or name.startswith(".") or not path.is_file():
            return self.reply(404, {"error": "не найдено"})
        self.reply(200, path.read_bytes(), MIME.get(path.suffix, "application/octet-stream"))

    def stream(self, session, engine):
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while True:
                try:
                    line = engine.lines.get(timeout=5)
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")  # заодно замечаем закрытую вкладку
                    continue
                if line is None:
                    break
                self.wfile.write(f"data: {line}\n\n".encode())
        except OSError:
            pass
        finally:
            with lock:
                sessions.pop(session, None)
            engine.close()

    def do_POST(self):
        url = urllib.parse.urlsplit(self.path)
        size = int(self.headers.get("Content-Length") or 0)
        if not self.trusted() or not secrets.compare_digest(self.headers.get("X-Token", ""), TOKEN) or not 0 <= size <= MAX_UPLOAD:
            self.close_connection = True
            return self.reply(403, {"error": "доступ запрещён"})
        try:
            if url.path == "/api/upload":
                return self.reply(200, self.upload(dict(urllib.parse.parse_qsl(url.query)), size))
            data = json.loads(self.rfile.read(size) or b"{}")
            if url.path == "/api/start":
                path = next((e["path"] for e in registry() if e["id"] == data.get("engine")), None)
                if not path:
                    raise ValueError("движок не найден")
                session = secrets.token_hex(8)
                engine = Engine(path)
                with lock:
                    sessions[session] = engine
                return self.reply(200, {"session": session})
            engine = sessions.get(data.get("session"))
            if not engine:
                raise ValueError("движок уже закрыт")
            if url.path == "/api/send":
                engine.send(str(data["line"]))
            elif url.path == "/api/close":
                engine.close()
            else:
                raise ValueError("неизвестная команда")
            self.reply(200, {})
        except (ValueError, KeyError, OSError) as e:
            self.reply(400, {"error": str(e)})

    def upload(self, args, size):
        name = re.sub(r"[^\w.\- ()+]", "_", Path(args.get("name", "").replace("\\", "/")).name).lstrip(".")
        batch = re.sub(r"\W", "", args.get("batch", ""))
        folder, left = ENGINES / batch, size
        try:
            if not name or not batch or name == "engine.json":
                raise ValueError("неподходящее имя файла")
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / name, "wb") as out:
                while left:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        raise ValueError("загрузка прервалась")
                    out.write(chunk)
                    left -= len(chunk)
            return {"engine": register(folder / name)} if args.get("main") == "1" else {}
        except ValueError:
            self.close_connection = left > 0
            if batch:
                shutil.rmtree(folder, ignore_errors=True)
            raise


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    # В Windows повторное использование адреса пустило бы второй сервер на тот же порт.
    allow_reuse_address = os.name != "nt"


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    own = ENGINES / "crowply" / ("Crowply.exe" if os.name == "nt" else "crowply")
    if own.is_file() and not (own.parent / "engine.json").exists():
        try:
            register(own)
        except ValueError as e:
            print("Crowply:", e)
    for candidate in range(port, port + 20):
        try:
            server = Server(("127.0.0.1", candidate), Handler)
            break
        except OSError:
            continue
    else:
        sys.exit("Нет свободного порта")
    address = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Crowply работает: {address}\nЧтобы остановить, закрой это окно или нажми Ctrl+C.", flush=True)
    if "CROWPLY_NO_BROWSER" not in os.environ:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for engine in list(sessions.values()):
            engine.close()


if __name__ == "__main__":
    main()
