"""Start everything with one command: `python start_all.py`.

Builds the dashboard, starts the app (with the daily scheduler: 08:30 data, 09:00 forecast, 09:20 update, 19:00 learning),
opens it in this PC's browser, and prints a link with a secret key for your phone on the same Wi-Fi.
Ctrl+C stops it. Developers: `python start_all.py --dev` runs the Vite dev server with live reload (this PC only).
Uses the project's .venv for the backend and installs frontend packages on first run.
"""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
API_PORT = 8000
UI_PORT = 5173
IS_WINDOWS = os.name == "nt"


def venv_python() -> Path:
    exe = ROOT / ".venv" / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")
    if not exe.exists():
        sys.exit("No .venv found. Run setup_windows.bat first.")
    return exe


def npm() -> str:
    exe = shutil.which("npm.cmd" if IS_WINDOWS else "npm") or shutil.which("npm")
    if not exe:
        sys.exit("npm not found. Install Node.js 20+ LTS.")
    return exe


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_for(url: str, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def spawn(cmd: list[str], cwd: Path) -> subprocess.Popen:
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if IS_WINDOWS else 0
    return subprocess.Popen(cmd, cwd=cwd, creationflags=flags, start_new_session=not IS_WINDOWS)


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if IS_WINDOWS:
        # npm starts node as a child process; kill the whole tree.
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def lan_ip() -> str:
    """This PC's address on the home network (no data is sent; UDP connect only picks the outgoing interface)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def run_for_phone(args) -> None:
    """Build the dashboard once and serve it from the API on all network interfaces, so a phone on the same Wi-Fi
    can open it. Other devices need the secret key in the printed link (IMI_LAN_TOKEN); use on a trusted home network."""
    if port_in_use(API_PORT):
        sys.exit(f"Port {API_PORT} is already in use. Stop the other server first.")
    python, npm_exe = venv_python(), npm()
    if not (FRONTEND / "node_modules").exists():
        subprocess.run([npm_exe, "install"], cwd=FRONTEND, check=True)
    print("Building the dashboard...")
    subprocess.run([npm_exe, "run", "build"], cwd=FRONTEND, check=True)
    # A fresh secret for this run: devices on the Wi-Fi need it (it is in the printed phone link); this PC does not.
    import secrets
    token = secrets.token_urlsafe(16)
    os.environ["IMI_LAN_TOKEN"] = token
    # --reload: when the backend code is updated the server restarts by itself (same key), so new features work
    # without stopping start_all.py. A job running at that moment (e.g. training) is interrupted and can be re-run.
    proc = spawn([str(python), "-m", "uvicorn", "app.main:app", "--app-dir", "backend",
                  "--host", "0.0.0.0", "--port", str(API_PORT), "--reload", "--reload-dir", "backend/app"], ROOT)
    try:
        if not wait_for(f"http://127.0.0.1:{API_PORT}/api/health", 60):
            sys.exit("API did not start within 60 s; see the output above.")
        ip = lan_ip()
        print(f"\n  On this PC:  http://127.0.0.1:{API_PORT}"
              f"\n  On your phone (same Wi-Fi), open exactly this link: http://{ip}:{API_PORT}/?token={token}"
              "\n  (The key in the link keeps other devices on the Wi-Fi out. Do not share it.)"
              "\n  If the phone cannot open it, allow Python through Windows Firewall for Private networks."
              "\n  Keep this window open. Press Ctrl+C to stop.\n", flush=True)
        if not args.no_browser:
            webbrowser.open(f"http://127.0.0.1:{API_PORT}")
        while proc.poll() is None:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        stop(proc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-browser", action="store_true", help="don't open the dashboard")
    parser.add_argument("--dev", action="store_true",
                        help="developer mode: Vite dev server with live reload on :5173, this PC only")
    parser.add_argument("--phone", action="store_true", help="(default now; kept for old shortcuts)")
    args = parser.parse_args()
    if not args.dev:
        return run_for_phone(args)

    for port, name in ((API_PORT, "API"), (UI_PORT, "dashboard")):
        if port_in_use(port):
            sys.exit(f"Port {port} ({name}) is already in use. Stop the other server "
                     "(or the Docker container) first.")

    python, npm_exe = venv_python(), npm()
    if not (FRONTEND / "node_modules").exists():
        print("Installing frontend packages...")
        subprocess.run([npm_exe, "install"], cwd=FRONTEND, check=True)

    procs = [spawn([str(python), "-m", "uvicorn", "app.main:app", "--app-dir", "backend",
                    "--host", "127.0.0.1", "--port", str(API_PORT)], ROOT)]
    try:
        if not wait_for(f"http://127.0.0.1:{API_PORT}/api/health", 60):
            sys.exit("API did not start within 60 s; see the output above.")
        # Start the dashboard only once the API answers, so its proxy has a target.
        procs.append(spawn([npm_exe, "run", "dev", "--", "--port", str(UI_PORT), "--strictPort"],
                           FRONTEND))
        if not wait_for(f"http://127.0.0.1:{UI_PORT}", 60):
            sys.exit("Dashboard did not start within 60 s; see the output above.")
        print(f"\n  Dashboard: http://127.0.0.1:{UI_PORT}"
              f"\n  API docs:  http://127.0.0.1:{API_PORT}/docs"
              "\n  Press Ctrl+C to stop both.\n", flush=True)
        if not args.no_browser:
            webbrowser.open(f"http://127.0.0.1:{UI_PORT}")
        while all(p.poll() is None for p in procs):
            time.sleep(1)
        print("A server exited; stopping the other.")
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        for p in procs:
            stop(p)


if __name__ == "__main__":
    main()
