from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def test_module_entrypoint_starts_tokenized_loopback_api(tmp_path: Path) -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = int(listener.getsockname()[1])
    token = "module-entrypoint-test-token"
    environment = {
        **os.environ,
        "DUB_API_HOST": "127.0.0.1",
        "DUB_API_PORT": str(port),
        "DUB_API_TOKEN": token,
        "DUB_REQUIRE_API_TOKEN": "true",
        "DUB_DATA_ROOT": str(tmp_path / "projects"),
        "DUB_DATABASE_PATH": str(tmp_path / "projects" / "app.sqlite3"),
        "DUB_MODEL_MANIFEST": str(Path("models/manifest.lock.json").resolve()),
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "apps.api.main"],
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 10
        status = None
        while time.monotonic() < deadline and process.poll() is None:
            try:
                with urlopen(
                    Request(
                        f"http://127.0.0.1:{port}/api/health",
                        headers={"Authorization": f"Bearer {token}"},
                    ),
                    timeout=0.5,
                ) as response:
                    status = response.status
                    break
            except (HTTPError, URLError, TimeoutError):
                time.sleep(0.05)
        assert status == 200
        try:
            urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1)
        except HTTPError as exc:
            assert exc.code == 401
        else:
            raise AssertionError("unauthenticated API request unexpectedly succeeded")
    finally:
        if process.poll() is None:
            process.terminate()
        process.wait(timeout=5)
