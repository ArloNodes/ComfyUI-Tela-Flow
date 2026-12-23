"""Managed lifecycle for local `tela serve` daemon and `tela render` CLI calls."""

from __future__ import annotations

import atexit
import collections
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .tela_client import get_comfy_models_dir, json_request

PLUGIN_ROOT = Path(__file__).resolve().parent


def find_tela_executable(override: str = "") -> str:
    """Locate `tela.exe` / `tela` binary across override, env, plugin `.runtime/`, and PATH."""
    candidates: list[Path] = []
    if override and override.strip():
        value = override.strip().strip('"')
        path = Path(value).expanduser()
        if not path.is_file() and path.name == value:
            path = Path(shutil.which(value) or value)
        if not path.is_file():
            raise FileNotFoundError(f"Tela executable not found: {path}")
        return str(path.resolve())
    env_bin = os.environ.get("TELA_EXECUTABLE", "").strip()
    if env_bin:
        candidates.append(Path(env_bin.strip('"')).expanduser())

    exe_name = "tela.exe" if sys.platform == "win32" else "tela"

    # Check plugin-local .runtime directories (newest version first)
    runtime_dir = PLUGIN_ROOT / ".runtime"
    if runtime_dir.is_dir():
        found_bins = sorted(runtime_dir.rglob(exe_name), reverse=True)
        candidates.extend(found_bins)

    # Check standard user install location (~/.tela/bin)
    candidates.append(Path.home() / ".tela" / "bin" / exe_name)

    for cand in candidates:
        if cand.is_file():
            return str(cand.resolve())

    on_path = shutil.which(exe_name) or shutil.which("tela")
    if on_path:
        return str(Path(on_path).resolve())

    raise FileNotFoundError(
        "Could not locate `tela` executable. Install Tela (v0.5.22+) into "
        f"`{runtime_dir}` or add `tela` to PATH, or set `TELA_EXECUTABLE`."
    )


def build_tela_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    models_dir = get_comfy_models_dir()
    if models_dir and not env.get("COMFYUI_MODELS"):
        env["COMFYUI_MODELS"] = models_dir
    if extra_env:
        env.update(extra_env)
    return env


class TelaServerManager:
    """Thread-safe singleton manager for a warm local `tela serve` process."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[str] | None = None
        self._fingerprint: tuple[Any, ...] | None = None
        self._base_url: str = ""
        self._log_lock = threading.Lock()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=60)
        self._reader_thread: threading.Thread | None = None
        atexit.register(self.stop)

    def _drain_output(self, proc: subprocess.Popen[str], tail: collections.deque[str]) -> None:
        stream = proc.stdout
        if stream is None:
            return
        try:
            with stream:
                for line in stream:
                    with self._log_lock:
                        tail.append(line.rstrip())
        except (OSError, ValueError):
            pass

    def _is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def get_recent_logs(self, max_lines: int = 20) -> str:
        with self._log_lock:
            return "\n".join(list(self._stderr_tail)[-max_lines:])

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
            if proc is None:
                return
            # Keep ownership until the OS confirms exit, even if termination fails.
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=8.0)
                except (OSError, subprocess.TimeoutExpired):
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=3.0)

            reader = self._reader_thread
            if reader is not None and reader.ident is not None:
                # The reader owns the pipe. Closing it here can block on a read
                # if another process inherited the write handle.
                reader.join(timeout=2.0)
            elif proc.stdout is not None:
                proc.stdout.close()
            self._reader_thread = None
            self._proc = None
            self._fingerprint = None
            self._base_url = ""

    @property
    def active_url(self) -> str:
        with self._lock:
            return self._base_url if self._is_alive() else ""

    def free_vram(self, base_url: str = "", api_key: str = "") -> dict[str, Any]:
        with self._lock:
            target = (base_url or self.active_url).rstrip("/")
            if not target:
                return {"status": "idle", "message": "No active Tela server"}
            return json_request(f"{target}/free", method="POST", payload={}, api_key=api_key, timeout=60.0)

    def ensure_server(
        self,
        *,
        executable: str,
        port: int,
        checkpoint: str,
        text_encoder: str = "",
        video_vae: str = "",
        image_vae: str = "",
        lora_spec: str = "",
        quant_dit: str = "int8",
        quant_text: str = "int8",
        vram_budget: str = "auto",
        latent_upscaler_spec: str = "",
        startup_timeout_s: float = 240.0,
    ) -> dict[str, Any]:
        """Start or reuse a warm `tela serve` matching the requested configuration."""
        fingerprint = (
            executable,
            int(port),
            checkpoint,
            text_encoder,
            video_vae,
            image_vae,
            lora_spec,
            quant_dit,
            quant_text,
            vram_budget,
            latent_upscaler_spec,
        )
        base_url = f"http://127.0.0.1:{int(port)}"

        with self._lock:
            if self._is_alive() and self._fingerprint == fingerprint:
                try:
                    health = json_request(f"{base_url}/health", method="GET", timeout=5.0)
                    return {
                        "server_url": base_url,
                        "managed": True,
                        "reused": True,
                        "executable": executable,
                        "checkpoint": checkpoint,
                        "vram_budget": vram_budget,
                        "health": health,
                    }
                except Exception:
                    # Existing process is unresponsive; restart cleanly.
                    self.stop()

            # Config changed or no active server: stop previous managed daemon first.
            if self._proc is not None:
                self.stop()

            # A different listener could answer /health before our child fails to bind.
            with socket.socket() as probe:
                probe.settimeout(0.5)
                if probe.connect_ex(("127.0.0.1", int(port))) == 0:
                    raise RuntimeError(f"Port {port} is already in use. Choose another port or set external_url.")

            cmd: list[str] = [executable, "serve", "--port", str(int(port)), "--allow-local-paths"]
            if checkpoint:
                cmd.extend(["--checkpoint", checkpoint])
            if text_encoder:
                cmd.extend(["--text-encoder", text_encoder])
            if video_vae:
                cmd.extend(["--video-vae", video_vae])
            if image_vae:
                cmd.extend(["--image-vae", image_vae])
            if quant_dit and quant_dit != "auto":
                cmd.extend(["--quant", f"dit={quant_dit}"])
            if quant_text and quant_text != "auto":
                cmd.extend(["--quant", f"text={quant_text}"])
            if lora_spec:
                cmd.extend(["--lora", lora_spec])
            if vram_budget and vram_budget != "auto":
                cmd.extend(["--vram-budget", vram_budget])
            if latent_upscaler_spec:
                cmd.extend(["--latent-upscaler", latent_upscaler_spec])

            with self._log_lock:
                self._stderr_tail = collections.deque(maxlen=60)
            creationflags = 0
            if sys.platform == "win32":
                creationflags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP

            env = build_tela_env()
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                cwd=str(Path(executable).parent),
                creationflags=creationflags,
            )
            self._proc = proc
            self._fingerprint = fingerprint
            self._base_url = base_url
            try:
                self._reader_thread = threading.Thread(
                    target=self._drain_output, args=(proc, self._stderr_tail), daemon=True
                )
                self._reader_thread.start()

                # Wait until `/readyz` responds 200 (weights loaded), falling back to `/health` if 404
                deadline = time.monotonic() + float(startup_timeout_s)
                last_err: Exception | None = None
                use_health_fallback = False
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        code = proc.returncode
                        self.stop()
                        logs = self.get_recent_logs(30)
                        raise RuntimeError(
                            f"`tela serve` exited prematurely with code {code}.\n"
                            f"Command: {' '.join(cmd)}\nLogs:\n{logs}"
                        )
                    try:
                        remaining = max(0.01, deadline - time.monotonic())
                        probe_path = "/health" if use_health_fallback else "/readyz"
                        health = json_request(f"{base_url}{probe_path}", method="GET", timeout=min(3.0, remaining))
                        if proc.poll() is not None:
                            continue
                        return {
                            "server_url": base_url,
                            "managed": True,
                            "reused": False,
                            "executable": executable,
                            "checkpoint": checkpoint,
                            "vram_budget": vram_budget,
                            "health": health,
                        }
                    except Exception as exc:
                        if not use_health_fallback and "HTTP 404" in str(exc):
                            use_health_fallback = True
                            continue
                        last_err = exc
                        time.sleep(max(0.0, min(0.4, deadline - time.monotonic())))

                self.stop()
                logs = self.get_recent_logs(30)
                raise RuntimeError(
                    f"Timed out waiting for `tela serve` on {base_url} ({last_err}).\nLogs:\n{logs}"
                )

            except BaseException:
                self.stop()
                raise

    def run_upscale_cli(
        self,
        *,
        executable: str,
        input_path: str,
        output_path: str,
        upscaler_spec: str,
        vram_budget: str = "auto",
        timeout_s: float = 1800.0,
    ) -> dict[str, Any]:
        """Run standalone `tela render -i <in> --upscaler <spec> -o <out>`."""
        cmd: list[str] = [
            executable,
            "render",
            "-i",
            input_path,
            "--upscaler",
            upscaler_spec,
            "-o",
            output_path,
        ]
        if vram_budget and vram_budget != "auto":
            cmd.extend(["--vram-budget", vram_budget])

        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        with self._lock:
            # Serialize VRAM release and rendering against restarts and other renders.
            if self._is_alive():
                try:
                    self.free_vram()
                except RuntimeError:
                    pass
            t0 = time.perf_counter()
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=build_tela_env(),
                cwd=str(Path(executable).parent),
                timeout=timeout_s,
                creationflags=creationflags,
            )
        elapsed_s = round(time.perf_counter() - t0, 2)
        if proc.returncode != 0:
            tail = "\n".join(proc.stdout.splitlines()[-30:])
            raise RuntimeError(f"`tela render --upscaler` failed (exit {proc.returncode}):\n{tail}")
        return {"elapsed_s": elapsed_s, "command": cmd, "log_tail": "\n".join(proc.stdout.splitlines()[-10:])}


SERVER_MANAGER = TelaServerManager()

