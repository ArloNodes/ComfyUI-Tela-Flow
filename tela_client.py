"""Zero-dependency HTTP, media codec, and ComfyUI path helpers for ComfyUI-Tela-Flow."""

from __future__ import annotations

import base64
import http.client
import io
import json
import mimetypes
import os
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any

DEFAULT_SERVER_URL = "http://127.0.0.1:8765"
RETRY_BUDGET_S = 30.0
RETRY_BACKOFF_INITIAL_S = 0.25
RETRY_BACKOFF_MAX_S = 2.0

_ORIG_URLOPEN = urllib.request.urlopen
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def is_loopback(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def http_request(
    url: str,
    method: str = "GET",
    body: bytes | None = None,
    content_type: str | None = None,
    api_key: str = "",
    timeout: float = 600.0,
    retry_budget_s: float = 0.0,
) -> tuple[int, bytes]:
    headers: dict[str, str] = {}
    if content_type:
        headers["Content-Type"] = content_type

    deadline = time.monotonic() + float(retry_budget_s)
    delay_s = RETRY_BACKOFF_INITIAL_S
    opener = (
        _NO_PROXY_OPENER.open
        if (is_loopback(url) and urllib.request.urlopen is _ORIG_URLOPEN)
        else urllib.request.urlopen
    )

    while True:
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        if api_key:
            req.add_unredirected_header("Authorization", f"Bearer {api_key}")
        try:
            with opener(req, timeout=timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            with exc:
                try:
                    detail = exc.read(4096).decode("utf-8", errors="replace")
                except (OSError, http.client.HTTPException):
                    detail = ""
            detail = detail or str(exc.reason)
            raise RuntimeError(f"tela serve HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, OSError, TimeoutError, http.client.HTTPException) as exc:
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0.0:
                reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                raise RuntimeError(f"tela serve unreachable at {url}: {reason}") from exc
            time.sleep(min(delay_s, remaining_s))
            delay_s = min(delay_s * 2.0, RETRY_BACKOFF_MAX_S)


def json_request(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    api_key: str = "",
    timeout: float = 600.0,
    retry_budget_s: float = 0.0,
) -> dict[str, Any]:
    raw = json.dumps(payload).encode("utf-8") if payload is not None else None
    _, data = http_request(
        url,
        method=method,
        body=raw,
        content_type="application/json" if raw is not None else None,
        api_key=api_key,
        timeout=timeout,
        retry_budget_s=retry_budget_s,
    )
    if not data:
        return {}
    try:
        result = json.loads(data.decode("utf-8"))
    except ValueError as exc:
        raise RuntimeError(f"Invalid JSON from {url}") from exc
    if not isinstance(result, dict):
        raise RuntimeError(f"Expected a JSON object from {url}")
    return result


def delete_video_job(base_url: str, job_id: str, api_key: str = "") -> None:
    try:
        http_request(f"{base_url}/v1/videos/{job_id}", method="DELETE", api_key=api_key, timeout=10.0)
    except Exception:
        pass


def to_numpy(tensor: Any) -> Any:
    if not hasattr(tensor, "detach"):
        return tensor
    return tensor.detach().float().cpu().numpy()


def tensor_to_png_bytes(image_tensor: Any, frame_index: int = 0) -> bytes:
    import numpy as np
    from PIL import Image

    if image_tensor.ndim == 4:
        if not 0 <= frame_index < image_tensor.shape[0]:
            raise ValueError(f"Missing IMAGE frame {frame_index}")
        image_tensor = image_tensor[frame_index]
    arr = to_numpy(image_tensor)
    if arr.ndim != 3 or arr.shape[-1] not in (1, 3, 4):
        raise ValueError(f"Expected IMAGE [B,H,W,C] or [H,W,C], got {arr.shape}")
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]
    rgb = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def tensor_to_data_uri(image_tensor: Any, frame_index: int = 0) -> str:
    return "data:image/png;base64," + base64.b64encode(tensor_to_png_bytes(image_tensor, frame_index)).decode("ascii")


def file_to_data_uri(path_or_uri: str, default_mime: str = "video/mp4") -> str:
    text = path_or_uri.strip()
    if text.startswith("data:"):
        return text
    mime, _ = mimetypes.guess_type(text)
    if not mime:
        mime = default_mime
    with open(Path(text).expanduser(), "rb") as fp:
        raw = fp.read()
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def audio_to_data_uri(audio_dict: dict[str, Any]) -> str:
    import numpy as np

    if not isinstance(audio_dict, dict) or "waveform" not in audio_dict or "sample_rate" not in audio_dict:
        raise ValueError("AUDIO input must be a dict with 'waveform' and 'sample_rate'")
    wav = to_numpy(audio_dict["waveform"])
    sr = int(audio_dict["sample_rate"])
    if sr <= 0 or not wav.size:
        raise ValueError("AUDIO requires a positive sample rate and nonempty waveform")
    if wav.ndim == 3:
        wav = wav[0]
    if wav.ndim == 1:
        wav = np.stack([wav, wav], axis=0)
    if wav.ndim != 2 or wav.shape[0] < 1:
        raise ValueError(f"AUDIO waveform must be [B, C, S] or [C, S], got shape {wav.shape}")
    if wav.shape[0] == 1:
        wav = np.repeat(wav, 2, axis=0)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    interleaved = np.clip(wav.T, -1.0, 1.0)
    pcm16 = (interleaved * 32767.0).round().astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def png_bytes_to_tensor(png_bytes: bytes) -> Any:
    import numpy as np
    import torch
    from PIL import Image

    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]


def decode_mp4_to_tensors(mp4_path: str) -> tuple[Any, dict[str, Any]]:
    import numpy as np
    import torch

    abs_path = os.path.abspath(mp4_path)
    frames: list[Any] = []
    audio_chunks: list[Any] = []
    audio_sr = 32000

    try:
        import av

        with av.open(abs_path) as container:
            v_stream = container.streams.video[0] if container.streams.video else None
            a_stream = container.streams.audio[0] if container.streams.audio else None
            resampler = None
            if a_stream is not None:
                audio_sr = int(a_stream.rate or 32000)
                resampler = av.AudioResampler(format="fltp", layout="stereo", rate=audio_sr)
            streams = [s for s in (v_stream, a_stream) if s is not None]
            if streams:
                for packet in container.demux(streams):
                    if v_stream is not None and packet.stream == v_stream:
                        for frame in packet.decode():
                            frames.append(frame.to_ndarray(format="rgb24").astype(np.float32) / 255.0)
                    elif a_stream is not None and packet.stream == a_stream and resampler is not None:
                        for aframe in packet.decode():
                            for resampled in resampler.resample(aframe):
                                audio_chunks.append(resampled.to_ndarray())
            if resampler is not None and audio_chunks:
                for resampled in resampler.resample(None):
                    audio_chunks.append(resampled.to_ndarray())
    except ImportError:
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=p=0:s=x",
                abs_path,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = [ln.strip() for ln in probe.stdout.splitlines() if ln.strip()]
        if not lines or "x" not in lines[0]:
            raise RuntimeError(f"ffprobe could not determine dimensions for {abs_path}")
        w, h = [int(x) for x in lines[0].split("x", 1)]
        if w <= 0 or h <= 0:
            raise RuntimeError(f"invalid video dimensions {w}x{h} for {abs_path}")
        vid_raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", abs_path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True,
            check=True,
        ).stdout
        frame_bytes = w * h * 3
        n_frames = len(vid_raw) // frame_bytes
        if n_frames > 0:
            arr = np.frombuffer(vid_raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, h, w, 3)
            frames = [arr.astype(np.float32) / 255.0]
        aud_proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", abs_path, "-f", "f32le", "-ar", str(audio_sr), "-ac", "2", "-"],
            capture_output=True,
            check=False,
        )
        if aud_proc.returncode == 0 and aud_proc.stdout:
            n_samp = len(aud_proc.stdout) // 8
            if n_samp > 0:
                inter = np.frombuffer(aud_proc.stdout[: n_samp * 8], dtype=np.float32).reshape(n_samp, 2)
                audio_chunks.append(inter.T)

    if not frames:
        raise RuntimeError(f"decoded 0 video frames from {abs_path}")
    if len(frames) == 1 and frames[0].ndim == 4:
        images = torch.from_numpy(frames[0])
    else:
        images = torch.from_numpy(np.stack(frames, axis=0))

    if audio_chunks:
        cat = np.concatenate(audio_chunks, axis=1).astype(np.float32)
        if cat.shape[0] == 1:
            cat = np.repeat(cat, 2, axis=0)
        waveform = torch.from_numpy(cat[:2])[None, ...]
    else:
        waveform = torch.zeros((1, 2, 0), dtype=torch.float32)

    return images, {"waveform": waveform, "sample_rate": audio_sr}


def get_comfy_models_dir() -> str:
    try:
        import folder_paths

        return str(Path(folder_paths.models_dir).resolve())
    except Exception:
        return os.environ.get("COMFYUI_MODELS", "")


def get_comfy_output_dir() -> str:
    try:
        import folder_paths

        return str(Path(folder_paths.get_output_directory()).resolve())
    except Exception:
        return str(Path.cwd() / "output")


def list_comfy_models(folder_name: str, extra_head: list[str] | None = None) -> list[str]:
    items: list[str] = list(extra_head or [])
    try:
        import folder_paths

        found = folder_paths.get_filename_list(folder_name)
        for name in found:
            if name not in items:
                items.append(name)
    except Exception:
        pass
    return items if items else ["none"]


def resolve_comfy_model_path(folder_name: str, name: str) -> str:
    cleaned = (name or "").strip()
    if not cleaned or cleaned.lower() in ("none", "auto", "off"):
        return ""
    path = Path(cleaned).expanduser()
    if path.is_absolute():
        return str(path.resolve())
    try:
        import folder_paths

        full = folder_paths.get_full_path(folder_name, cleaned)
        if full:
            return str(Path(full).resolve())
    except Exception:
        pass
    return str(path.resolve()) if path.is_file() else cleaned

