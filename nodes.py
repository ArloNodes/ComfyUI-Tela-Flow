"""ComfyUI-Tela-Flow: Zero-CLI managed ComfyUI nodes for sfumato-ai/tela."""

from __future__ import annotations

import base64
import json
import tempfile
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

from .tela_client import (
    DEFAULT_SERVER_URL,
    RETRY_BUDGET_S,
    audio_to_data_uri,
    decode_mp4_to_tensors,
    delete_video_job,
    file_to_data_uri,
    get_comfy_output_dir,
    http_request,
    json_request,
    list_comfy_models,
    png_bytes_to_tensor,
    resolve_comfy_model_path,
    tensor_to_data_uri,
    tensor_to_png_bytes,
)
from .tela_manager import SERVER_MANAGER, find_tela_executable


def _apply_refs(payload: dict[str, Any], refs: dict[str, Any] | None) -> None:
    if not refs:
        return
    if refs.get("refs"):
        payload.setdefault("refs", []).extend(refs["refs"])
    if refs.get("videos"):
        payload.setdefault("videos", []).extend(refs["videos"])
    if refs.get("audios"):
        payload.setdefault("audios", []).extend(refs["audios"])
    if refs.get("refmod"):
        payload["refmod"] = list(refs["refmod"])


def _resolve_output_file(filename: str, suffix: str) -> str:
    cleaned = (filename or "").strip()
    root = (Path(get_comfy_output_dir()) / "tela_flow").resolve()
    if not cleaned:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        cleaned = f"tela_{stamp}_{uuid.uuid4().hex}{suffix}"
    path = Path(cleaned).expanduser()
    if not path.is_absolute():
        path = (root / path).resolve()
        if path == root or not path.is_relative_to(root):
            raise ValueError("Relative output filename must stay inside tela_flow")
    if not path.suffix:
        path = path.with_suffix(suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


class TelaFlowEngine:
    """Select ComfyUI models via dropdowns and auto-manage a warm local `tela serve`."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "checkpoint": (list_comfy_models("diffusion_models"),),
                "lora": (list_comfy_models("loras", extra_head=["none"]), {"default": "none"}),
                "lora_strength": ("FLOAT", {"default": 1.0, "min": -5.0, "max": 5.0, "step": 0.05}),
                "lora_mode": (["fold", "branch"], {"default": "fold"}),
                "quant_dit": (["int8", "w4a8", "nvfp4", "bf16", "auto"], {"default": "int8"}),
                "quant_text": (["int8", "nvfp4", "bf16", "auto"], {"default": "int8"}),
                "vram_budget": (
                    ["auto", "3gb", "4gb", "6gb", "8gb", "12gb", "16gb", "24gb"],
                    {"default": "auto"},
                ),
                "port": ("INT", {"default": 8765, "min": 1024, "max": 65535}),
            },
            "optional": {
                "text_encoder": (list_comfy_models("text_encoders", extra_head=["auto"]), {"default": "auto"}),
                "video_vae": (list_comfy_models("vae", extra_head=["auto"]), {"default": "auto"}),
                "image_vae": (list_comfy_models("vae", extra_head=["auto", "off"]), {"default": "auto"}),
                "latent_upscaler": (
                    list_comfy_models("latent_upscale_models", extra_head=["off"]),
                    {"default": "off"},
                ),
                "latent_upscale_split": ("STRING", {"default": ""}),
                "external_url": ("STRING", {"default": ""}),
                "api_key": ("STRING", {"default": ""}),
                "tela_executable": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("TELA_ENGINE",)
    RETURN_NAMES = ("engine",)
    FUNCTION = "launch"
    CATEGORY = "TelaFlow"

    def launch(
        self,
        checkpoint: str,
        lora: str,
        lora_strength: float,
        lora_mode: str,
        quant_dit: str,
        quant_text: str,
        vram_budget: str,
        port: int,
        text_encoder: str = "auto",
        video_vae: str = "auto",
        image_vae: str = "auto",
        latent_upscaler: str = "off",
        latent_upscale_split: str = "",
        external_url: str = "",
        api_key: str = "",
        tela_executable: str = "",
    ) -> tuple[dict[str, Any]]:
        ext = external_url.strip()
        if ext:
            parsed = urllib.parse.urlsplit(ext)
            if (parsed.scheme not in ("http", "https") or not parsed.hostname
                    or parsed.username is not None or parsed.query or parsed.fragment
                    or parsed.port == 0):
                raise ValueError("Expected an HTTP(S) server URL without credentials, query or fragment")
            return (
                {
                    "server_url": ext.rstrip("/"),
                    "api_key": api_key.strip(),
                    "managed": False,
                    "reused": True,
                    "executable": tela_executable.strip(),
                    "checkpoint": checkpoint,
                    "vram_budget": vram_budget,
                },
            )

        exe = find_tela_executable(tela_executable)
        ckpt_path = resolve_comfy_model_path("diffusion_models", checkpoint)
        te_path = resolve_comfy_model_path("text_encoders", text_encoder)
        vae_path = resolve_comfy_model_path("vae", video_vae)
        if image_vae and image_vae.lower() == "off":
            img_vae_path = "off"
        else:
            img_vae_path = resolve_comfy_model_path("vae", image_vae)

        lora_spec = ""
        if lora and lora.lower() != "none":
            lora_path = resolve_comfy_model_path("loras", lora)
            lora_spec = f"{lora_path}:{lora_strength:.3g}:{lora_mode}"

        upscaler_spec = ""
        if latent_upscaler and latent_upscaler.lower() != "off":
            up_path = resolve_comfy_model_path("latent_upscale_models", latent_upscaler)
            split = latent_upscale_split.strip()
            upscaler_spec = f"{up_path}:{split}" if split else up_path

        info = SERVER_MANAGER.ensure_server(
            executable=exe,
            port=port,
            checkpoint=ckpt_path,
            text_encoder=te_path,
            video_vae=vae_path,
            image_vae=img_vae_path,
            lora_spec=lora_spec,
            quant_dit=quant_dit,
            quant_text=quant_text,
            vram_budget=vram_budget,
            latent_upscaler_spec=upscaler_spec,
        )
        info["api_key"] = api_key.strip()
        info["checkpoint_name"] = checkpoint
        return (info,)


class TelaFlowRefs:
    """Composable multi-reference bundle (images, guide video, audio, refmod)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {},
            "optional": {
                "prev_refs": ("TELA_REFS",),
                "image": ("IMAGE",),
                "image_size": ("STRING", {"default": ""}),
                "prompt_only": ("BOOLEAN", {"default": False}),
                "window": ("STRING", {"default": ""}),
                "video_path": ("STRING", {"default": ""}),
                "audio": ("AUDIO",),
                "refmod": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("TELA_REFS",)
    RETURN_NAMES = ("refs",)
    FUNCTION = "build"
    CATEGORY = "TelaFlow"

    def build(
        self,
        prev_refs: dict[str, Any] | None = None,
        image: Any = None,
        image_size: str = "",
        prompt_only: bool = False,
        window: str = "",
        video_path: str = "",
        audio: dict[str, Any] | None = None,
        refmod: str = "",
    ) -> tuple[dict[str, Any]]:
        out: dict[str, Any] = {
            "refs": list(prev_refs.get("refs", [])) if prev_refs else [],
            "videos": list(prev_refs.get("videos", [])) if prev_refs else [],
            "audios": list(prev_refs.get("audios", [])) if prev_refs else [],
            "refmod": list(prev_refs.get("refmod", [])) if prev_refs else [],
        }
        if image is not None:
            count = image.shape[0] if image.ndim == 4 else 1
            for idx in range(count):
                item: dict[str, Any] = {"data": tensor_to_data_uri(image, idx)}
                if image_size.strip():
                    item["size"] = image_size.strip()
                if prompt_only:
                    item["prompt_only"] = True
                if window.strip():
                    item["window"] = window.strip()
                out["refs"].append(item)
        if video_path.strip():
            v_item: dict[str, Any] = {"data": file_to_data_uri(video_path, "video/mp4")}
            if prompt_only:
                v_item["prompt_only"] = True
            if window.strip():
                v_item["window"] = window.strip()
            out["videos"].append(v_item)
        if audio is not None:
            out["audios"].append(audio_to_data_uri(audio))
        if refmod.strip():
            for line in refmod.splitlines():
                tok = line.strip()
                if tok:
                    out["refmod"].append(tok)
        return (out,)


class TelaFlowVideo:
    """Generate MiniMax-H3 audio+video (FL2VA / Ref2VA / Long Context Windows) via Tela."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "engine": ("TELA_ENGINE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "size": ("STRING", {"default": "960x544"}),
                "frames": ("INT", {"default": 124, "min": 5, "max": 1024}),
                "seed": ("INT", {"default": 42, "min": -1, "max": 0xFFFFFFFF}),
                "steps": ("INT", {"default": 4, "min": 0, "max": 100}),
                "sampler": (
                    ["auto", "euler", "lcm", "piflow", "res_multistep", "dpmpp_2m"],
                    {"default": "euler"},
                ),
                "audio": (["generate", "forced", "none"], {"default": "generate"}),
                "spark": (["on", "off", "auto"], {"default": "on"}),
                "decode_tensors": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 120.0, "step": 0.5}),
                "cfg": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "shift": ("STRING", {"default": ""}),
                "step_cache": (
                    ["", "off", "reuse", "tea", "taylor", "reuse+tea", "reuse+taylor"],
                    {"default": ""},
                ),
                "prompt_neg": ("STRING", {"multiline": True, "default": ""}),
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "ref_image": ("IMAGE",),
                "refs": ("TELA_REFS",),
                "window_frames": ("INT", {"default": 0, "min": 0, "max": 512}),
                "window_overlap": ("INT", {"default": 0, "min": 0, "max": 128}),
                "window_blend": (["", "auto", "average", "pin", "warmup"], {"default": ""}),
                "output_filename": ("STRING", {"default": ""}),
                "auto_free_vram": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("video_path", "images", "audio", "metrics_json")
    FUNCTION = "generate"
    OUTPUT_NODE = True
    CATEGORY = "TelaFlow"

    def generate(
        self,
        engine: dict[str, Any],
        prompt: str,
        size: str,
        frames: int,
        seed: int,
        steps: int,
        sampler: str,
        audio: str,
        spark: str,
        decode_tensors: bool,
        seconds: float = 0.0,
        cfg: float = 0.0,
        shift: str = "",
        step_cache: str = "",
        prompt_neg: str = "",
        first_frame: Any = None,
        last_frame: Any = None,
        ref_image: Any = None,
        refs: dict[str, Any] | None = None,
        window_frames: int = 0,
        window_overlap: int = 0,
        window_blend: str = "",
        output_filename: str = "",
        auto_free_vram: bool = False,
    ) -> tuple[str, Any, Any, str]:
        base = engine.get("server_url", DEFAULT_SERVER_URL).rstrip("/")
        api_key = engine.get("api_key", "")

        payload: dict[str, Any] = {
            "prompt": prompt,
            "size": size.strip(),
            "seed": int(seed),
            "audio": audio,
        }
        if seconds > 0.0:
            payload["seconds"] = float(seconds)
        else:
            payload["frames"] = int(frames)
        if steps > 0:
            payload["steps"] = int(steps)
        if cfg > 0.0:
            payload["cfg"] = float(cfg)
        if sampler and sampler != "auto":
            payload["sampler"] = sampler
        if shift.strip():
            payload["shift"] = shift.strip()
        if spark and spark != "auto":
            payload["spark"] = spark
        if step_cache.strip():
            payload["step-cache"] = step_cache.strip()
        if prompt_neg.strip():
            payload["prompt-neg"] = prompt_neg.strip()
        if first_frame is not None:
            payload["first-frame"] = tensor_to_data_uri(first_frame)
        if last_frame is not None:
            payload["last-frame"] = tensor_to_data_uri(last_frame)
        if ref_image is not None:
            payload["input_reference"] = tensor_to_data_uri(ref_image)
        if window_frames > 0:
            payload["window-frames"] = int(window_frames)
        if window_overlap > 0:
            payload["window-overlap"] = int(window_overlap)
        if window_blend.strip():
            payload["window-blend"] = window_blend.strip()

        _apply_refs(payload, refs)

        pbar = None
        try:
            from comfy.utils import ProgressBar

            pbar = ProgressBar(100)
        except Exception:
            pass

        t0 = time.perf_counter()
        job = json_request(f"{base}/v1/videos", method="POST", payload=payload, api_key=api_key)
        job_id = job.get("id")
        if not isinstance(job_id, str) or not job_id.strip() or job_id in (".", ".."):
            raise RuntimeError(f"Invalid Tela video job ID: {job.get('error') or 'missing or malformed id'}")
        job_id = urllib.parse.quote(job_id, safe="")
        deadline = time.monotonic() + 3600
        last_prog = 0

        try:
            while job.get("status") in ("queued", "in_progress"):
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Tela video job {job_id} timed out after 1 hour")
                prog = int(job.get("progress") or 0)
                if pbar is not None and prog > last_prog:
                    pbar.update_absolute(min(prog, 100), 100)
                    last_prog = prog
                time.sleep(0.5)
                job = json_request(
                    f"{base}/v1/videos/{job_id}",
                    api_key=api_key,
                    retry_budget_s=RETRY_BUDGET_S,
                )

            if job.get("status") != "completed":
                err = job.get("error") or job.get("status") or "unknown error"
                if isinstance(err, dict):
                    err = err.get("message") or err
                raise RuntimeError(f"Tela video job {job_id} failed: {err}")

            if pbar is not None and last_prog < 100:
                pbar.update_absolute(100, 100)

            _, mp4_bytes = http_request(
                f"{base}/v1/videos/{job_id}/content",
                api_key=api_key,
                retry_budget_s=RETRY_BUDGET_S,
            )
            if not mp4_bytes:
                raise RuntimeError(f"Empty video content for job {job_id}")
        finally:
            delete_video_job(base, job_id, api_key=api_key)

        out_file = _resolve_output_file(output_filename, ".mp4")
        with open(out_file, "wb") as fp:
            fp.write(mp4_bytes)

        wall_s = round(time.perf_counter() - t0, 2)

        if auto_free_vram:
            try:
                SERVER_MANAGER.free_vram(base, api_key=api_key)
            except Exception:
                pass

        if decode_tensors:
            images, audio_out = decode_mp4_to_tensors(out_file)
        else:
            images, audio_out = None, None

        metrics = {
            "wall_s": wall_s,
            "server_elapsed_s": job.get("elapsed_s"),
            "size": size,
            "frames": job.get("frames", payload.get("frames")),
            "seconds": job.get("seconds", payload.get("seconds")),
            "steps": steps,
            "sampler": sampler,
            "spark": spark,
            "checkpoint": engine.get("checkpoint_name", engine.get("checkpoint", "")),
            "vram_budget": engine.get("vram_budget", "auto"),
            "output_path": out_file,
        }
        return (out_file, images, audio_out, json.dumps(metrics, ensure_ascii=False, indent=2))


class TelaFlowImage:
    """Native high-res image generation & multi-ref editing (MiniMax-H3-Image / P-H3-Image) via Tela."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "engine": ("TELA_ENGINE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "size": ("STRING", {"default": "1024x1024"}),
                "seed": ("INT", {"default": 42, "min": -1, "max": 0xFFFFFFFF}),
                "steps": ("INT", {"default": 6, "min": 0, "max": 50}),
                "sampler": (
                    ["auto", "euler", "lcm", "piflow", "res_multistep", "dpmpp_2m"],
                    {"default": "euler"},
                ),
            },
            "optional": {
                "cfg": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "shift": ("STRING", {"default": ""}),
                "ref_image": ("IMAGE",),
                "refs": ("TELA_REFS",),
                "prompt_neg": ("STRING", {"multiline": True, "default": ""}),
                "auto_free_vram": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "metrics_json")
    FUNCTION = "generate"
    OUTPUT_NODE = True
    CATEGORY = "TelaFlow"

    def generate(
        self,
        engine: dict[str, Any],
        prompt: str,
        size: str,
        seed: int,
        steps: int,
        sampler: str,
        cfg: float = 0.0,
        shift: str = "",
        ref_image: Any = None,
        refs: dict[str, Any] | None = None,
        prompt_neg: str = "",
        auto_free_vram: bool = False,
    ) -> tuple[Any, str]:
        base = engine.get("server_url", DEFAULT_SERVER_URL).rstrip("/")
        api_key = engine.get("api_key", "")

        payload: dict[str, Any] = {
            "prompt": prompt,
            "size": size.strip(),
            "seed": int(seed),
            "response_format": "b64_json",
        }
        if steps > 0:
            payload["steps"] = int(steps)
        if sampler and sampler != "auto":
            payload["sampler"] = sampler
        if cfg > 0.0:
            payload["cfg"] = float(cfg)
        if shift.strip():
            payload["shift"] = shift.strip()
        if prompt_neg.strip():
            payload["prompt-neg"] = prompt_neg.strip()

        _apply_refs(payload, refs)
        endpoint = "/v1/images/generations"
        if ref_image is not None:
            payload["image"] = tensor_to_data_uri(ref_image)
            endpoint = "/v1/images/edits"
        elif payload.get("refs"):
            endpoint = "/v1/images/edits"

        t0 = time.perf_counter()
        resp = json_request(f"{base}{endpoint}", method="POST", payload=payload, api_key=api_key, timeout=600.0)
        wall_s = round(time.perf_counter() - t0, 2)

        if auto_free_vram:
            try:
                SERVER_MANAGER.free_vram(base, api_key=api_key)
            except Exception:
                pass

        try:
            png_bytes = base64.b64decode(resp["data"][0]["b64_json"], validate=True)
            if not png_bytes:
                raise ValueError("Empty image")
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            raise RuntimeError(f"Invalid Tela image response: {resp.get('error') or 'expected b64_json'}") from exc

        img_tensor = png_bytes_to_tensor(png_bytes)
        metrics = {
            "wall_s": wall_s,
            "endpoint": endpoint,
            "size": size,
            "steps": steps,
            "sampler": sampler,
            "checkpoint": engine.get("checkpoint_name", engine.get("checkpoint", "")),
            "vram_budget": engine.get("vram_budget", "auto"),
        }
        return (img_tensor, json.dumps(metrics, ensure_ascii=False, indent=2))


class TelaFlowIdeogram:
    """Native Ideogram 4.6 dev (12-step T2I & zero-mask Snapback editing) via Tela."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "engine": ("TELA_ENGINE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "size": ("STRING", {"default": "1024x1024"}),
                "seed": ("INT", {"default": 42, "min": -1, "max": 0xFFFFFFFF}),
                "steps": ("INT", {"default": 12, "min": 1, "max": 50}),
                "snapback": (["on", "off"], {"default": "on"}),
            },
            "optional": {
                "ref_image": ("IMAGE",),
                "refs": ("TELA_REFS",),
                "prompt_neg": ("STRING", {"multiline": True, "default": ""}),
                "auto_free_vram": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "metrics_json")
    FUNCTION = "generate"
    CATEGORY = "TelaFlow"

    def generate(
        self,
        engine: dict[str, Any],
        prompt: str,
        size: str,
        seed: int,
        steps: int,
        snapback: str,
        ref_image: Any = None,
        refs: dict[str, Any] | None = None,
        prompt_neg: str = "",
        auto_free_vram: bool = False,
    ) -> tuple[Any, str]:
        base = engine.get("server_url", DEFAULT_SERVER_URL).rstrip("/")
        api_key = engine.get("api_key", "")

        payload: dict[str, Any] = {
            "prompt": prompt,
            "size": size.strip(),
            "seed": int(seed),
            "steps": int(steps),
            "response_format": "b64_json",
        }
        if prompt_neg.strip():
            payload["prompt-neg"] = prompt_neg.strip()

        _apply_refs(payload, refs)
        endpoint = "/v1/images/generations"
        if ref_image is not None:
            payload["image"] = tensor_to_data_uri(ref_image)
            endpoint = "/v1/images/edits"
        elif payload.get("refs"):
            endpoint = "/v1/images/edits"

        if endpoint == "/v1/images/edits":
            payload.setdefault("options", []).extend(["--snapback", snapback])

        t0 = time.perf_counter()
        resp = json_request(f"{base}{endpoint}", method="POST", payload=payload, api_key=api_key)
        wall_s = round(time.perf_counter() - t0, 2)

        if auto_free_vram:
            try:
                SERVER_MANAGER.free_vram(base, api_key=api_key)
            except Exception:
                pass

        try:
            png_bytes = base64.b64decode(resp["data"][0]["b64_json"], validate=True)
            if not png_bytes:
                raise ValueError("Empty image")
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            raise RuntimeError(f"Invalid Tela image response: {resp.get('error') or 'expected b64_json'}") from exc
        img_tensor = png_bytes_to_tensor(png_bytes)
        metrics = {
            "wall_s": wall_s,
            "endpoint": endpoint,
            "size": size,
            "steps": steps,
            "snapback": snapback if endpoint == "/v1/images/edits" else "n/a",
            "checkpoint": engine.get("checkpoint_name", engine.get("checkpoint", "")),
        }
        return (img_tensor, json.dumps(metrics, ensure_ascii=False, indent=2))


class TelaFlowUpscale:
    """Standalone native 2D/3D upscaling via Tela (`RelayVSR` / `SeedVR2`)."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "upscaler": (["relayvsr", "seedvr2", "seedvr2-7b"], {"default": "relayvsr"}),
                "scale": (["x2", "x4"], {"default": "x2"}),
                "quant": (["auto", "int8", "bf16"], {"default": "auto"}),
                "vram_budget": (["auto", "3gb", "4gb", "6gb", "8gb", "12gb", "16gb"], {"default": "auto"}),
                "decode_tensors": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "video": ("VIDEO",),
                "image": ("IMAGE",),
                "video_path": ("STRING", {"default": ""}),
                "upscaler_model": (list_comfy_models("diffusion_models", extra_head=["auto"]), {"default": "auto"}),
                "upscaler_vae": (list_comfy_models("vae", extra_head=["auto"]), {"default": "auto"}),
                "output_filename": ("STRING", {"default": ""}),
                "tela_executable": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("output_path", "images", "audio", "metrics_json")
    FUNCTION = "upscale"
    OUTPUT_NODE = True
    CATEGORY = "TelaFlow"

    def upscale(
        self,
        upscaler: str,
        scale: str,
        quant: str,
        vram_budget: str,
        decode_tensors: bool,
        video: Any = None,
        image: Any = None,
        video_path: str = "",
        upscaler_model: str = "auto",
        upscaler_vae: str = "auto",
        output_filename: str = "",
        tela_executable: str = "",
    ) -> tuple[str, Any, Any, str]:
        exe = find_tela_executable(tela_executable)
        base_upscaler = upscaler
        if upscaler_model and upscaler_model.lower() != "auto":
            base_upscaler = resolve_comfy_model_path("diffusion_models", upscaler_model)
        spec_parts = [base_upscaler]
        if scale:
            spec_parts.append(scale)
        if quant and quant != "auto":
            spec_parts.append(f"quant={quant}")
        if upscaler_vae and upscaler_vae.lower() != "auto":
            spec_parts.append(f"vae={resolve_comfy_model_path('vae', upscaler_vae)}")
        upscaler_spec = ":".join(spec_parts)

        is_video = video is not None or bool(video_path.strip())
        if not is_video and image is None:
            raise ValueError("TelaFlowUpscale requires 'video', 'video_path', or 'image' input.")

        # Auto-align output extension with actual input type (prevents .mp4/.png mismatch)
        cleaned_out = (output_filename or "").strip()
        if cleaned_out:
            p_out = Path(cleaned_out)
            if is_video and p_out.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                cleaned_out = str(p_out.with_suffix(".mp4"))
            elif not is_video and p_out.suffix.lower() in (".mp4", ".mov", ".mkv", ".webm"):
                cleaned_out = str(p_out.with_suffix(".png"))

        out_path = _resolve_output_file(cleaned_out, ".mp4" if is_video else ".png")
        tmp_input = None
        try:
            if video is not None:
                src = video.get_stream_source() if hasattr(video, "get_stream_source") else None
                if isinstance(src, str) and Path(src).is_file():
                    in_path = str(Path(src).resolve())
                else:
                    with tempfile.NamedTemporaryFile(prefix="tela_up_vid_", suffix=".mp4", delete=False) as fp:
                        tmp_input = in_path = fp.name
                    video.save_to(in_path)
            elif video_path.strip():
                source = Path(video_path.strip()).expanduser().resolve()
                if not source.is_file():
                    raise FileNotFoundError(f"Video input not found: {source}")
                if source == Path(out_path).resolve():
                    raise ValueError("Video input and output must be different files")
                in_path = str(source)
            else:
                with tempfile.NamedTemporaryFile(prefix="tela_up_in_", suffix=".png", delete=False) as fp:
                    tmp_input = in_path = fp.name
                    fp.write(tensor_to_png_bytes(image, 0))

            res = SERVER_MANAGER.run_upscale_cli(
                executable=exe,
                input_path=in_path,
                output_path=out_path,
                upscaler_spec=upscaler_spec,
                vram_budget=vram_budget,
            )
        finally:
            if tmp_input:
                Path(tmp_input).unlink(missing_ok=True)

        if not decode_tensors:
            images, audio_out = None, None
        elif is_video:
            images, audio_out = decode_mp4_to_tensors(out_path)
        else:
            with open(out_path, "rb") as fp:
                images = png_bytes_to_tensor(fp.read())
            audio_out = None

        metrics = {
            "wall_s": res["elapsed_s"],
            "upscaler": upscaler_spec,
            "vram_budget": vram_budget,
            "output_path": out_path,
        }
        return (out_path, images, audio_out, json.dumps(metrics, ensure_ascii=False, indent=2))


class TelaFlowVRAMControl:
    """Free VRAM (`POST /free`), inspect `/health`, or stop the managed `tela serve` process."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "action": (["free_vram", "health_check", "stop_server"], {"default": "free_vram"}),
            },
            "optional": {
                "engine": ("TELA_ENGINE",),
                "trigger": ("*",),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status_json",)
    FUNCTION = "execute"
    OUTPUT_NODE = True
    CATEGORY = "TelaFlow"

    def execute(
        self,
        action: str,
        engine: dict[str, Any] | None = None,
        trigger: Any = None,
    ) -> tuple[str]:
        _ = trigger
        base = (engine or {}).get("server_url", "").rstrip("/")
        api_key = (engine or {}).get("api_key", "")

        if action == "stop_server":
            SERVER_MANAGER.stop()
            return (json.dumps({"status": "stopped"}),)
        if action == "health_check":
            base = base or SERVER_MANAGER.active_url or DEFAULT_SERVER_URL
            resp = json_request(f"{base}/health", method="GET", api_key=api_key, timeout=10.0)
            return (json.dumps(resp, ensure_ascii=False, indent=2),)
        resp = SERVER_MANAGER.free_vram(base, api_key=api_key)
        return (json.dumps(resp, ensure_ascii=False, indent=2),)


NODE_CLASS_MAPPINGS = {
    "TelaFlowEngine": TelaFlowEngine,
    "TelaFlowRefs": TelaFlowRefs,
    "TelaFlowVideo": TelaFlowVideo,
    "TelaFlowImage": TelaFlowImage,
    "TelaFlowIdeogram": TelaFlowIdeogram,
    "TelaFlowUpscale": TelaFlowUpscale,
    "TelaFlowVRAMControl": TelaFlowVRAMControl,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TelaFlowEngine": "TelaFlow · Engine & Models",
    "TelaFlowRefs": "TelaFlow · Multi-Ref Bundle",
    "TelaFlowVideo": "TelaFlow · Video Generate (H3)",
    "TelaFlowImage": "TelaFlow · Image Generate (H3 / P-H3)",
    "TelaFlowIdeogram": "TelaFlow · Ideogram 4.6 (Snapback)",
    "TelaFlowUpscale": "TelaFlow · Native 2D/3D Upscale",
    "TelaFlowVRAMControl": "TelaFlow · VRAM & Server Control",
}

