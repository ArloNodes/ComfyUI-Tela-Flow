# ComfyUI-Tela-Flow

**English** | [简体中文](README_CN.md)

Zero-dependency, zero-CLI managed ComfyUI custom nodes for **[sfumato-ai/tela](https://github.com/sfumato-ai/tela)** (bare-metal C++20/CUDA inference engine).

Instead of typing long `tela serve` commands in a terminal every time you switch models, LoRAs, or VRAM budgets, **ComfyUI-Tela-Flow** lets you pick existing ComfyUI weights from dropdown menus, automatically manages a warm local `tela serve` daemon, and exposes unified nodes for **MiniMax-H3 audio+video**, **Ideogram 4.6 dev (with Snapback)**, and **native RelayVSR / SeedVR2 2D/3D upscaling**.

---

## Features

- **Zero external `pip` dependencies** — pure Python standard library (`urllib`, `subprocess`, `wave`) + ComfyUI built-ins.
- **Auto-managed `tela serve` lifecycle** — keeps weights & Qwen3-VL KV prefix cache warm across identical runs, restarts cleanly when model/LoRA/VRAM budget changes, and terminates cleanly on exit.
- **Zero-duplication model lookup** — scans ComfyUI `models/` directly (`diffusion_models`, `loras`, `text_encoders`, `vae`, `latent_upscale_models`) and automatically passes `COMFYUI_MODELS` to Tela.
- **Decoupled from C++ ABI churn** — communicates over Tela's `/v1/*` HTTP API and CLI rather than binding fragile internal DLL symbols.

---

## Installation

1. Clone into `ComfyUI/custom_nodes/ComfyUI-Tela-Flow`:
   ```bash
   git clone https://github.com/ArloNodes/ComfyUI-Tela-Flow.git
   ```
2. Download the official **`tela`** binary (v0.5.22+ recommended; RTX 50 series: `cu134`) from [sfumato-ai/tela/releases](https://github.com/sfumato-ai/tela/releases):
   - Extract the archive into `ComfyUI-Tela-Flow/.runtime/` (auto-detected), **or**
   - Add `tela` to your system `PATH`, **or**
   - Set the `TELA_EXECUTABLE` environment variable.
3. Restart ComfyUI. All 6 nodes appear under **`TelaFlow`**.

---

## Included Workflows (`workflows/`)

| Workflow File | Purpose | Notes |
| --- | --- | --- |
| `TelaFlow_H3_Video.json` | MiniMax-H3 Text-to-Video (with audio) | Basic 5s/10s template using `CreateVideo` + `SaveVideo`. |
| `TelaFlow_H3_FL2VA_FirstLast.json` | MiniMax-H3 First/Last Frame (FL2VA) | Connects two `LoadImage` nodes; bypass `Last Frame` for single-image I2V. |
| `TelaFlow_H3_Ref2VA_MultiRef.json` | MiniMax-H3 Multi-Reference (Ref2VA) | Chains two `TelaFlowRefs` nodes for character + scene consistency. |

---

## Node Reference

### 1. `TelaFlow · Engine & Models`
Launches or reuses a warm local `tela serve` daemon, or connects to an existing remote instance.

- **Required**
  - `checkpoint`: Main diffusion model from `models/diffusion_models/`.
  - `lora`: Optional LoRA from `models/loras/` (`none` to disable).
  - `lora_strength`: LoRA weight (`-5.0` to `5.0`, default `1.0`).
  - `lora_mode`: `fold` (recommended for quantized models) or `branch`.
  - `quant_dit` / `quant_text`: Quantization mode (`int8`, `w4a8`, `nvfp4`, `bf16`, `auto`).
  - `vram_budget`: GPU memory cap (`auto`, `3gb`, `4gb`, `6gb`, `8gb`, `12gb`, `16gb`, `24gb`).
  - `port`: Local HTTP server port (default `8765`).
- **Optional**
  - `text_encoder` / `video_vae`: Explicit encoder/VAE from `models/` (`auto` recommended).
  - `latent_upscaler` / `latent_upscale_split`: Optional in-pipeline latent upscaler.
  - `external_url` / `api_key`: Point to a remote/cloud Tela server instead of launching locally.
  - `tela_executable`: Override path to the `tela` binary.
- **Output**: `engine` (`TELA_ENGINE`)

### 2. `TelaFlow · Video Generate (H3)`
Generates MiniMax-H3 video with synchronized audio via `/v1/videos`.

- **Key inputs**: `engine`, `prompt`, `size` (`960x544`), `frames` (`124` ≈ 5s @ 24fps, `243` ≈ 10s), `seed`, `steps` (`4` for turbo LoRA), `sampler` (`euler` recommended), `audio` (`generate` / `forced` / `none`), `spark` (`on` / `off` / `auto`), `decode_tensors`.
- **Optional inputs**:
  - `seconds`: Overrides `frames` when `> 0`.
  - `cfg` / `shift` / `step_cache` (`reuse`, `tea`, `taylor`, etc.) / `prompt_neg`.
  - `first_frame` / `last_frame`: First- and last-frame conditioning (`FL2VA`).
  - `ref_image` / `refs`: Single or chained multi-reference bundle (`Ref2VA`).
  - `window_frames` / `window_overlap` / `window_blend`: Sliding-window controls for long videos.
  - `output_filename`: Saved under `ComfyUI/output/tela_flow/` (or provide an absolute path).
  - `auto_free_vram`: Automatically calls `POST /free` after generation.
- **Outputs**: `video_path` (`STRING`), `images` (`IMAGE`), `audio` (`AUDIO`), `metrics_json` (`STRING`).
  - Connect `images` + `audio` directly into ComfyUI's built-in **`CreateVideo` → `SaveVideo`** nodes.

### 3. `TelaFlow · Multi-Ref Bundle`
Packs multiple images, a guide video, reference audio, and `refmod` directives into a single `TELA_REFS` handle.

- Chain multiple nodes via `prev_refs` → `refs`.
- Supports `image`, `image_size`, `prompt_only`, `window`, `video_path` (MP4 path), `audio` (`AUDIO`), and `refmod`.

### 4. `TelaFlow · Ideogram 4.6 (Snapback)`
Runs native Ideogram 4.6 dev text-to-image or mask-free editing.

- When `ref_image` or `refs` is connected, automatically switches to `/v1/images/edits` with `--snapback on|off`:
  - `snapback = on`: Preserves untouched background pixels during local edits.
  - `snapback = off`: Use when changing the background or composing multi-image scenes.
- **Outputs**: `image` (`IMAGE`), `metrics_json` (`STRING`).

### 5. `TelaFlow · Native 2D/3D Upscale`
Runs standalone `relayvsr`, `seedvr2`, or `seedvr2-7b` (`x2`/`x4`) upscaling via the Tela CLI. Automatically frees managed server VRAM before starting.

- Optional `upscaler_model` and `upscaler_vae` dropdowns let you pick exact weights from `models/` when using custom subfolders (e.g. `models/diffusion_models/seedvr2/`).
- Accepts either `video_path` or `image`.

### 6. `TelaFlow · VRAM & Server Control`
Utility node for runtime control:
- `free_vram`: Calls `POST /free` to release GPU memory back to ComfyUI in under a second while keeping the daemon alive.
- `health_check`: Queries `/health` and outputs status JSON.
- `stop_server`: Gracefully terminates the managed `tela serve` process.

> Tip: In the included workflows, this node starts **Bypassed** (`mode: 4`). Enable it (or trigger it separately) whenever you want to return VRAM to standard ComfyUI nodes.

---

## Practical Tips & Troubleshooting

- **Low-VRAM budgets (`3gb` / `4gb`)**: The engine streams weights through system RAM. **32 GB+ system RAM** is recommended to avoid paging stutter.
- **First cold start**: Loading large weights into memory takes ~20–60s on the first run; the node automatically polls `/readyz` until ready. Subsequent runs with unchanged model settings stay warm.
- **Unit tests**:
  ```bash
  python -m unittest discover -s tests -v
  ```
