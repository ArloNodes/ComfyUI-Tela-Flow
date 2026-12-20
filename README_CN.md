# ComfyUI-Tela-Flow

[English](README.md) | **简体中文**

专为 **[sfumato-ai/tela](https://github.com/sfumato-ai/tela)**（纯 C++20/CUDA 底层推理引擎）打造的零依赖、零命令行 ComfyUI 托管插件。

官方默认需要自己在终端敲一长串 `tela serve` 命令，每次换模型、换 LoRA 或改显存预算都要重来。**ComfyUI-Tela-Flow** 直接在 ComfyUI 下拉框扫描本机 `models/` 权重、自动托管常驻 `tela serve` 进程与显存回收，并覆盖 **MiniMax-H3 有声视频**、**Ideogram 4.6（含 Snapback 改图）** 以及 **RelayVSR / SeedVR2 原生 2D/3D 超分**。

---

## 核心特性

- **零第三方依赖**：纯 Python 标准库编写，无需 `pip install`，放进 `custom_nodes` 即用。
- **自动托管 `tela serve` 生命周期**：同配置直接复用常驻服务与缓存；切换模型/LoRA/显存预算时自动优雅重启；退出 ComfyUI 自动清理进程。
- **100% 复用 ComfyUI 现有模型目录**：自动扫描 `diffusion_models`、`loras`、`text_encoders`、`vae`、`latent_upscale_models`，并自动向 Tela 传递 `COMFYUI_MODELS`，零重复占盘。
- **免疫底层 ABI 变动**：走官方 `/v1/*` HTTP API 与 CLI，不强耦合 `tela.dll` 内部结构体。

---

## 安装步骤

1. 将本仓库放入 `ComfyUI/custom_nodes/ComfyUI-Tela-Flow`：
   ```bash
   git clone https://github.com/ArloNodes/ComfyUI-Tela-Flow.git
   ```
2. 从 [sfumato-ai/tela/releases](https://github.com/sfumato-ai/tela/releases) 下载官方 `tela` 运行时（推荐 `v0.5.22+`，RTX 50 系选 `cu134`）：
   - 解压到 `ComfyUI-Tela-Flow/.runtime/` 目录（插件自动识别），或加入系统 `PATH`，或设置 `TELA_EXECUTABLE` 环境变量。
3. 重启 ComfyUI，在节点菜单 **`TelaFlow`** 下即可找到全部 6 个节点。

---

## 内置示例工作流（`workflows/`）

| 工作流文件 | 用途 | 说明 |
| --- | --- | --- |
| `TelaFlow_H3_Video.json` | MiniMax-H3 文生有声视频 | 基础模板，末端直连原生 `CreateVideo` + `SaveVideo`。 |
| `TelaFlow_H3_FL2VA_FirstLast.json` | MiniMax-H3 首尾帧控制（FL2VA） | 接入首尾两张 `LoadImage`；绕过尾帧即可切为单图图生视频。 |
| `TelaFlow_H3_Ref2VA_MultiRef.json` | MiniMax-H3 多图全能参考（Ref2VA） | 串联两个 `TelaFlowRefs` 节点实现角色 + 场景一致性参考。 |

---

## 节点操作说明

### 1. `TelaFlow · Engine & Models`（引擎与模型托管）
负责下拉选择本机权重并自动拉起/复用常驻 `tela serve` 服务。

- **必填参数**
  - `checkpoint`：主模型（扫描 `models/diffusion_models/`）。
  - `lora`：加速/风格 LoRA（不需要选 `none`）。
  - `lora_strength`：LoRA 权重（默认 `1.0`）。
  - `lora_mode`：量化模型建议选 **`fold`**（融合模式）；也可切 `branch`。
  - `quant_dit` / `quant_text`：量化模式（`int8` / `w4a8` / `nvfp4` / `bf16` / `auto`）。
  - `vram_budget`：显存预算（`auto` / `3gb` / `4gb` / `6gb` / `8gb` / `12gb` / `16gb` / `24gb`）。
  - `port`：本地服务端口（默认 `8765`）。
- **可选参数**
  - `text_encoder` / `video_vae`：显式指定文本编码器与视频 VAE（通常保持 `auto`）。
  - `latent_upscaler` / `latent_upscale_split`：可选潜空间放大器。
  - `external_url` / `api_key`：连接远程或云端 Tela 服务（填写后不再拉起本地进程）。
  - `tela_executable`：手动指定 `tela` 可执行文件路径。
- **输出**：`engine`（`TELA_ENGINE`）。

### 2. `TelaFlow · Video Generate (H3)`（MiniMax-H3 视频生成）
调用 `/v1/videos` 生成带同步环境音的 H3 视频。

- **核心参数**：`size`（如 `960x544`）、`frames`（`124` 约 5 秒，`243` 约 10 秒）、`seed`、`steps`（4 步加速 LoRA 填 `4`）、`sampler`（推荐 `euler`）、`audio`（`generate` / `forced` / `none`）、`spark`（稀疏注意力，建议 `on`）、`decode_tensors`。
- **进阶可选接口**：
  - `seconds`：大于 `0` 时按秒数覆盖 `frames`。
  - `first_frame` / `last_frame`：首尾帧控制（`FL2VA`）。
  - `ref_image` / `refs`：单图或 `TelaFlowRefs` 打包的多参考输入（`Ref2VA`）。
  - `window_frames` / `window_overlap` / `window_blend`：长视频上下文分窗平滑续接。
  - `step_cache`：可选步缓存策略（`reuse` / `tea` / `taylor` 等）。
  - `output_filename`：相对路径默认存到 `ComfyUI/output/tela_flow/`，也可填绝对路径。
  - `auto_free_vram`：生成完自动调用 `/free` 释放显存。
- **输出**：`video_path`、`images`、`audio`、`metrics_json`。
  - 导出视频时，把 `images` 和 `audio` 直接连到 ComfyUI 原生的 **`CreateVideo` → `SaveVideo`** 即可。

### 3. `TelaFlow · Multi-Ref Bundle`（多参考打包）
把多张参考图、引导视频、参考音频与 `refmod` 打包成一个 `TELA_REFS`。
- 通过 `prev_refs` → `refs` 可无限串联多个参考节点。
- 支持 `image`、`image_size`、`prompt_only`、`window`、`video_path`、`audio`、`refmod`。

### 4. `TelaFlow · Ideogram 4.6 (Snapback)`（生图与无损改图）
- 不接参考图时走 `/v1/images/generations` 文生图；
- 接上 `ref_image` 或 `refs` 时自动切 `/v1/images/edits` 零蒙版改图：
  - `snapback = on`：改局部文字/物件时保持未改区域像素一致；
  - `snapback = off`：换背景或多图合成时务必关掉，避免背景重影。

### 5. `TelaFlow · Native 2D/3D Upscale`（原生超分）
独立调用 Tela CLI 运行 `relayvsr`、`seedvr2` 或 `seedvr2-7b`（`x2`/`x4`）。运行前会自动通知常驻服务释放显存。
- 若超分权重放在子目录（如 `models/diffusion_models/seedvr2/`），可直接用可选的 `upscaler_model` 与 `upscaler_vae` 下拉框指定。

### 6. `TelaFlow · VRAM & Server Control`（显存与服务控制）
- `free_vram`：调用 `POST /free`，1 秒内把显存退回给普通 ComfyUI 工作流（后台常驻进程不关闭）。
- `health_check`：查看 `/health` 状态 JSON。
- `stop_server`：优雅关闭托管的 `tela serve` 进程。

> 提示：示例工作流中该节点默认处于 **Bypass（跳过）** 状态。需要跑完视频切换普通 ComfyUI 工作流时，取消跳过或单独运行即可。

---

## 常见问题与实测建议

- **小显存预算（`3gb` / `4gb`）**：压低显存预算时引擎会借助系统内存分批加载权重，建议主机内存 **32 GB 以上**，避免 16 GB 内存触发系统抖动。
- **首次冷启动**：开机第一次读入几十 GB 权重需要几十秒，节点会自动轮询 `/readyz` 等服务就绪后再出片；配置不变时后续运行直接复用常驻内存。
- **运行单元测试**：
  ```bash
  python -m unittest discover -s tests -v
  ```
