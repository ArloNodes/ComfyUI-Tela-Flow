"""Offline tests. Load the package like ComfyUI, independent of its directory name."""

import atexit
import base64
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_tela_test", ROOT / "__init__.py")
pack = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pack
spec.loader.exec_module(pack)
nodes, manager, client = pack.nodes, pack.tela_manager, pack.tela_client
BASE = "http://127.0.0.1:9898"
ENGINE = {"server_url": BASE, "api_key": "token", "checkpoint_name": "model"}


class TestCase(unittest.TestCase):
    def replace(self, obj, name, **kwargs):
        p = patch.object(obj, name, **kwargs)
        self.addCleanup(p.stop)
        return p.start()


class ManagerTests(TestCase):
    def setUp(self):
        self.server = manager.TelaServerManager()
        self.addCleanup(atexit.unregister, self.server.stop)
        self.addCleanup(self.server.stop)
        self.request = self.replace(manager, "json_request", return_value={"status": "ok"})
        self.probe = self.replace(manager.socket, "socket").return_value.__enter__.return_value
        self.probe.connect_ex.return_value = 1
        self.real_popen = subprocess.Popen
        self.popen = self.replace(subprocess, "Popen", side_effect=self.spawn)
        self.children = []

    def spawn(self, *args, **kwargs):
        child = Mock(stdout=io.StringIO("starting\nready\n"), returncode=None)
        child.poll.side_effect = lambda: child.returncode
        child.wait.side_effect = lambda timeout: setattr(child, "returncode", 0)
        self.children.append(child)
        return child

    def start(self, checkpoint="model", **kwargs):
        return self.server.ensure_server(executable=sys.executable, port=9898,
                                         checkpoint=checkpoint, **kwargs)

    def test_concurrent_reuse_and_stop(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            infos = list(pool.map(lambda _: self.start(), range(8)))
        self.assertEqual(sum(info["reused"] for info in infos), 7)
        self.popen.assert_called_once()
        self.assertIs(self.popen.call_args.kwargs["stdin"], subprocess.DEVNULL)
        if sys.platform == "win32":
            self.assertTrue(self.popen.call_args.kwargs["creationflags"] & subprocess.CREATE_NO_WINDOW)
        self.assertEqual(self.server.active_url, BASE)
        child, = self.children
        reader = self.server._reader_thread
        self.server.stop()
        self.server.stop()
        child.terminate.assert_called_once()
        child.wait.assert_called_once()
        self.assertTrue(child.stdout.closed)
        self.assertFalse(reader.is_alive())
        self.assertEqual(self.server.get_recent_logs(1), "ready")

    def test_change_and_failed_health_restart(self):
        self.start()
        self.assertFalse(self.start("other")["reused"])
        self.request.side_effect = [RuntimeError("offline"), {"status": "ok"}]
        self.assertFalse(self.start("other")["reused"])
        self.assertEqual(len(self.children), 3)
        for child in self.children[:2]:
            child.wait.assert_called_once()
            self.assertTrue(child.stdout.closed)

    def test_real_child_shutdown_and_pipe(self):
        def launch_child(cmd, **kwargs):
            code = "import time; print('ready', flush=True); time.sleep(15)"
            return self.real_popen([sys.executable, "-c", code], **kwargs)

        self.popen.side_effect = launch_child
        self.start()
        child = self.server._proc
        reader = self.server._reader_thread
        deadline = time.monotonic() + 5
        while not self.server.get_recent_logs() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(self.server.get_recent_logs(), "ready")
        self.server.stop()
        self.assertIsNotNone(child.poll())
        self.assertTrue(child.stdout.closed)
        self.assertFalse(reader.is_alive())

    def test_crash_before_ready(self):
        child = self.spawn()
        child.returncode = 7
        self.popen.side_effect = [child]
        with self.assertRaisesRegex(RuntimeError, "(?s)code 7.*ready"):
            self.start()
        child.terminate.assert_not_called()
        self.assertTrue(child.stdout.closed)
        self.assertIsNone(self.server._proc)

    def test_existing_listener_is_not_adopted(self):
        self.probe.connect_ex.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "already in use"):
            self.start()
        self.popen.assert_not_called()
        self.request.assert_not_called()

    def test_startup_timeout(self):
        with self.assertRaisesRegex(RuntimeError, "Timed out"):
            self.start(startup_timeout_s=0)
        self.children[0].wait.assert_called_once()
        self.assertTrue(self.children[0].stdout.closed)

    def test_reader_failure(self):
        with patch.object(threading.Thread, "start", side_effect=RuntimeError("thread")):
            with self.assertRaisesRegex(RuntimeError, "thread"):
                self.start()
        self.children[0].wait.assert_called_once()
        self.assertTrue(self.children[0].stdout.closed)

    def test_kill_and_retry_on_failed_wait(self):
        self.start()
        child = self.children[0]
        timeout = subprocess.TimeoutExpired("tela", 8)
        child.wait.side_effect = [timeout, timeout, 0]
        with self.assertRaises(subprocess.TimeoutExpired):
            self.server.stop()
        child.kill.assert_called_once()
        self.assertIs(self.server._proc, child)
        self.server.stop()
        self.assertIsNone(self.server._proc)

    def test_free_vram_and_recover_dead_process(self):
        self.assertEqual(self.server.free_vram()["status"], "idle")
        self.request.assert_not_called()
        self.start()
        self.server.free_vram(api_key="secret")
        self.request.assert_called_with(BASE + "/free", method="POST", payload={},
                                        api_key="secret", timeout=60)
        self.children[0].returncode = 1
        self.assertEqual(self.server.free_vram()["status"], "idle")
        self.assertFalse(self.start()["reused"])
        self.assertEqual(self.popen.call_count, 2)

    def test_render_failure_parks_server(self):
        self.start()
        run = self.replace(subprocess, "run", return_value=Mock(returncode=2, stdout="bad model"))
        with self.assertRaisesRegex(RuntimeError, "exit 2.*\n.*bad model"):
            self.server.run_upscale_cli(executable=sys.executable, input_path="a b.mp4",
                                        output_path="out.mp4", upscaler_spec="relayvsr:x2")
        self.assertEqual(self.request.call_args.args[0], BASE + "/free")
        self.assertIn("a b.mp4", run.call_args.args[0])
        self.assertTrue(run.call_args.kwargs["timeout"])


class ClientTests(TestCase):
    def test_http_error_closed_and_not_retried(self):
        stream = io.BytesIO(b"bad request")
        exc = urllib.error.HTTPError(BASE, 400, "bad", {}, stream)
        opener = self.replace(client.urllib.request, "urlopen", side_effect=exc)
        with self.assertRaisesRegex(RuntimeError, "400: bad request"):
            client.http_request(BASE, retry_budget_s=5)
        self.assertTrue(stream.closed)
        opener.assert_called_once()

    def test_loopback_retry_and_auth(self):
        response = io.BytesIO(b'{"ok":true}')
        response.status = 200
        opener = self.replace(client._NO_PROXY_OPENER, "open",
                              side_effect=[urllib.error.URLError("offline"), response])
        self.replace(client.time, "sleep")
        self.assertTrue(client.json_request(BASE, api_key="key", retry_budget_s=10)["ok"])
        req = opener.call_args.args[0]
        self.assertEqual(req.get_header("Authorization"), "Bearer key")
        self.assertNotIn("Authorization", req.headers)
        self.assertEqual(opener.call_count, 2)
        self.assertTrue(response.closed)

    def test_bad_json(self):
        for data in (b"[]", b"broken", b"\xff"):
            with patch.object(client, "http_request", return_value=(200, data)):
                with self.assertRaisesRegex(RuntimeError, "JSON"):
                    client.json_request(BASE)

    def test_executable_override(self):
        self.assertEqual(manager.find_tela_executable(f'"{sys.executable}"'), str(Path(sys.executable).resolve()))
        with self.assertRaises(FileNotFoundError):
            manager.find_tela_executable(str(ROOT / "missing.exe"))

    @unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "PIL", "numpy")),
                         "optional ComfyUI media libraries unavailable")
    def test_real_cpu_media_roundtrip(self):
        import torch

        batch = torch.ones((2, 3, 5, 4), dtype=torch.bfloat16)
        batch[0] = 0
        image = client.png_bytes_to_tensor(client.tensor_to_png_bytes(batch, 1))
        self.assertEqual(tuple(image.shape), (1, 3, 5, 3))
        self.assertEqual(image.dtype, torch.float32)
        self.assertTrue(torch.all(image == 1))
        refs, = nodes.TelaFlowRefs().build(image=batch[..., :1], window="1:3")
        self.assertEqual(len(refs["refs"]), 2)
        self.assertNotEqual(refs["refs"][0]["data"], refs["refs"][1]["data"])
        with self.assertRaisesRegex(ValueError, "IMAGE"):
            client.tensor_to_png_bytes(batch[..., :2])
        uri = client.audio_to_data_uri({"waveform": torch.zeros(1, 1, 12), "sample_rate": 16000})
        with wave.open(io.BytesIO(base64.b64decode(uri.split(",")[1]))) as audio:
            self.assertEqual((audio.getnchannels(), audio.getframerate(), audio.getnframes()), (2, 16000, 12))


class NodeTests(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.replace(nodes, "get_comfy_output_dir", return_value=tmp.name)
        self.server = self.replace(nodes, "SERVER_MANAGER")
        self.find = self.replace(nodes, "find_tela_executable", return_value=sys.executable)
        self.request = self.replace(nodes, "json_request")
        self.download = self.replace(nodes, "http_request", return_value=(200, b"mp4"))
        self.delete = self.replace(client, "http_request")
        self.decode = self.replace(nodes, "decode_mp4_to_tensors", return_value=("images", "audio"))
        self.replace(nodes.time, "sleep")

    def launch(self, **kwargs):
        return nodes.TelaFlowEngine().launch("model", "adapter", .75, "fold", "auto",
                                             "int8", "6gb", 9898, api_key=" token ", **kwargs)[0]

    def test_engine_local(self):
        self.replace(nodes, "resolve_comfy_model_path", side_effect=lambda folder, name: f"{folder}/{name}")
        self.server.ensure_server.return_value = {"managed": True, "server_url": BASE}
        info = self.launch(latent_upscaler="up", latent_upscale_split="2")
        self.assertEqual(info["checkpoint_name"], "model")
        self.assertEqual(info["api_key"], "token")
        args = self.server.ensure_server.call_args.kwargs
        self.assertEqual(args["checkpoint"], "diffusion_models/model")
        self.assertEqual(args["lora_spec"], "loras/adapter:0.75:fold")
        self.assertEqual(args["latent_upscaler_spec"], "latent_upscale_models/up:2")
        self.assertEqual(args["port"], 9898)

    def test_external(self):
        info = self.launch(external_url=" https://test.invalid/api/ ")
        self.assertFalse(info["managed"])
        self.assertEqual(info["server_url"], "https://test.invalid/api")
        self.assertEqual(info["api_key"], "token")
        for bad in ("file:///path", "http://", "https://test.invalid:bad"):
            with self.assertRaises(ValueError):
                self.launch(external_url=bad)
        self.find.assert_not_called()
        self.server.ensure_server.assert_not_called()

    def test_output_paths(self):
        output = nodes._resolve_output_file
        self.assertNotEqual(output("", ".png"), output("", ".png"))
        self.assertEqual(Path(output("sub dir/foo", ".png")), self.root / "tela_flow/sub dir/foo.png")
        with self.assertRaises(ValueError):
            output("../escape", ".png")

    def video(self, decode=True, **kwargs):
        return nodes.TelaFlowVideo().generate(ENGINE, "prompt", "64x64", 12, 3, 4, "euler",
                                             "generate", "on", decode, **kwargs)

    def test_video_poll_metrics_and_cleanup(self):
        self.request.side_effect = [{"id": "a/b", "status": "queued"},
                                    {"status": "in_progress", "progress": 32},
                                    {"status": "completed", "elapsed_s": 7}]
        path, images, audio, metrics = self.video(output_filename="clip", auto_free_vram=True)
        post, poll, again = self.request.call_args_list
        self.assertEqual(post.kwargs["payload"]["frames"], 12)
        self.assertEqual(poll.args[0], BASE + "/v1/videos/a%2Fb")
        self.assertEqual(poll, again)
        self.assertEqual(self.download.call_args.args[0], poll.args[0] + "/content")
        self.delete.assert_called_once_with(poll.args[0], method="DELETE", api_key="token", timeout=10)
        self.assertEqual(Path(path).read_bytes(), b"mp4")
        self.assertEqual((images, audio), ("images", "audio"))
        self.server.free_vram.assert_called_once_with(BASE, api_key="token")
        stats = json.loads(metrics)
        self.assertEqual(stats["output_path"], path)
        self.assertEqual(stats["server_elapsed_s"], 7)
        self.assertEqual(stats["checkpoint"], "model")

    def test_video_seconds_without_decode(self):
        self.request.return_value = {"id": "x", "status": "completed"}
        _, images, audio, metrics = self.video(False, seconds=2.5)
        self.assertNotIn("frames", self.request.call_args.kwargs["payload"])
        self.assertEqual(json.loads(metrics)["seconds"], 2.5)
        self.assertEqual((images, audio), (None, None))
        self.decode.assert_not_called()

    def test_failed_video_cleanup(self):
        self.request.return_value = {"id": "x", "status": "failed", "error": "GPU busy"}
        self.delete.side_effect = RuntimeError("cleanup failed")
        with self.assertRaisesRegex(RuntimeError, "GPU busy"):
            self.video()
        self.download.assert_not_called()
        self.delete.assert_called_once()
        self.request.return_value = {"id": "x", "status": "completed"}
        self.download.side_effect = RuntimeError("download failed")
        with self.assertRaisesRegex(RuntimeError, "download failed"):
            self.video()
        self.assertEqual(self.delete.call_count, 2)

    def test_poll_timeout_cleanup(self):
        self.request.return_value = {"id": "x", "status": "queued"}
        with patch.object(nodes.time, "monotonic", side_effect=[0, 3700]):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                self.video()
        self.delete.assert_called_once()

    def test_ideogram_generation_and_snapback(self):
        self.request.return_value = {"data": [{"b64_json": "cG5n"}]}
        self.replace(nodes, "tensor_to_data_uri", return_value="uri")
        decode = self.replace(nodes, "png_bytes_to_tensor", return_value="image")
        for extra in ({}, {"ref_image": "input"}, {"refs": {"refs": [{"data": "ref"}]}}):
            image, metrics = nodes.TelaFlowIdeogram().generate(ENGINE, "prompt", "64x64", 2, 12,
                                                              "on", **extra)
            endpoint = "/v1/images/" + ("edits" if extra else "generations")
            self.assertEqual(self.request.call_args.args[0], BASE + endpoint)
            self.assertEqual(json.loads(metrics)["endpoint"], endpoint)
            self.assertEqual(image, "image")
            decode.assert_called_with(b"png")
            payload = self.request.call_args.kwargs["payload"]
            if extra:
                self.assertEqual(payload["options"], ["--snapback", "on"])
                self.assertTrue(payload.get("image") == "uri" or payload.get("refs"))
            else:
                self.assertNotIn("options", payload)
        self.request.return_value = {"data": []}
        with self.assertRaisesRegex(RuntimeError, "b64_json"):
            nodes.TelaFlowIdeogram().generate(ENGINE, "p", "64x64", 2, 12, "off")

    def upscale(self, **kwargs):
        return nodes.TelaFlowUpscale().upscale("relayvsr", "x2", "int8", "6gb", True, **kwargs)

    def test_upscale_video(self):
        video = self.root / "input clip.mp4"
        video.write_bytes(b"input")
        self.server.run_upscale_cli.return_value = {"elapsed_s": 5}
        path, images, audio, metrics = self.upscale(video_path=str(video))
        self.assertEqual((images, audio), ("images", "audio"))
        self.decode.assert_called_once_with(path)
        self.assertEqual(json.loads(metrics)["upscaler"], "relayvsr:x2:quant=int8")
        self.assertEqual(self.server.run_upscale_cli.call_args.kwargs["input_path"], str(video))
        with self.assertRaises(ValueError):
            self.upscale(video_path=str(video), output_filename=str(video))
        self.assertTrue(video.exists())

    def test_upscale_image_cleanup(self):
        def render(**args):
            self.assertEqual(Path(args["input_path"]).read_bytes(), b"input")
            Path(args["output_path"]).write_bytes(b"output")
            return {"elapsed_s": 1}

        cli = self.server.run_upscale_cli
        cli.side_effect = render
        encode = self.replace(nodes, "tensor_to_png_bytes", return_value=b"input")
        decode = self.replace(nodes, "png_bytes_to_tensor", return_value="result")
        with patch.object(tempfile, "tempdir", str(self.root)):
            _, image, audio, _ = self.upscale(image="source")
            self.assertEqual((image, audio), ("result", None))
            decode.assert_called_once_with(b"output")
            self.assertFalse(Path(cli.call_args.kwargs["input_path"]).exists())
            cli.side_effect = RuntimeError("render")
            with self.assertRaisesRegex(RuntimeError, "render"):
                self.upscale(image="source")
            encode.side_effect = ValueError("encode")
            with self.assertRaisesRegex(ValueError, "encode"):
                self.upscale(image="source")
            self.assertEqual(list(self.root.glob("tela_up_in_*")), [])

    def test_vram_actions(self):
        execute = nodes.TelaFlowVRAMControl().execute
        self.server.free_vram.return_value = {"status": "freed"}
        self.assertEqual(json.loads(execute("free_vram", ENGINE)[0])["status"], "freed")
        self.server.free_vram.assert_called_once_with(BASE, api_key="token")
        self.server.active_url = BASE
        self.request.return_value = {"ok": True}
        self.assertTrue(json.loads(execute("health_check")[0])["ok"])
        self.assertEqual(self.request.call_args.args[0], BASE + "/health")
        self.assertEqual(json.loads(execute("stop_server")[0])["status"], "stopped")
        self.server.stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
