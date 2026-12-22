"""End-to-end tests for the Web console + gateway in demo mode (no GPU)."""

import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
import tempfile

from qwencolab_app import gpu_hub
from qwencolab_app.models import get_model_preset
from qwencolab_app.web_console import Deployment, DeploymentManager, make_handler, recommended_ctx


class WebConsoleDemoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.manager = DeploymentManager(demo=True, registry_path=Path(cls.tmp.name) / "reg.json")
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.manager))
        cls.server.daemon_threads = True
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.tmp.cleanup()

    def call(self, method, path, payload=None, headers=None):
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={"Content-Type": "application/json", **(headers or {})},
            method=method,
        )
        try:
            with self.opener.open(req, timeout=15) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def wait_ready(self, dep_id, timeout=15):
        deadline = time.time() + timeout
        while time.time() < deadline:
            _, dep = self.call("GET", f"/api/deployments/{dep_id}")
            if dep["status"] in ("ready", "error"):
                return dep
            time.sleep(0.3)
        self.fail("deployment did not become ready")

    def test_catalog_and_parallel_deployments_and_gateway(self):
        status, catalog = self.call("GET", "/api/catalog")
        self.assertEqual(status, 200)
        self.assertIn("demo", [p["key"] for p in catalog["providers"]])
        self.assertTrue(catalog["llm_models"])

        # Two deployments created back-to-back must boot in parallel.
        ids = []
        for name in ("并行一号", "并行二号"):
            status, dep = self.call("POST", "/api/deployments",
                                    {"provider": "demo", "app": "llm", "name": name})
            self.assertEqual(status, 201)
            self.assertTrue(dep["api_key"].startswith("sk-cge-"))
            self.assertNotIn("control_token", dep)
            ids.append(dep)
        ready = [self.wait_ready(d["id"]) for d in ids]
        self.assertTrue(all(d["status"] == "ready" for d in ready))
        self.assertNotEqual(ready[0]["api_key"], ready[1]["api_key"])

        dep = ready[0]
        auth = {"Authorization": f"Bearer {dep['api_key']}"}

        status, models = self.call("GET", "/v1/models", headers=auth)
        self.assertEqual(status, 200)
        self.assertEqual(models["data"][0]["id"], dep["model_alias"])

        status, chat = self.call("POST", "/v1/chat/completions",
                                 {"model": dep["model_alias"],
                                  "messages": [{"role": "user", "content": "hi"}]}, headers=auth)
        self.assertEqual(status, 200)
        self.assertIn("演示部署", chat["choices"][0]["message"]["content"])

        status, resp = self.call("POST", "/v1/responses",
                                 {"model": dep["model_alias"], "input": "hi"}, headers=auth)
        self.assertEqual(status, 200)
        self.assertEqual(resp["status"], "completed")

        # Wrong key is rejected; keys route to exactly one deployment.
        status, _ = self.call("POST", "/v1/chat/completions",
                              {"messages": []}, headers={"Authorization": "Bearer sk-cge-wrong"})
        self.assertEqual(status, 401)

        status, test = self.call("POST", f"/api/deployments/{dep['id']}/test", {})
        self.assertEqual(status, 200)
        self.assertTrue(test["ok"])

        # Switch app on the same base, then stop and delete.
        status, _ = self.call("POST", f"/api/deployments/{dep['id']}/switch",
                              {"app": "comfyui", "preset_key": "h3-abiray-q4km"})
        self.assertEqual(status, 200)
        dep2 = self.wait_ready(dep["id"])
        self.assertEqual(dep2["app"], "comfyui")

        status, _ = self.call("POST", f"/api/deployments/{dep['id']}/stop", {})
        self.assertEqual(status, 200)
        deadline = time.time() + 10
        while time.time() < deadline:
            _, dep3 = self.call("GET", f"/api/deployments/{dep['id']}")
            if dep3["status"] == "stopped":
                break
            time.sleep(0.3)
        self.assertEqual(dep3["status"], "stopped")

        status, _ = self.call("POST", f"/api/deployments/{dep['id']}/delete", {})
        self.assertEqual(status, 200)


class DetachedLifecycleTest(unittest.TestCase):
    """Detached (console restarted, cloud base still billing) must not fall
    through the cracks: max-hours auto-stop, honest stop, no record delete."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.manager = DeploymentManager(demo=False,
                                         registry_path=Path(self.tmp.name) / "reg.json")

    def tearDown(self):
        self.tmp.cleanup()

    def add(self, **kw):
        dep = Deployment(id=kw.pop("id", "dep_test"), name="t",
                         provider=kw.pop("provider", "modal"), **kw)
        self.manager._deps[dep.id] = dep
        return dep

    def test_detached_cannot_be_deleted(self):
        dep = self.add(status="detached", sandbox_id="sb-1")
        with self.assertRaises(ValueError):
            self.manager.delete(dep.id)
        self.assertIn(dep.id, self.manager._deps)

    def test_detached_max_hours_auto_stop(self):
        dep = self.add(status="detached", started_at=time.time() - 5 * 3600,
                       max_hours=4.0)
        stopped = []
        self.manager.stop = lambda dep_id: stopped.append(dep_id)
        self.manager._poll_once()
        self.assertEqual(stopped, [dep.id])

    def test_kaggle_detached_stop_failure_is_not_fake_stopped(self):
        dep = self.add(provider="kaggle", status="detached",
                       ctrl_url="https://hub.example", account="someone")

        class DeadHub:
            def __init__(self, *a):
                pass

            def shutdown_hub(self, timeout=12.0):
                return False, "connection refused"

        orig = gpu_hub.HubClient
        gpu_hub.HubClient = DeadHub
        try:
            self.manager._stop(dep.id)
        finally:
            gpu_hub.HubClient = orig
        self.assertEqual(dep.status, "error")
        self.assertIn("未确认", dep.error)

    def test_reattach_refreshes_app_and_upstream(self):
        dep = self.add(provider="kaggle", status="detached", app="comfyui",
                       ctrl_url="https://hub.example",
                       upstream_url="https://old.example")

        class LiveHub:
            def __init__(self, *a):
                pass

            def check_health(self, timeout=5.0):
                return True

            def get_status(self, timeout=8.0):
                return {"state": "ready", "active_app": "llm",
                        "app_url": "https://new.example/"}

        orig = gpu_hub.HubClient
        gpu_hub.HubClient = LiveHub
        try:
            self.manager._reattach(dep.id)
        finally:
            gpu_hub.HubClient = orig
        self.assertEqual(dep.status, "ready")
        self.assertEqual(dep.app, "llm")
        self.assertEqual(dep.upstream_url, "https://new.example")

    def test_reattach_does_not_resurrect_stopped(self):
        dep = self.add(status="stopped", ctrl_url="https://hub.example")
        self.manager._reattach(dep.id)
        self.assertEqual(dep.status, "stopped")


class RecommendedCtxTest(unittest.TestCase):
    def test_auto_context_by_gpu_and_model(self):
        self.assertEqual(recommended_ctx(24, get_model_preset("muse-glimmer-15-ac-iq4xs")), 131072)
        self.assertEqual(recommended_ctx(24, get_model_preset("qwen4-sc117-iq4xs")), 65536)
        self.assertEqual(recommended_ctx(32, get_model_preset("qwen4-sc117-q4km")), 131072)
        self.assertEqual(recommended_ctx(16, get_model_preset("rvn-iq3m")), 16384)


if __name__ == "__main__":
    unittest.main()
