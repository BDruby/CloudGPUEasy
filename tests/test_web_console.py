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

from qwencolab_app.models import get_model_preset
from qwencolab_app.web_console import DeploymentManager, make_handler, recommended_ctx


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


class RecommendedCtxTest(unittest.TestCase):
    def test_auto_context_by_gpu_and_model(self):
        self.assertEqual(recommended_ctx(24, get_model_preset("muse-glimmer-15-ac-iq4xs")), 131072)
        self.assertEqual(recommended_ctx(24, get_model_preset("qwen4-sc117-iq4xs")), 65536)
        self.assertEqual(recommended_ctx(32, get_model_preset("qwen4-sc117-q4km")), 131072)
        self.assertEqual(recommended_ctx(16, get_model_preset("rvn-iq3m")), 16384)


if __name__ == "__main__":
    unittest.main()
