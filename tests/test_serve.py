"""Runner tests: python3 -m unittest tests/test_serve.py

Starts serve.py on a free port with this Python, runs a tiny script that
writes one metrics row, and checks the request guard.
"""
import http.client
import json
import os
import shutil
import socket
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import serve  # noqa: E402


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


class RunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = free_port()
        serve.Handler.python, serve.Handler.port = sys.executable, cls.port
        cls.srv = serve.ThreadingHTTPServer(("127.0.0.1", cls.port), serve.Handler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.made = []

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        for rid in cls.made:
            shutil.rmtree(os.path.join(serve.RUNS, rid), ignore_errors=True)

    def req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        h = {"Host": f"127.0.0.1:{self.port}", "Content-Type": "application/json", **(headers or {})}
        c.request(method, path, body=json.dumps(body) if body is not None else None, headers=h)
        r = c.getresponse()
        return r.status, json.loads(r.read() or b"{}")

    def test_guard_rejects_other_sites(self):
        self.assertEqual(self.req("GET", "/api/status", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.req("POST", "/api/run", {"script": "print(1)"}, headers={"Origin": "https://evil.example"})[0], 403)

    def test_run_lifecycle(self):
        script = ("import json, os\n"
                  "open(os.environ['RLC_METRICS_FILE'], 'a').write(json.dumps({'node_id': 'n1', 'step': 1, 'loss': 0.5}) + '\\n')\n"
                  "print('steps', os.environ.get('RLC_MAX_STEPS'))\n")
        st, meta = self.req("POST", "/api/run", {"name": "t", "script": script, "options": {"trial": True, "max_steps": 3, "train_rows": 4}})
        self.assertEqual(st, 200, meta)
        self.made.append(meta["id"])
        for _ in range(50):
            st, r = self.req("GET", "/api/runs/" + meta["id"])
            if r["status"] != "running":
                break
            time.sleep(0.1)
        self.assertEqual(r["status"], "finished", r)
        self.assertIn("steps 3", r["log"])
        self.assertEqual(r["metrics"][0]["loss"], 0.5)

    def test_bad_run_id_and_model(self):
        self.assertEqual(self.req("GET", "/api/runs/../../etc")[0], 404)
        st, _ = self.req("POST", "/api/run", {"script": "print(1)", "options": {"trial": True, "model": "x; rm -rf /"}})
        self.assertEqual(st, 400)


if __name__ == "__main__":
    unittest.main()


class ChatGuardTest(unittest.TestCase):
    def test_chat_rejects_bad_requests_without_calling_aws(self):
        port = free_port()
        serve.Handler.python, serve.Handler.port = sys.executable, port
        srv = serve.ThreadingHTTPServer(("127.0.0.1", port), serve.Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            c.request("POST", "/api/chat", body=json.dumps({"catalog": "x", "messages": []}), headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"})
            self.assertIn(c.getresponse().status, (400, 503))
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            c.request("POST", "/api/chat", body="{}", headers={"Host": f"127.0.0.1:{port}", "Origin": "https://evil.example"})
            self.assertEqual(c.getresponse().status, 403)
        finally:
            srv.shutdown()


class DesignStoreTest(RunnerTest):
    """Designs are files under RLC_HOME (outside the repository)."""
    def test_save_list_open_delete(self):
        import tempfile
        home = tempfile.mkdtemp()
        old = (serve.HOME, serve.DESIGNS)
        serve.HOME, serve.DESIGNS = home, os.path.join(home, "designs")
        try:
            g = {"name": "My / design", "nodes": [{"id": "n1", "type_id": "base_model"}], "edges": []}
            st, r = self.req("POST", "/api/design", {"name": "My / design", "graph": g, "saved_at": "2026-12-23T10:00:00"})
            self.assertEqual(st, 200, r)
            self.assertTrue(r["file"].startswith(home))
            self.assertEqual(oct(os.stat(r["file"]).st_mode & 0o777), "0o600")
            st, r = self.req("GET", "/api/designs")
            self.assertEqual([d["name"] for d in r["designs"]], ["My / design"])
            st, r = self.req("GET", "/api/design?name=My%20%2F%20design")
            self.assertEqual(r["graph"]["nodes"][0]["type_id"], "base_model")
            st, r = self.req("POST", "/api/autosave", {"graph": g})
            st, r = self.req("GET", "/api/autosave")
            self.assertEqual(r["graph"]["name"], "My / design")
            self.req("POST", "/api/design/delete", {"name": "My / design"})
            st, r = self.req("GET", "/api/designs")
            self.assertEqual(r["designs"], [])
            st, r = self.req("POST", "/api/design", {"graph": "nope"})
            self.assertEqual(st, 400)
        finally:
            serve.HOME, serve.DESIGNS = old
            shutil.rmtree(home, ignore_errors=True)
