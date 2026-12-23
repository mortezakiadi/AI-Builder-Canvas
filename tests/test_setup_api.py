"""Account and project helpers: python3 -m unittest tests/test_setup_api.py (no AWS calls)."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import setup_api as S  # noqa: E402


class SetupApiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        os.environ["RLC_HOME"] = os.path.join(self.tmp, "home")
        cfg = os.path.join(self.tmp, "config")
        open(cfg, "w").write("[default]\nregion = us-east-1\n[profile work]\nregion = eu-west-1\nsso_session = x\n")
        os.environ["AWS_CONFIG_FILE"] = cfg
        os.environ["AWS_SHARED_CREDENTIALS_FILE"] = os.path.join(self.tmp, "creds")
        open(os.environ["AWS_SHARED_CREDENTIALS_FILE"], "w").write("[keysonly]\naws_access_key_id = AKIAEXAMPLE\naws_secret_access_key = x\n")

    def test_profiles_are_names_only(self):
        ps = S.aws_profiles()
        self.assertEqual([p["name"] for p in ps], ["default", "keysonly", "work"])
        self.assertEqual(next(p for p in ps if p["name"] == "work"), {"name": "work", "region": "eu-west-1", "kind": "sso"})
        self.assertNotIn("AKIA", json.dumps(ps))

    def test_tokens_are_private_and_never_returned(self):
        acc = S.save_account({"profile": "work", "region": "eu-west-1", "secrets": {"HF_TOKEN": "hf_secret_value"}})
        self.assertEqual(acc["secrets"]["HF_TOKEN"], "saved in the canvas")
        self.assertNotIn("hf_secret_value", json.dumps(acc))
        p = os.path.join(os.environ["RLC_HOME"], "secrets.json")
        self.assertEqual(oct(os.stat(p).st_mode & 0o777), "0o600")
        self.assertEqual(S.hf_token(), "hf_secret_value")

    def test_preview_stays_inside_the_project_folder(self):
        proj = os.path.join(self.tmp, "proj", "data"); os.makedirs(proj)
        with open(os.path.join(proj, "rows.jsonl"), "w") as f:
            for i in range(30):
                f.write(json.dumps({"id": i, "messages": [{"role": "user", "content": f"q{i}"}]}) + "\n")
        r = S.preview({"folder": os.path.dirname(proj), "path": "data/rows.jsonl", "offset": 25, "limit": 10})
        self.assertEqual((r["total"], len(r["rows"]), r["rows"][0]["id"]), (30, 5, 25))
        r = S.preview({"folder": os.path.dirname(proj), "path": "data/rows.jsonl", "q": "q7"})
        self.assertEqual(r["matched"], 1)
        with self.assertRaises(ValueError):
            S.preview({"folder": os.path.dirname(proj), "path": "../config.json"})
        f = S.check_folder({"folder": os.path.dirname(proj)})
        self.assertEqual([d["path"] for d in f["data_files"]], ["data/rows.jsonl"])


if __name__ == "__main__":
    unittest.main()
