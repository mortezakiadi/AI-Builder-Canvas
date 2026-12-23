"""Account and project settings for Deploy, read from this computer (used by serve.py).

Nothing here is written into the repository. Settings live in ~/.ai-builder-canvas (or RLC_HOME):
  account.json   the AWS profile and Region you chose (no secrets)
  secrets.json   tokens you typed into the canvas, readable only by your user (0600)
Tokens are never sent back to the browser; the API only says whether one is set.
AWS calls use boto3 with the profile you pick, read-only: who am I, quotas, which clusters
and buckets exist, whether the judge models exist in the Region.
"""
from __future__ import annotations

import configparser
import csv
import io
import json
import os
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request

DATA_EXT = (".jsonl", ".json", ".csv", ".parquet")
SKIP_DIRS = {".git", "node_modules", "__pycache__", "results", ".venv", "venv", ".worktrees", "runs"}


def home() -> str:
    return os.environ.get("RLC_HOME") or os.path.join(os.path.expanduser("~"), ".ai-builder-canvas")


def _read(name: str) -> dict:
    p = os.path.join(home(), name)
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return {}


def _write(name: str, obj: dict) -> None:
    os.makedirs(home(), exist_ok=True)
    p = os.path.join(home(), name)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.chmod(tmp, 0o600)
    os.replace(tmp, p)


# ---------------------------------------------------------------- account
def aws_profiles() -> list[dict]:
    """Profile names and their Region from ~/.aws/config and ~/.aws/credentials. No keys are read out."""
    out: dict[str, dict] = {}
    cfg = configparser.RawConfigParser()
    cfg.read(os.environ.get("AWS_CONFIG_FILE") or os.path.expanduser("~/.aws/config"))
    for sec in cfg.sections():
        name = sec[8:] if sec.startswith("profile ") else (sec if sec == "default" else None)
        if not name:
            continue
        kind = "sso" if cfg.has_option(sec, "sso_start_url") or cfg.has_option(sec, "sso_session") else \
            ("role" if cfg.has_option(sec, "role_arn") else ("process" if cfg.has_option(sec, "credential_process") else "keys"))
        out[name] = {"name": name, "region": cfg.get(sec, "region", fallback=""), "kind": kind}
    creds = configparser.RawConfigParser()
    creds.read(os.environ.get("AWS_SHARED_CREDENTIALS_FILE") or os.path.expanduser("~/.aws/credentials"))
    for sec in creds.sections():
        out.setdefault(sec, {"name": sec, "region": "", "kind": "keys"})
    return sorted(out.values(), key=lambda p: (p["name"] != "default", p["name"]))


def secret_status() -> dict:
    s = _read("secrets.json")
    hf_cli = os.path.exists(os.path.expanduser("~/.cache/huggingface/token"))
    return {"HF_TOKEN": "saved in the canvas" if s.get("HF_TOKEN") else ("from huggingface-cli login" if hf_cli else ("from the environment" if os.environ.get("HF_TOKEN") else "")),
            "WANDB_API_KEY": "saved in the canvas" if s.get("WANDB_API_KEY") else ("from the environment" if os.environ.get("WANDB_API_KEY") else "")}


def hf_token() -> str:
    t = _read("secrets.json").get("HF_TOKEN") or os.environ.get("HF_TOKEN") or ""
    p = os.path.expanduser("~/.cache/huggingface/token")
    if not t and os.path.exists(p):
        t = open(p).read().strip()
    return t


def get_account() -> dict:
    return {**_read("account.json"), "secrets": secret_status(), "profiles": aws_profiles(), "folder": home()}


def save_account(body: dict) -> dict:
    acc = _read("account.json")
    for k in ("profile", "region"):
        if k in body:
            acc[k] = str(body[k] or "")[:100]
    _write("account.json", acc)
    sec = body.get("secrets") or {}
    if sec:
        s = _read("secrets.json")
        for k in ("HF_TOKEN", "WANDB_API_KEY"):
            if k in sec:
                v = str(sec[k] or "").strip()
                if v:
                    s[k] = v
                else:
                    s.pop(k, None)
        _write("secrets.json", s)
    return get_account()


def _hf_model(model_id: str) -> dict:
    """Is this Hugging Face model public, gated or private? (Hub API; a token is used if there is one.)"""
    if not re.match(r"^[\w.-]+/[\w.-]+$", model_id or ""):
        return {"id": model_id, "status": "not a Hub id"}
    req = urllib.request.Request(f"https://huggingface.co/api/models/{model_id}")
    t = hf_token()
    if t:
        req.add_header("Authorization", "Bearer " + t)
    try:
        d = json.load(urllib.request.urlopen(req, timeout=6))
        gated = d.get("gated")
        return {"id": model_id, "status": "gated" if gated else ("private" if d.get("private") else "public")}
    except urllib.error.HTTPError as e:
        return {"id": model_id, "status": "needs a token or does not exist" if e.code in (401, 403, 404) else f"Hub error {e.code}"}
    except Exception as e:  # offline
        return {"id": model_id, "status": "could not reach the Hub: " + type(e).__name__}


def check_account(body: dict) -> dict:
    """Read-only checks with the chosen profile. Each check reports on its own, so one failure does not hide the rest."""
    profile, region = body.get("profile") or None, body.get("region") or "us-west-2"
    out = {"profile": profile, "region": region, "checks": []}
    add = lambda key, ok, text, **kw: out["checks"].append({"key": key, "ok": ok, "text": text, **kw})
    try:
        import boto3
        from botocore.config import Config
    except ImportError:
        add("boto3", False, "The Python that runs serve.py has no boto3, so AWS cannot be checked (pip install boto3).")
        return out
    cfg = Config(connect_timeout=5, read_timeout=12, retries={"max_attempts": 1})
    try:
        sess = boto3.Session(profile_name=profile, region_name=region)
        ident = sess.client("sts", config=cfg).get_caller_identity()
        out["account"] = ident["Account"]
        role = ident["Arn"].split(":", 5)[-1]
        add("identity", True, f"Signs in as {role} in account {ident['Account']}.", account=ident["Account"])
    except Exception as e:
        msg = str(e)
        hint = "Sign in first (aws sso login --profile …)" if "sso" in msg.lower() or "token" in msg.lower() else msg[:200]
        add("identity", False, f"Could not sign in with this profile: {hint}")
        return out
    need = int(body.get("need_vcpu") or 0)
    try:
        q = sess.client("service-quotas", config=cfg).get_service_quota(ServiceCode="ec2", QuotaCode="L-DB2E81BA")["Quota"]["Value"]
        add("quota", q >= need, f"GPU quota (Running On-Demand G and VT instances): {int(q)} vCPUs; this pipeline needs at least {need}." +
            ("" if q >= need else " Ask for more in Service Quotas, or pick a Region with room."), value=q, need=need)
    except Exception as e:
        add("quota", False, "Could not read the GPU quota: " + type(e).__name__)
    try:
        clusters = sess.client("eks", config=cfg).list_clusters().get("clusters", [])
        out["clusters"] = clusters
        add("clusters", True, f"EKS clusters in {region}: {', '.join(clusters) if clusters else 'none'}.")
    except Exception as e:
        add("clusters", False, "Could not list EKS clusters: " + type(e).__name__)
    try:
        buckets = [b["Name"] for b in sess.client("s3", config=cfg).list_buckets().get("Buckets", []) if b["Name"].startswith("rl-canvas-")]
        out["buckets"] = buckets
    except Exception:
        out["buckets"] = []
    judges = [j for j in body.get("judges") or [] if j]
    if judges:
        br = sess.client("bedrock", config=cfg)
        for j in judges:
            try:
                if re.match(r"^(us|eu|apac|global)\.", j):
                    br.get_inference_profile(inferenceProfileIdentifier=j)
                else:
                    br.get_foundation_model(modelIdentifier=j)
                add("bedrock:" + j, True, f"Judge model {j} is available in {region}.")
            except Exception as e:
                add("bedrock:" + j, False, f"Judge model {j} was not found in {region} ({type(e).__name__}). Pick another Region or enable the model in Bedrock.")
    for mid in body.get("base_models") or []:
        r = _hf_model(mid)
        tok = secret_status()["HF_TOKEN"]
        ok = r["status"] == "public" or (r["status"] in ("gated", "private") and bool(tok))
        why = {"public": "public, no token needed", "gated": "gated: you need a Hugging Face token and to accept its licence on the Hub",
               "private": "private: you need a token with access"}.get(r["status"], r["status"])
        add("hf:" + mid, ok, f"Base model {mid}: {why}." + (f" Token: {tok}." if tok and r["status"] != "public" else ""))
    return out


# ---------------------------------------------------------------- project
def _folder(path: str) -> str:
    return os.path.realpath(os.path.expanduser(str(path or "")))


def check_folder(body: dict) -> dict:
    d = _folder(body.get("folder"))
    out = {"folder": d, "exists": os.path.isdir(d)}
    if not out["exists"]:
        return out
    try:
        if subprocess.run(["git", "-C", d, "rev-parse", "--git-dir"], capture_output=True, timeout=5).returncode == 0:
            head = subprocess.run(["git", "-C", d, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip()
            dirty = subprocess.run(["git", "-C", d, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=10).stdout.splitlines()
            out["git"] = {"head": head, "uncommitted": len(dirty)}
    except Exception:
        pass
    files = []
    for root, dirs, names in os.walk(d):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.startswith(".")]
        if root[len(d):].count(os.sep) > 3:
            dirs[:] = []
        for n in names:
            if n.endswith(DATA_EXT):
                p = os.path.join(root, n)
                files.append({"path": os.path.relpath(p, d), "bytes": os.path.getsize(p)})
        if len(files) > 200:
            break
    out["data_files"] = sorted(files, key=lambda f: f["path"])[:200]
    return out


def _rows_from_file(p: str) -> tuple[list, int]:
    if p.endswith(".jsonl"):
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    elif p.endswith(".json"):
        d = json.load(open(p, encoding="utf-8"))
        rows = d if isinstance(d, list) else (d.get("data") or d.get("rows") or [d])
    elif p.endswith(".csv"):
        rows = list(csv.DictReader(open(p, encoding="utf-8", newline="")))
    elif p.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq  # optional
        except ImportError:
            raise ValueError("Reading .parquet needs pyarrow in the Python that runs serve.py.")
        rows = pq.read_table(p).to_pylist()
    else:
        raise ValueError("Only .jsonl, .json, .csv and .parquet files can be previewed.")
    return rows, len(rows)


def _hf_rows(ds: str, offset: int, limit: int) -> tuple[list, int]:
    base = "https://datasets-server.huggingface.co"
    q = urllib.parse.quote(ds, safe="")
    splits = json.load(urllib.request.urlopen(f"{base}/splits?dataset={q}", timeout=8)).get("splits", [])
    sp = next((s for s in splits if s.get("split") == "train"), splits[0] if splits else None)
    if not sp:
        raise ValueError("The Hub lists no splits for this dataset.")
    url = f"{base}/rows?dataset={q}&config={urllib.parse.quote(sp['config'])}&split={urllib.parse.quote(sp['split'])}&offset={offset}&length={min(limit, 100)}"
    d = json.load(urllib.request.urlopen(url, timeout=10))
    return [r["row"] for r in d.get("rows", [])], int(d.get("num_rows_total") or 0)


def preview(body: dict) -> dict:
    """Rows of a dataset: a file inside the project folder, or a Hugging Face Hub id."""
    path, offset, limit = str(body.get("path") or ""), max(0, int(body.get("offset") or 0)), max(1, min(int(body.get("limit") or 25), 200))
    query = str(body.get("q") or "").lower()
    if path.endswith(DATA_EXT) and not path.startswith("s3://"):
        folder = _folder(body.get("folder"))
        p = os.path.realpath(os.path.join(folder, path)) if not os.path.isabs(path) else os.path.realpath(path)
        if not folder or not (p == folder or p.startswith(folder + os.sep)) or not os.path.isfile(p):
            raise ValueError(f"{path} was not found inside the project folder {folder}.")
        rows, total = _rows_from_file(p)
        if query:
            rows = [r for r in rows if query in json.dumps(r, ensure_ascii=False).lower()]
        return {"source": "file", "path": p, "total": total, "matched": len(rows), "offset": offset, "rows": rows[offset:offset + limit]}
    if path.startswith("s3://"):
        raise ValueError("Files in S3 are previewed after deployment; preview the same file in your project folder instead.")
    rows, total = _hf_rows(path, offset, limit)
    if query:
        rows = [r for r in rows if query in json.dumps(r, ensure_ascii=False).lower()]
    return {"source": "hub", "path": path, "total": total, "matched": len(rows), "offset": offset, "rows": rows}
