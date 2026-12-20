#!/usr/bin/env python3
"""Colab Runtime HTTP file-transfer client using runtime proxy connectionInfo.

Handles HTTP file upload, download, directory listing, log tailing,
and checkpoint synchronization against a live Colab runtime proxy.
"""
import argparse
import base64
import json
import os
import requests

DEFAULT_CONN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".runtime_conn.json")
LOCAL_CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")


def load_conn(path=DEFAULT_CONN_PATH):
    with open(path, "r") as f:
        d = json.load(f)
    ci = d.get("connectionInfo", d)
    return {
        "url": ci["url"].rstrip("/"),
        "token": ci["token"],
        "expireTime": ci.get("expireTime"),
        "runtime": d.get("runtime"),
        "session": d.get("session"),
    }


class ColabFileClient:
    def __init__(self, url: str, token: str):
        self.url = url.rstrip("/")
        self.token = token
        self.session = requests.Session()
        self.session.headers.update({"X-Colab-Runtime-Proxy-Token": token})

    def mkdir_p(self, remote_dir: str):
        parts = [p for p in remote_dir.strip("/").split("/") if p]
        cur = ""
        for p in parts:
            cur = f"{cur}/{p}" if cur else p
            g = self.session.get(f"{self.url}/api/contents/{cur}", params={"content": 0}, timeout=20)
            if g.status_code == 200:
                continue
            r = self.session.put(
                f"{self.url}/api/contents/{cur}",
                json={"type": "directory"},
                timeout=30,
            )
            if r.status_code not in (200, 201, 409):
                raise RuntimeError(f"mkdir {cur} failed: PUT {r.status_code} {r.text[:200]}")

    def upload_file(self, local_path: str, remote_path: str, chunk_bytes: int = 20 * 1024 * 1024):
        remote_path = remote_path.lstrip("/")
        parent = os.path.dirname(remote_path)
        if parent:
            self.mkdir_p(parent)
        with open(local_path, "rb") as f:
            data = f.read()
        if len(data) <= chunk_bytes:
            payload = {
                "type": "file",
                "format": "base64",
                "content": base64.b64encode(data).decode("ascii"),
            }
            r = self.session.put(f"{self.url}/api/contents/{remote_path}", json=payload, timeout=120)
            r.raise_for_status()
            return r.json()
        total_chunks = (len(data) + chunk_bytes - 1) // chunk_bytes
        last_resp = None
        for idx in range(total_chunks):
            chunk_data = data[idx * chunk_bytes:(idx + 1) * chunk_bytes]
            chunk_num = -1 if (idx == total_chunks - 1) else (idx + 1)
            payload = {
                "type": "file",
                "format": "base64",
                "chunk": chunk_num,
                "content": base64.b64encode(chunk_data).decode("ascii"),
            }
            r = self.session.put(f"{self.url}/api/contents/{remote_path}", json=payload, timeout=120)
            r.raise_for_status()
            last_resp = r.json()
        return last_resp

    def download_file(self, remote_path: str, local_path: str):
        remote_path = remote_path.lstrip("/")
        os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
        with self.session.get(f"{self.url}/files/{remote_path}", stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(local_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        return os.path.getsize(local_path)

    def get_bytes(self, remote_path: str, tail_bytes: int = None):
        remote_path = remote_path.lstrip("/")
        headers = {}
        if tail_bytes is not None:
            headers["Range"] = f"bytes=-{tail_bytes}"
        r = self.session.get(f"{self.url}/files/{remote_path}", headers=headers, timeout=30)
        if r.status_code == 416 and tail_bytes is not None:
            r = self.session.get(f"{self.url}/files/{remote_path}", timeout=30)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.content

    def list_dir(self, remote_dir: str):
        remote_dir = remote_dir.lstrip("/")
        r = self.session.get(f"{self.url}/api/contents/{remote_dir}", timeout=30)
        r.raise_for_status()
        return r.json().get("content", [])


def main():
    p = argparse.ArgumentParser(description="Official Colab HTTP file client")
    p.add_argument("--conn", default=DEFAULT_CONN_PATH)
    sub = p.add_subparsers(dest="cmd", required=True)

    pu = sub.add_parser("upload")
    pu.add_argument("local_path")
    pu.add_argument("remote_path")

    pd = sub.add_parser("download")
    pd.add_argument("remote_path")
    pd.add_argument("local_path")

    pl = sub.add_parser("ls")
    pl.add_argument("remote_dir")

    ps = sub.add_parser("sync-ckpts")
    ps.add_argument("--remote-dir", default="content/svp_work/checkpoints")
    ps.add_argument("--local-dir", default=LOCAL_CKPT_DIR)

    pt = sub.add_parser("job-log")
    pt.add_argument("job_id")
    pt.add_argument("--bytes", type=int, default=8192)

    args = p.parse_args()
    cfg = load_conn(args.conn)
    cli = ColabFileClient(cfg["url"], cfg["token"])

    if args.cmd == "upload":
        res = cli.upload_file(args.local_path, args.remote_path)
        print(json.dumps({"uploaded": args.remote_path, "size": res.get("size")}, indent=2))
    elif args.cmd == "download":
        sz = cli.download_file(args.remote_path, args.local_path)
        print(json.dumps({"downloaded": args.local_path, "bytes": sz}, indent=2))
    elif args.cmd == "ls":
        items = cli.list_dir(args.remote_dir)
        print(json.dumps([{"name": i["name"], "type": i["type"], "size": i.get("size")} for i in items], indent=2))
    elif args.cmd == "sync-ckpts":
        os.makedirs(args.local_dir, exist_ok=True)
        items = cli.list_dir(args.remote_dir)
        synced = []
        for it in items:
            if it.get("type") == "file":
                rpath = it["path"]
                lpath = os.path.join(args.local_dir, it["name"])
                sz = cli.download_file(rpath, lpath)
                synced.append({"name": it["name"], "bytes": sz})
        print(json.dumps({"synced": synced}, indent=2))
    elif args.cmd == "job-log":
        rc_b = cli.get_bytes(f"content/svp_work/logs/{args.job_id}.rc")
        log_b = cli.get_bytes(f"content/svp_work/logs/{args.job_id}.log", tail_bytes=args.bytes)
        print(f"=== job={args.job_id} rc={rc_b.decode().strip() if rc_b else 'RUNNING'} ===")
        if log_b is not None:
            print(log_b.decode("utf-8", errors="replace"))
        else:
            print("(log file not found yet)")


if __name__ == "__main__":
    main()
