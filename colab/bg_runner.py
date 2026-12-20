#!/usr/bin/env python3
"""Remote helper (runs on Colab) for detached background job execution:
- Detached background process execution with stdout/stderr redirected to log files
- Short-poll status inspection (PID liveness, GPU telemetry, log tail, checkpoints)
- Optional Google Drive checkpoint mirroring (safe no-op if Drive is not mounted)
"""
import argparse
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

WORK_ROOT = "/content/svp_work"
LOG_DIR = os.path.join(WORK_ROOT, "logs")
CKPT_DIR = os.path.join(WORK_ROOT, "checkpoints")
DRIVE_CKPT_DIR = "/content/drive/MyDrive/svp_challenge_161/checkpoints"


def ensure_dirs():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        # Check zombie state via /proc
        stat_path = f"/proc/{pid}/stat"
        if os.path.exists(stat_path):
            with open(stat_path, "r") as f:
                parts = f.read().split()
                if len(parts) > 2 and parts[2] == "Z":
                    return False
        return True
    except OSError:
        return False


def cmd_start(args):
    ensure_dirs()
    job_id = args.job_id
    log_path = os.path.join(LOG_DIR, f"{job_id}.log")
    meta_path = os.path.join(LOG_DIR, f"{job_id}.meta.json")
    rc_path = os.path.join(LOG_DIR, f"{job_id}.rc")

    if os.path.exists(meta_path):
        try:
            old = json.load(open(meta_path))
            if old.get("pid") and pid_alive(int(old["pid"])):
                print(json.dumps({"status": "already_running", "meta": old}, indent=2))
                return
        except Exception:
            pass

    if os.path.exists(rc_path):
        os.remove(rc_path)

    wrapped = (
        f"({args.cmd}); EC=$?; echo $EC > {rc_path}; "
        f"echo \"[bg_runner] finished at $(date -u +%Y-%m-%dT%H:%M:%SZ) rc=$EC\""
    )
    with open(log_path, "ab") as log_f:
        header = f"\n=== [bg_runner] START {job_id} UTC={utc_now()} ===\nCMD: {args.cmd}\n".encode()
        log_f.write(header)
        log_f.flush()
        proc = subprocess.Popen(
            ["/bin/bash", "-lc", wrapped],
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            cwd=args.cwd or WORK_ROOT,
            start_new_session=True,
        )

    meta = {
        "job_id": job_id,
        "pid": proc.pid,
        "cmd": args.cmd,
        "cwd": args.cwd or WORK_ROOT,
        "started_utc": utc_now(),
        "log_path": log_path,
        "rc_path": rc_path,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps({"status": "started", "meta": meta}, indent=2))


def sync_drive():
    if not os.path.isdir("/content/drive/MyDrive"):
        return {"drive_mounted": False, "copied": 0}
    os.makedirs(DRIVE_CKPT_DIR, exist_ok=True)
    copied = 0
    for src in glob.glob(os.path.join(CKPT_DIR, "*")):
        if os.path.isfile(src):
            dst = os.path.join(DRIVE_CKPT_DIR, os.path.basename(src))
            if (not os.path.exists(dst)) or (os.path.getmtime(src) > os.path.getmtime(dst)):
                shutil.copy2(src, dst)
                copied += 1
    return {"drive_mounted": True, "copied": copied, "drive_dir": DRIVE_CKPT_DIR}


def gpu_summary():
    try:
        r = subprocess.run(
            "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader",
            shell=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return r.stdout.strip() if r.returncode == 0 else r.stderr.strip()
    except Exception as e:
        return f"error: {e}"


def cmd_status(args):
    ensure_dirs()
    job_id = args.job_id
    meta_path = os.path.join(LOG_DIR, f"{job_id}.meta.json")
    log_path = os.path.join(LOG_DIR, f"{job_id}.log")
    rc_path = os.path.join(LOG_DIR, f"{job_id}.rc")

    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else None
    alive = pid_alive(int(meta["pid"])) if (meta and meta.get("pid")) else False
    rc = None
    if os.path.exists(rc_path):
        try:
            rc = int(open(rc_path).read().strip())
        except Exception:
            rc = open(rc_path).read().strip()

    tail = ""
    log_bytes = 0
    if os.path.exists(log_path):
        log_bytes = os.path.getsize(log_path)
        with open(log_path, "r", errors="replace") as f:
            lines = f.readlines()
            tail = "".join(lines[-args.tail:])

    ckpts = []
    for p in sorted(glob.glob(os.path.join(CKPT_DIR, "*"))):
        if os.path.isfile(p):
            st = os.stat(p)
            ckpts.append({"name": os.path.basename(p), "bytes": st.st_size, "mtime": int(st.st_mtime)})

    drive_info = sync_drive() if args.sync_drive else {"drive_mounted": os.path.isdir("/content/drive/MyDrive")}

    out = {
        "utc": utc_now(),
        "job_id": job_id,
        "alive": alive,
        "rc": rc,
        "meta": meta,
        "log_bytes": log_bytes,
        "gpu": gpu_summary(),
        "checkpoints": ckpts,
        "drive": drive_info,
        "log_tail": tail,
    }
    print(json.dumps(out, indent=2))


def cmd_stop(args):
    meta_path = os.path.join(LOG_DIR, f"{args.job_id}.meta.json")
    if not os.path.exists(meta_path):
        print(json.dumps({"status": "not_found", "job_id": args.job_id}))
        return
    meta = json.load(open(meta_path))
    pid = int(meta["pid"])
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
        time.sleep(1)
        still = pid_alive(pid)
        print(json.dumps({"status": "sent_sigterm", "pid": pid, "still_alive": still}))
    except Exception as e:
        print(json.dumps({"status": "error", "pid": pid, "error": str(e)}))


def cmd_list(_args):
    ensure_dirs()
    jobs = []
    for p in sorted(glob.glob(os.path.join(LOG_DIR, "*.meta.json"))):
        try:
            m = json.load(open(p))
            m["alive"] = pid_alive(int(m["pid"]))
            rc_p = m.get("rc_path", "")
            m["rc"] = open(rc_p).read().strip() if (rc_p and os.path.exists(rc_p)) else None
            jobs.append(m)
        except Exception:
            pass
    print(json.dumps({"utc": utc_now(), "gpu": gpu_summary(), "jobs": jobs}, indent=2))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)

    ps = sub.add_parser("start")
    ps.add_argument("job_id")
    ps.add_argument("cmd")
    ps.add_argument("--cwd", default=WORK_ROOT)
    ps.set_defaults(func=cmd_start)

    pst = sub.add_parser("status")
    pst.add_argument("job_id")
    pst.add_argument("--tail", type=int, default=40)
    pst.add_argument("--sync-drive", action="store_true")
    pst.set_defaults(func=cmd_status)

    pk = sub.add_parser("stop")
    pk.add_argument("job_id")
    pk.set_defaults(func=cmd_stop)

    pl = sub.add_parser("list")
    pl.set_defaults(func=cmd_list)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
