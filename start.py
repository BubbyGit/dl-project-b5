import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

root = Path(__file__).resolve().parent
out = root / "runs" / "parallel"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def plan():
    from flipbench.config import load_experiment

    groups, names = {}, {}
    for name in ("table6", "translate"):
        exp = load_experiment(root / "configs" / f"{name}.yaml")
        for s in exp.runs():
            if s.key() in names:
                continue
            names[s.key()] = name
            groups.setdefault((s.seed, s.epochs, s.translate), []).append(s)
    return list(groups.values()), names


def worker(i):
    import fcntl

    from flipbench.data import load_cifar10
    from flipbench.envinfo import collect
    from flipbench.sweep import append_jsonl
    from flipbench.train import train, warmup

    groups, names = plan()
    data = load_cifar10(str(root / "cifar10"))
    warmup(data)
    sid = now() + "-gpu" + i
    append_jsonl(out / f"sessions-{i}.jsonl", dict(session=sid, gpu=i, environment=collect(), started_utc=now()))
    print("GPU", i, "ready", now())
    for j, group in enumerate(groups):
        with (out / f"group-{j:03}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            for n, s in enumerate(group):
                p = out / f"run-{j:03}-{n}.json"
                if p.exists():
                    continue
                r = train(data, s)
                r.update(experiment=names[s.key()], session=sid, finished_utc=now(), gpu=i)
                tmp = p.with_suffix(".tmp")
                tmp.write_text(json.dumps(r, allow_nan=False))
                tmp.replace(p)
                print(now(), s.key(), r["val_acc"], round(r["wall_time_s"], 2))


def save(groups):
    from flipbench.sweep import run_key

    rows = []
    for j, group in enumerate(groups):
        for n, s in enumerate(group):
            p = out / f"run-{j:03}-{n}.json"
            if p.exists():
                r = json.loads(p.read_text())
                if run_key(r) != s.key():
                    raise ValueError(f"{p} does not match the current config")
                rows.append(r)
    sessions = sorted(out.glob("sessions-*.jsonl"))
    (out / "sessions.jsonl").write_text("".join(p.read_text() for p in sessions))
    (out / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return len(rows)


def setup():
    import torch

    from flipbench.data import ensure_cached
    from flipbench.envinfo import collect, nvidia_smi_report

    n = torch.cuda.device_count()
    if not n:
        raise RuntimeError("No CUDA devices detected")
    ids = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = ids.split(",") if ids else list(map(str, range(n)))
    if len(devices) != n:
        raise RuntimeError("Check CUDA_VISIBLE_DEVICES")
    for i in range(n):
        if torch.ones(8, device=f"cuda:{i}").sum().item() != 8:
            raise RuntimeError(f"GPU {i} failed self-test")

    env = collect()
    path = out / "environment.json"
    if path.exists() and any(out.glob("run-*.json")):
        old = json.loads(path.read_text())
        keys = ["code", "torch", "torchvision", "cuda", "cudnn", "python"]
        if old["gpu"]["name"] != env["gpu"]["name"] or any(old[k] != env[k] for k in keys):
            raise RuntimeError("Different environment in runs/parallel")
    path.write_text(json.dumps(env, indent=2))
    (out / "nvidia-smi.txt").write_text(nvidia_smi_report() or "")
    for train in (True, False):
        ensure_cached(str(root / "cifar10"), train)
    return devices


def main():
    import fcntl

    out.mkdir(parents=True, exist_ok=True)
    with (out / "active.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        groups, names = plan()
        total = len(names)
        done = save(groups)
        print("Starting", total - done, "runs", flush=True)
        if done == total:
            return

        jobs = []
        try:
            for i, device in enumerate(setup()):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
                cmd = [sys.executable, "-u", str(root / "start.py"), str(i)]
                with (out / f"gpu{i}.log").open("a") as log:
                    jobs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
            while any(p.poll() is None for p in jobs):
                print(now(), save(groups), "/", total, flush=True)
                time.sleep(12)
        finally:
            for p in jobs:
                if p.poll() is None:
                    p.terminate()
            for p in jobs:
                p.wait()
            done = save(groups)

        if done != total or any(p.returncode for p in jobs):
            raise RuntimeError(f"{done}/{total} runs, see runs/parallel/gpu*.log")
        print(now(), done, "/", total)


if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if len(sys.argv) > 1:
        worker(sys.argv[1])
    else:
        main()
