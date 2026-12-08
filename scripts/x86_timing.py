#!/usr/bin/env python3
"""Time the built container under Docker CPU caps (used by .github/workflows/x86-timing.yml).

For each configuration (CPU cap, thread setting, mode) a fresh container is started with
``docker run --cpus=<cap>`` and the documented hardening flags. Recorded per configuration:
start-up time (``docker run`` to ``/api/health`` reporting ``model_loaded``), one warm-up
request, then N timed requests (client wall time and the server's ``timings_ms``), and
memory (cgroup ``memory.peak`` over the container's life, and the highest sampled working
set, i.e. ``memory.current`` minus ``inactive_file`` as ``docker stats`` shows it).

The test pictures are synthetic and generated inside the image (same recipe as
scripts/smoke.py); they are written to a temporary directory and never kept.

Standard library only; runs on the CI host, not in the container.

    python3 scripts/x86_timing.py --image cobb-angle-api:ci --json timing.json --markdown timing.md
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

PORT = 18000
BASE = f"http://127.0.0.1:{PORT}"
NAME = "cobb-timing"

# mode id -> (label, container env, query string, picture)
MODES = {
    "default": ("defaults", {}, "", "film"),
    "photo_primary": ("photo=always&angle_source=primary", {}, "photo=always&angle_source=primary", "photo"),
    "single": ("SPINECOBB_COMMITTEE=0", {"SPINECOBB_COMMITTEE": "0"}, "", "film"),
    "single_notta": ("SPINECOBB_COMMITTEE=0, tta=false", {"SPINECOBB_COMMITTEE": "0"}, "tta=false", "film"),
}

# (cpus, threads, mode); threads None = the image's default (SPINECOBB_THREADS=2)
DEFAULT_PLAN = (
    [(2, None, m) for m in MODES]
    + [(1, None, m) for m in ("default", "photo_primary", "single", "single_notta")]
    + [(1, 1, m) for m in ("default", "photo_primary", "single", "single_notta")]
)

# Runs inside the image (numpy + OpenCV available): a synthetic grey "film" and a synthetic
# colour "photo of a film" at phone-photo size, both following scripts/smoke.py.
GEN = r"""
import sys, numpy as np, cv2
rng = np.random.default_rng(0)
img = np.linspace(40, 200, 2048)[:, None] * np.ones((1, 800)) + rng.normal(0, 8, (2048, 800))
img = np.clip(img, 0, 255).astype(np.uint8)
if sys.argv[1] == "film":
    ok, buf = cv2.imencode(".png", img)
else:
    s = 1.95
    W, H = int(1000 * s), int(1400 * s)
    fw, fh = int(400 * s), int(1024 * s)
    film = cv2.resize(img, (fw, fh))
    canvas = np.full((H, W, 3), 235, np.uint8)
    src = np.float32([[0, 0], [fw - 1, 0], [fw - 1, fh - 1], [0, fh - 1]])
    dst = np.float32([[290, 150], [700, 180], [680, 1250], [260, 1230]]) * s
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(cv2.cvtColor(film, cv2.COLOR_GRAY2BGR), M, (W, H))
    mask = cv2.warpPerspective(np.ones(film.shape, np.uint8), M, (W, H)) > 0
    canvas[mask] = warped[mask]
    canvas[..., 0] = np.clip(canvas[..., 0].astype(int) + 10, 0, 255)
    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
sys.stdout.buffer.write(buf.tobytes())
"""


def sh(*args: str, check: bool = True, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(list(args), check=check, capture_output=True, **kw)


def generate(image: str, kind: str, out: Path) -> Path:
    r = subprocess.run(["docker", "run", "--rm", "-i", "--network", "none", "--entrypoint", "python",
                        image, "-", kind], input=GEN.encode(), capture_output=True, check=True)
    out.write_bytes(r.stdout)
    return out


def multipart(path: Path) -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    ctype = "image/png" if path.suffix == ".png" else "image/jpeg"
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{b}--\r\n".encode()
    return body, f"multipart/form-data; boundary={b}"


def health() -> dict | None:
    try:
        with urllib.request.urlopen(BASE + "/api/health", timeout=2) as r:
            return json.load(r)
    except Exception:
        return None


def post(body: bytes, ctype: str, query: str) -> tuple[float, dict]:
    url = BASE + "/api/measure" + (f"?{query}" if query else "")
    req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": ctype})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        payload = json.load(r)
        status = r.status
    dt = time.perf_counter() - t0
    if status != 200:
        raise RuntimeError(f"HTTP {status}")
    return dt, payload


class CgroupSampler(threading.Thread):
    """Samples the container's cgroup v2 memory from the host."""

    def __init__(self, cg: Path | None):
        super().__init__(daemon=True)
        self.cg, self.stop_evt = cg, threading.Event()
        self.max_ws = 0
        self.max_current = 0

    def sample(self) -> None:
        if self.cg is None:
            return
        try:
            cur = int((self.cg / "memory.current").read_text())
            inactive = 0
            for line in (self.cg / "memory.stat").read_text().splitlines():
                k, v = line.split()
                if k == "inactive_file":
                    inactive = int(v)
            self.max_current = max(self.max_current, cur)
            self.max_ws = max(self.max_ws, cur - inactive)
        except (OSError, ValueError):
            pass

    def run(self) -> None:
        while not self.stop_evt.is_set():
            self.sample()
            time.sleep(0.2)


def cgroup_dir(container: str) -> Path | None:
    pid = sh("docker", "inspect", "-f", "{{.State.Pid}}", container).stdout.decode().strip()
    try:
        for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                p = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
                if (p / "memory.current").exists():
                    return p
    except OSError:
        pass
    cid = sh("docker", "inspect", "-f", "{{.Id}}", container).stdout.decode().strip()
    for p in (Path(f"/sys/fs/cgroup/system.slice/docker-{cid}.scope"), Path(f"/sys/fs/cgroup/docker/{cid}")):
        if (p / "memory.current").exists():
            return p
    return None


def read_int(p: Path | None, name: str) -> int | None:
    try:
        return int((p / name).read_text()) if p else None
    except (OSError, ValueError):
        return None


def cpu_stat(p: Path | None) -> dict:
    out = {}
    try:
        for line in (p / "cpu.stat").read_text().splitlines():
            k, v = line.split()
            out[k] = int(v)
    except (OSError, ValueError, TypeError):
        pass
    return out


def stats(xs: list[float]) -> dict:
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"median": None, "min": None, "max": None}
    return {"median": round(statistics.median(xs), 3), "min": round(min(xs), 3), "max": round(max(xs), 3)}


def drop_caches() -> bool:
    """Empty the host page cache (needs passwordless sudo, as on GitHub-hosted runners) so the
    start-up time includes reading the model files from disk, as on a fresh instance."""
    r = subprocess.run(["sudo", "-n", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"],
                       capture_output=True)
    return r.returncode == 0


def run_config(image: str, cpus: float, threads: int | None, mode: str, pictures: dict, n: int,
               cold: bool = False) -> dict:
    label, env, query, pic = MODES[mode]
    env = dict(env)
    if threads is not None:
        env.update({"SPINECOBB_THREADS": str(threads), "OMP_NUM_THREADS": str(threads)})
    sh("docker", "rm", "-f", NAME, check=False)
    args = ["docker", "run", "-d", "--name", NAME, f"--cpus={cpus}", "-p", f"127.0.0.1:{PORT}:8000",
            "--read-only", "--tmpfs", "/tmp:size=64m", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges:true"]
    for k, v in env.items():
        args += ["-e", f"{k}={v}"]
    args.append(image)
    rec: dict = {"cpus": cpus, "threads": threads if threads is not None else 2, "threads_setting": "default"
                 if threads is None else "explicit", "mode": mode, "mode_label": label, "query": query,
                 "picture": pic, "env": env, "requests": n}
    rec["page_cache_dropped"] = drop_caches() if cold else False
    t0 = time.perf_counter()
    sh(*args)
    cg = cgroup_dir(NAME)
    sampler = CgroupSampler(cg)
    sampler.start()
    h = None
    while time.perf_counter() - t0 < 300:
        h = health()
        if h and h.get("model_loaded"):
            break
        time.sleep(0.1)
    else:
        rec["error"] = "not healthy within 300 s"
        print(sh("docker", "logs", NAME, check=False).stderr.decode()[-3000:], file=sys.stderr)
        sampler.stop_evt.set()
        sh("docker", "rm", "-f", NAME, check=False)
        return rec
    rec["startup_s"] = round(time.perf_counter() - t0, 3)
    rec["mem_after_startup_mib"] = round((read_int(cg, "memory.current") or 0) / 2**20, 1)
    rec["committee_members"] = len(((h.get("models") or {}).get("committee") or {}).get("members") or [])
    body, ctype = multipart(pictures[pic])
    cpu0 = cpu_stat(cg)
    try:
        w_dt, w_payload = post(body, ctype, query)
        rec["warmup_s"] = round(w_dt, 3)
        client, server_total, server_inf = [], [], []
        last = w_payload
        for _ in range(n):
            dt, last = post(body, ctype, query)
            client.append(dt)
            tm = last.get("timings_ms") or {}
            server_total.append(tm.get("total") / 1000 if tm.get("total") is not None else None)
            server_inf.append(tm.get("inference") / 1000 if tm.get("inference") is not None else None)
        rec["client_s"] = stats(client)
        rec["server_total_s"] = stats(server_total)
        rec["server_inference_s"] = stats(server_inf)
        rec["client_s_all"] = [round(x, 3) for x in client]
        conf = last.get("confidence") or {}
        rec["result"] = {
            "http": 200,
            "has_upper_curve": last.get("upper_curve") is not None,
            "flagged": conf.get("flagged"),
            "level": conf.get("level"),
            "tta_passes": (last.get("model") or {}).get("tta_passes"),
            "rectified_applied": (last.get("rectified") or {}).get("applied"),
            "angle_source": (last.get("reported_curves") or {}).get("angle_source"),
        }
    except (urllib.error.HTTPError, urllib.error.URLError, RuntimeError, OSError) as e:
        detail = ""
        if isinstance(e, urllib.error.HTTPError):
            try:
                detail = e.read().decode()[:500]
            except Exception:
                pass
        rec["error"] = f"{type(e).__name__}: {e} {detail}".strip()
        print(sh("docker", "logs", NAME, check=False).stderr.decode()[-3000:], file=sys.stderr)
    sampler.stop_evt.set()
    sampler.join(1)
    sampler.sample()
    cpu1 = cpu_stat(cg)
    peak = read_int(cg, "memory.peak")
    rec["mem_peak_mib"] = round(peak / 2**20, 1) if peak else None
    rec["mem_working_set_max_mib"] = round(sampler.max_ws / 2**20, 1) if sampler.max_ws else None
    if cpu0 and cpu1:
        rec["cpu_throttled_s"] = round((cpu1.get("throttled_usec", 0) - cpu0.get("throttled_usec", 0)) / 1e6, 2)
        rec["cpu_usage_s"] = round((cpu1.get("usage_usec", 0) - cpu0.get("usage_usec", 0)) / 1e6, 2)
    sh("docker", "rm", "-f", NAME, check=False)
    return rec


def cpu_info() -> dict:
    info = {"machine": platform.machine(), "nproc": os.cpu_count()}
    try:
        out = sh("lscpu").stdout.decode()
        for line in out.splitlines():
            k, _, v = line.partition(":")
            if k.strip() in ("Model name", "Thread(s) per core", "Core(s) per socket", "CPU(s)", "Flags"):
                v = v.strip()
                if k.strip() == "Flags":
                    v = " ".join(f for f in v.split() if f.startswith(("avx", "amx", "fma", "vnni")))
                info[k.strip()] = v
    except Exception:
        pass
    try:
        info["mem_total_kib"] = int(next(l for l in Path("/proc/meminfo").read_text().splitlines()
                                         if l.startswith("MemTotal")).split()[1])
    except Exception:
        pass
    return info


def fmt(x, nd=1) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def markdown(doc: dict) -> str:
    c = doc["cpu"]
    lines = [
        "## x86-64 timing",
        "",
        f"Runner CPU: **{c.get('Model name', '?')}**, {c.get('CPU(s)', c.get('nproc'))} vCPUs, "
        f"{(c.get('mem_total_kib') or 0) // 1024} MiB RAM; SIMD: {c.get('Flags', '?')}. "
        f"Commit `{doc.get('commit', '?')[:12]}`, ref `{doc.get('ref', '?')}`.",
        "",
        f"Each row: a fresh container with `docker run --cpus=<cap>`, one warm-up request, then "
        f"{doc['requests']} timed requests in a row. Seconds per request. Pictures are synthetic: "
        "`film` = grey 800x2048 PNG, `photo` = colour 1950x2730 JPEG of a tilted film.",
        "",
        "| CPUs | threads | mode | picture | client median | client min | client max | server median "
        "| start-up | first request | peak mem (cgroup) | max working set | throttled | result |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in doc["results"]:
        if r.get("client_s") is None:
            lines.append(f"| {r['cpus']:g} | {r['threads']} | {r['mode_label']} | {r['picture']} | "
                         f"error: {r.get('error', '?')} | | | | {fmt(r.get('startup_s'))} | | | | | |")
            continue
        res = r.get("result") or {}
        bits = [f"200, {res.get('tta_passes')} passes"]
        if res.get("has_upper_curve") is False:
            bits.append("no upper curve")
        if res.get("flagged"):
            bits.append("flagged")
        if res.get("rectified_applied"):
            bits.append("rectified")
        if res.get("angle_source"):
            bits.append(f"source {res['angle_source']}")
        lines.append(
            f"| {r['cpus']:g} | {r['threads']}{'' if r['threads_setting'] == 'default' else ' (set)'} "
            f"| {r['mode_label']} | {r['picture']} "
            f"| **{fmt(r['client_s']['median'])}** | {fmt(r['client_s']['min'])} | {fmt(r['client_s']['max'])} "
            f"| {fmt(r['server_total_s']['median'])} | {fmt(r.get('startup_s'))} | {fmt(r.get('warmup_s'))} "
            f"| {fmt(r.get('mem_peak_mib'), 0)} MiB | {fmt(r.get('mem_working_set_max_mib'), 0)} MiB "
            f"| {fmt(r.get('cpu_throttled_s'), 0)} s | {', '.join(bits)} |")
    lines += [
        "",
        "Start-up: `docker run` until `/api/health` reports `model_loaded` (image already pulled"
        + ("; host page cache emptied before each start, so the model files are read from disk). "
           if doc.get("cold") else "; model files possibly still in the page cache). ")
        + "First request: the warm-up request right after start-up (not in the timed set). "
        "Peak mem (cgroup): `memory.peak` over the container's life, page cache of the model files included. "
        "Max working set: highest sampled `memory.current - inactive_file` (what `docker stats` shows). "
        "Throttled: CFS throttling during the timed requests.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--requests", type=int, default=5)
    ap.add_argument("--json", required=True)
    ap.add_argument("--markdown", required=True)
    ap.add_argument("--cold", action="store_true", help="empty the page cache before each container start")
    ap.add_argument("--only", default="", help="comma list of cpus:threads:mode (threads 'd' = default)")
    a = ap.parse_args()

    plan = DEFAULT_PLAN
    if a.only:
        plan = []
        for item in a.only.split(","):
            c, t, m = item.split(":")
            plan.append((float(c), None if t == "d" else int(t), m))

    doc = {"cpu": cpu_info(), "requests": a.requests, "commit": os.environ.get("GITHUB_SHA", ""),
           "ref": os.environ.get("GITHUB_REF_NAME", ""), "cold": a.cold, "results": []}
    print(json.dumps(doc["cpu"]), flush=True)
    with tempfile.TemporaryDirectory() as td:
        pictures = {"film": generate(a.image, "film", Path(td) / "film.png"),
                    "photo": generate(a.image, "photo", Path(td) / "photo.jpg")}
        for cpus, threads, mode in plan:
            t = time.perf_counter()
            rec = run_config(a.image, cpus, threads, mode, pictures, a.requests, cold=a.cold)
            rec["config_wall_s"] = round(time.perf_counter() - t, 1)
            doc["results"].append(rec)
            print(json.dumps(rec), flush=True)
            Path(a.json).write_text(json.dumps(doc, indent=2))
    Path(a.json).write_text(json.dumps(doc, indent=2))
    Path(a.markdown).write_text(markdown(doc))
    return 1 if any("error" in r for r in doc["results"]) else 0


if __name__ == "__main__":
    sys.exit(main())
