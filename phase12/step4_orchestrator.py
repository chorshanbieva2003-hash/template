"""
Phase 3 - Task 3 orchestrator: runs the worker unattended.

"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


# ---------------------------------------------------------------------
# Configuration (defaults; most can be set on the command line)
# ---------------------------------------------------------------------

WORKER = Path(__file__).with_name("step3_worker_signals.py")
DEFAULT_OUTPUT = Path("runs.jsonl")
DEFAULT_RAW_DIR = Path("raw_signals")
ORCH_LOG = Path("orchestrator.log")
BATCH_INFO = Path("batch_info.json")

RUN_TIMEOUT = 300          # s without a new log line while a run is in progress
COMPILE_ALLOWANCE = 180    # s extra for the first run of a worker (compiling)
CARLA_START_TIMEOUT = 180  # s to wait for a (re)started CARLA to answer
POLL_SECONDS = 2
MAX_ATTEMPTS = 2           # infrastructure failures per seed before giving up

FINAL_STATUSES = {"completed", "generation_rejected", "generation_error",
                  "spawn_failed", "simulation_rejected"}
INFRA_STATUSES = {"error", "signal_write_error", "timeout", "crash"}

CARLA_PROCESS_NAMES = ["CarlaUE4-Win64-Shipping.exe", "CarlaUE4.exe"]


# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------

def now():
    return datetime.now(timezone.utc).isoformat()


def log(message):
    line = "{}  {}".format(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), message)
    print(line, flush=True)
    with ORCH_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------------
# Run log
# ---------------------------------------------------------------------

def repair_jsonl(path):
    """If the file ends with a partial line (worker killed while writing),
    cut it off, so the next append starts on a clean line."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
        path.write_bytes(data[:cut])
        log("repaired {}: removed a partial last line ({} bytes)".format(path, len(data) - cut))


def read_records(path):
    records = []
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except ValueError:
                pass
    return records


def count_lines(path):
    """Number of COMPLETE lines (ending with a newline). A partial line left
    by a killed or crashed worker is not counted, so the run in progress is
    identified correctly."""
    if not path.exists():
        return 0
    data = path.read_bytes()
    return sum(1 for line in data.split(b"\n")[:-1] if line.strip())


def append_record(path, record):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()


def seed_state(records):
    """(template, seed) -> {'final': bool, 'infra': n, 'last': status}"""
    state = defaultdict(lambda: {"final": False, "infra": 0, "last": None})
    for r in records:
        key = (int(r["template_id"]), int(r["seed"]))
        s = r.get("status")
        state[key]["last"] = s
        if s in FINAL_STATUSES:
            state[key]["final"] = True
        elif s in INFRA_STATUSES:
            state[key]["infra"] += 1
    return state


def pending_seeds(template_id, seeds, state, max_attempts):
    out = []
    for seed in seeds:
        st = state.get((template_id, seed))
        if st is None or (not st["final"] and st["infra"] < max_attempts):
            out.append(seed)
    return out


def contiguous_blocks(seeds):
    blocks, start, prev = [], None, None
    for s in seeds:
        if start is None:
            start = prev = s
        elif s == prev + 1:
            prev = s
        else:
            blocks.append((start, prev - start + 1))
            start = prev = s
    if start is not None:
        blocks.append((start, prev - start + 1))
    return blocks


def orchestrator_record(template_id, seed, status, error):
    return {
        "timestamp_utc": now(),
        "template_id": template_id,
        "seed": seed,
        "pythonhashseed": "0",
        "status": status,
        "error_type": "Orchestrator",
        "error": error,
        "logged_by": "orchestrator",
    }


# ---------------------------------------------------------------------
# CARLA management
# ---------------------------------------------------------------------

def carla_alive(host, port, timeout=5.0):
    try:
        import carla
        client = carla.Client(host, port)
        client.set_timeout(timeout)
        return client.get_server_version()
    except Exception:
        return None


def stop_carla():
    for name in CARLA_PROCESS_NAMES:
        subprocess.call(["taskkill", "/F", "/T", "/IM", name],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(5)


def start_carla(exe, port, offscreen):
    args = [str(exe), "-carla-rpc-port={}".format(port)]
    if offscreen:
        args.append("-RenderOffScreen")
    subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def ensure_carla(args, reason):
    version = carla_alive(args.host, args.port)
    if version and reason is None:
        return version
    if args.carla_exe is None:
        if version:
            return version
        log("CARLA does not answer and no --carla-exe was given: stopping.")
        sys.exit(2)
    log("restarting CARLA ({})".format(reason or "not answering"))
    stop_carla()
    start_carla(args.carla_exe, args.port, args.offscreen)
    t0 = time.time()
    while time.time() - t0 < CARLA_START_TIMEOUT:
        time.sleep(5)
        version = carla_alive(args.host, args.port)
        if version:
            time.sleep(10)          # let the server settle before loading maps
            log("CARLA {} is up after {:.0f} s".format(version, time.time() - t0))
            return version
    log("CARLA did not come up within {} s: stopping.".format(CARLA_START_TIMEOUT))
    sys.exit(2)


# ---------------------------------------------------------------------
# Running one block of seeds
# ---------------------------------------------------------------------

def run_block(args, template_id, seed_start, seed_count):
    """Run one worker for a contiguous block. Returns (reason_to_restart_carla
    or None, number of seeds that got a line)."""
    cmd = [sys.executable, str(args.worker), str(template_id),
           "--seed-start", str(seed_start), "--seed-count", str(seed_count),
           "--output", str(args.output), "--raw-dir", str(args.raw_dir)]
    for p in args.param or []:
        cmd += ["--param", p]
    if args.params_file is not None:
        cmd += ["--params-file", str(args.params_file)]

    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"

    worker_out = args.worker_log_dir / "template_{:03d}_seeds_{}_{}.txt".format(
        template_id, seed_start, seed_start + seed_count - 1)
    log("template {:>3}: worker for seeds {}..{}".format(
        template_id, seed_start, seed_start + seed_count - 1))

    lines_before = count_lines(args.output)
    done = 0
    last_progress = time.time()
    allowance = COMPILE_ALLOWANCE

    with worker_out.open("w", encoding="utf-8") as out:
        proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT)
        while True:
            time.sleep(POLL_SECONDS)
            lines = count_lines(args.output) - lines_before
            if lines > done:
                done = lines
                last_progress = time.time()
                allowance = 0
            code = proc.poll()
            if code is not None:
                break
            if time.time() - last_progress > args.run_timeout + allowance:
                proc.kill()
                proc.wait()
                repair_jsonl(args.output)
                seed = seed_start + done
                append_record(args.output, orchestrator_record(
                    template_id, seed, "timeout",
                    "no progress for {} s; worker killed".format(args.run_timeout + allowance)))
                log("template {:>3} seed {}: TIMEOUT, worker killed".format(template_id, seed))
                return "timeout", done + 1

    repair_jsonl(args.output)
    if code == 0:
        if done < seed_count:
            seed = seed_start + done
            append_record(args.output, orchestrator_record(
                template_id, seed, "crash",
                "worker exited 0 but logged only {} of {} runs".format(done, seed_count)))
            log("template {:>3} seed {}: worker ended early".format(template_id, seed))
            return "worker ended early", done + 1
        return None, done
    if code == 3:
        log("template {:>3} seed {}: worker reported an infrastructure error".format(
            template_id, seed_start + done - 1))
        return "worker exit code 3", done
    seed = seed_start + done
    append_record(args.output, orchestrator_record(
        template_id, seed, "crash", "worker exit code {} (see {})".format(code, worker_out)))
    log("template {:>3} seed {}: CRASH (exit code {})".format(template_id, seed, code))
    return "worker crash", done + 1


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def parse_templates(text, data_dir, params_file=None):
    if text == "from-file":
        if params_file is None:
            raise SystemExit("--templates from-file needs --params-file")
        ids = set()
        with params_file.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    ids.add(int(json.loads(line)["template_id"]))
        return sorted(ids)
    if text == "all":
        return sorted(int(p.stem) for p in data_dir.glob("*.scenic") if p.stem.isdigit())
    return [int(t) for t in text.split(",") if t.strip()]


def summary(records, templates, seeds):
    last = {}
    for r in records:
        last[(int(r["template_id"]), int(r["seed"]))] = r.get("status")
    wanted = {(t, s) for t in templates for s in seeds}
    c = Counter(last.get(k, "missing") for k in wanted)
    log("SUMMARY over {} (template, seed) pairs: {}".format(
        len(wanted), ", ".join("{} {}".format(k, n) for k, n in c.most_common())))
    per_t = defaultdict(Counter)
    for (t, s) in wanted:
        per_t[t][last.get((t, s), "missing")] += 1
    for t in sorted(per_t):
        log("  template {:>3}: {}".format(t, ", ".join(
            "{} {}".format(k, n) for k, n in sorted(per_t[t].items()))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--templates", required=True, help="'all' or e.g. 64,33,50")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seed-count", type=int, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--worker", type=Path, default=WORKER)
    parser.add_argument("--worker-log-dir", type=Path, default=Path("worker_logs"))
    parser.add_argument("--data-dir", type=Path,
                        default=Path(r"C:\Users\chors\Desktop\template\scenarios\data"))
    parser.add_argument("--carla-exe", type=Path, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--offscreen", action="store_true", help="start CARLA with -RenderOffScreen")
    parser.add_argument("--run-timeout", type=int, default=RUN_TIMEOUT)
    parser.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    parser.add_argument("--param", action="append", metavar="NAME=VALUE")
    parser.add_argument("--params-file", type=Path, default=None,
                        help="JSONL with generated parameters per (template_id, seed), passed to the worker")
    args = parser.parse_args()
    if args.params_file is not None and not args.params_file.is_file():
        raise SystemExit("params file not found: {}".format(args.params_file))

    if not args.worker.is_file():
        raise SystemExit("Worker not found: {}".format(args.worker))
    args.worker_log_dir.mkdir(parents=True, exist_ok=True)
    templates = parse_templates(args.templates, args.data_dir, args.params_file)
    seeds = list(range(args.seed_start, args.seed_start + args.seed_count))

    repair_jsonl(args.output)
    version = ensure_carla(args, None)

    with BATCH_INFO.open("w", encoding="utf-8") as f:
        json.dump({"started_utc": now(), "carla_server_version": version,
                   "python": sys.version.split()[0], "templates": templates,
                   "seed_start": args.seed_start, "seed_count": args.seed_count,
                   "run_timeout": args.run_timeout, "compile_allowance": COMPILE_ALLOWANCE,
                   "max_attempts": args.max_attempts, "params": args.param or [],
                   "params_file": str(args.params_file) if args.params_file else None,
                   "worker": str(args.worker), "pythonhashseed": "0",
                   "sampler": "verifaiSamplerType=random (enforced by the worker)"},
                  f, indent=2)
    log("batch: {} templates x {} seeds, CARLA {}".format(len(templates), len(seeds), version))

    try:
        for template_id in templates:
            while True:
                state = seed_state(read_records(args.output))
                todo = pending_seeds(template_id, seeds, state, args.max_attempts)
                if not todo:
                    break
                start, count = contiguous_blocks(todo)[0]
                reason, _ = run_block(args, template_id, start, count)
                if reason is not None:
                    ensure_carla(args, reason)
            log("template {:>3}: done".format(template_id))
    except KeyboardInterrupt:
        log("interrupted by user; rerun the same command to resume")

    summary(read_records(args.output), templates, seeds)


if __name__ == "__main__":
    main()