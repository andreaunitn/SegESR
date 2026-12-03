"""Collects the state of the SegESR jobs on the cluster and prints it as JSON.

It is not run from a checkout on the cluster: tools/dashboard/server.py sends it over SSH at every refresh
(`ssh segesr python3 - < collect.py`), so it uses only the standard library and changes nothing on disk.

    python3 collect.py [--root ~/SegESR] [--days 7]          # jobs, training runs, evaluations, errors
    python3 collect.py --disk                               # disk usage of the home folder (slow: minutes)
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import time

SACCT_FIELDS = ["JobID", "JobName", "State", "Elapsed", "Timelimit", "Start", "End", "NodeList", "Reason", "SubmitLine"]
STEP_RE = re.compile(r"Steps:\s*\d+%\|[^|]*\|\s*(\d+)/(\d+) \[([^<\]]*)<([^,\]]*),\s*([\d.]+)(s/it|it/s)(?:, ([^\]]*))?\]")
LOG_TAIL_BYTES = 64 * 1024
EXCEPTION_RE = re.compile(r"^(?:[A-Za-z_][\w]*\.)*[A-Z]\w*(?:Error|Exception|Interrupt)(?::|$)")
WRAPPER_EXCEPTIONS = ("torch.distributed.elastic.multiprocessing.errors.ChildFailedError", "subprocess.CalledProcessError")


def run(command, timeout=120):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def read_head(path, size=LOG_TAIL_BYTES):
    try:
        with open(path, "rb") as f:
            return f.read(size).decode("utf-8", "replace")
    except OSError:
        return ""


def read_tail(path, size=LOG_TAIL_BYTES):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - size))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def jobs(days):
    """Recent jobs (sacct) merged with the queue (squeue: reason and dependency of the pending ones)."""
    out = run(["sacct", "-u", os.environ.get("USER", ""), "-X", "-n", "-P", "-S", f"now-{days}days",
               "-o", ",".join(SACCT_FIELDS)])
    result = {}
    for line in out.splitlines():
        values = line.split("|", len(SACCT_FIELDS) - 1)
        if len(values) == len(SACCT_FIELDS):
            job = dict(zip([f.lower() for f in SACCT_FIELDS], values))
            job["state"] = job["state"].split()[0]  # "CANCELLED by 123" -> "CANCELLED"
            result[job["jobid"]] = job
    queue = run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i|%T|%M|%R|%E"])
    for line in queue.splitlines():
        jobid, state, elapsed, reason, dependency = (line.split("|") + [""] * 5)[:5]
        job = result.setdefault(jobid, {"jobid": jobid, "jobname": "", "submitline": ""})
        job.update(state=state, elapsed=elapsed, reason=reason, dependency="" if dependency == "(null)" else dependency)
    for job in result.values():
        job["log"] = f"slurm_logs/{job.get('jobname', '')}_{job['jobid']}.log"
    return sorted(result.values(), key=lambda j: int(re.sub(r"\D.*", "", j["jobid"]) or 0))


def yaml_value(config, key, depth=0):
    """Value of a top-level key in a train config, following `base_config` (no PyYAML on the cluster host)."""
    try:
        with open(config) as f:
            text = f.read()
    except OSError:
        return None
    match = re.search(rf"^{key}:\s*(\S+)", text, re.M)
    if match:
        return match.group(1).strip("'\"")
    base = re.search(r"^base_config:\s*(\S+)", text, re.M)
    if base and depth < 5:
        return yaml_value(os.path.join(os.path.dirname(config), base.group(1).strip("'\"")), key, depth + 1)
    return None


def submit_args(job):
    try:
        args = shlex.split(job.get("submitline", ""))
    except ValueError:
        return None, []
    for i, arg in enumerate(args):
        if arg.endswith(".sh") and arg.startswith("cluster/"):
            return arg, args[i + 1:]
    return None, []


def flag(args, name):
    for i, arg in enumerate(args):
        if arg.startswith(f"--{name}="):
            return arg.split("=", 1)[1]
        if arg == f"--{name}" and i + 1 < len(args):
            return args[i + 1]
    return None


def parse_progress(text):
    matches = list(STEP_RE.finditer(text))
    if not matches:
        return None
    m = matches[-1]
    rate = float(m.group(5))
    losses = {}
    for part in (m.group(7) or "").split(","):
        if "=" in part:
            key, value = part.strip().split("=", 1)
            try:
                losses[key.replace("loss/train_", "").replace("loss/train", "total")] = float(value)
            except ValueError:
                pass
    return {
        "step": int(m.group(1)), "total": int(m.group(2)), "elapsed": m.group(3), "eta": m.group(4).strip(),
        "sec_per_it": rate if m.group(6) == "s/it" else (1 / rate if rate else None), "losses": losses,
    }


def traceback_summary(text):
    """Root exception of the last traceback in a log, e.g. 'torch.OutOfMemoryError: CUDA out of memory'.

    The wrappers raised around it (torchrun's ChildFailedError, the CalledProcessError of the restart loop) are
    skipped when the original exception is also in the log."""
    index = text.rfind("Traceback (most recent call last)")
    if index < 0:
        return None
    lines = [line.strip() for line in text.replace("\r", "\n").splitlines()]
    candidates = [line for line in lines if EXCEPTION_RE.match(line)]
    root = [line for line in candidates if not line.startswith(WRAPPER_EXCEPTIONS)]
    found = (root or candidates)
    return found[-1][:300] if found else None


def training_runs(all_jobs):
    """One entry per output_dir of the train.sh jobs: jobs, progress of the latest one, checkpoints, samples."""
    runs = {}
    for job in all_jobs:
        script, args = submit_args(job)
        if script != "cluster/train.sh":
            continue
        config = next((a for a in args if a.endswith((".yaml", ".yml"))), None)
        output_dir = flag(args, "output_dir") or (yaml_value(config, "output_dir") if config else None)
        if not output_dir:
            continue
        output_dir = os.path.normpath(output_dir)
        run_info = runs.setdefault(output_dir, {"output_dir": output_dir, "name": os.path.basename(output_dir),
                                                "config": config, "jobs": []})
        run_info["jobs"].append({k: job.get(k) for k in ("jobid", "state", "elapsed", "start", "end", "nodelist", "reason")})
        run_info["max_train_steps"] = flag(args, "max_train_steps") or run_info.get("max_train_steps")

    for run_info in runs.values():
        # Progress from the most recent log that has a progress bar (a resumed job that exits at once has none)
        run_info["progress"] = None
        for job in reversed(run_info["jobs"]):
            job_log = next((j["log"] for j in all_jobs if j["jobid"] == job["jobid"]), "")
            text = read_tail(job_log)
            progress = parse_progress(text)
            if progress:
                progress["jobid"] = job["jobid"]
                progress["log_age_s"] = time.time() - os.path.getmtime(job_log) if os.path.exists(job_log) else None
                run_info["progress"] = progress
                break
        out = run_info["output_dir"]
        try:
            entries = os.listdir(out)
        except OSError:
            entries = []
        run_info["checkpoints"] = sorted((e for e in entries if e.startswith("checkpoint-")),
                                         key=lambda e: int(re.sub(r"\D", "", e) or 0))
        run_info["final_model"] = "unet" in entries and "controlnet" in entries
        try:
            samples = [s for s in os.listdir(os.path.join(out, "validation_samples")) if s.endswith(".png")]
        except OSError:
            samples = []
        run_info["samples"] = sorted(samples, key=lambda s: int(re.sub(r"\D", "", s) or 0))
        states = [j["state"] for j in run_info["jobs"]]
        run_info["state"] = ("RUNNING" if "RUNNING" in states else "PENDING" if "PENDING" in states
                             else states[-1] if states else "")
    return sorted(runs.values(), key=lambda r: int(r["jobs"][-1]["jobid"].split("_")[0]), reverse=True)


def evaluations():
    """metrics/<dataset>/results_<model>.json -> {dataset: {model: {metric: value}}}, plus file times."""
    result, mtimes = {}, {}
    if not os.path.isdir("metrics"):
        return {"results": result, "mtimes": mtimes}
    for dataset in sorted(os.listdir("metrics")):
        folder = os.path.join("metrics", dataset)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if not (name.startswith("results_") and name.endswith(".json")):
                continue
            model = name[len("results_"):-len(".json")]
            path = os.path.join(folder, name)
            try:
                with open(path) as f:
                    data = json.load(f)
            except (OSError, ValueError):
                continue
            pairs = next(iter(data.values()), []) if isinstance(data, dict) else []
            values = {}
            for pair in pairs:
                if isinstance(pair, (list, tuple)) and len(pair) == 2 and isinstance(pair[1], (int, float)):
                    values[str(pair[0]).lower()] = pair[1]
            result.setdefault(dataset, {})[model] = values
            mtimes[model] = max(mtimes.get(model, 0), os.path.getmtime(path))
    return {"results": result, "mtimes": mtimes}


def output_files(folder):
    """(name, mtime) of the images generated in an output folder."""
    try:
        return [(e.name, e.stat().st_mtime) for e in os.scandir(folder) if e.name.endswith(".png")]
    except OSError:
        return []


def testing_runs(all_jobs):
    """One entry per model folder tested by cluster/test.sh, one row per (checkpoint, dataset), from the logs.

    run_test.sh prints "PROCESSING DATASET: <dataset> for CHECKPOINT: <name>", then "Step 1: Generating" (one image per
    LR image in preset/datasets/output/<name>/<dataset>/sample00) and "Step 2: Calculating metrics" ("Image i/N").
    Speeds come from the file times: the generation from the times of the latest images written, the metrics from
    the time elapsed since the last image was written."""
    runs = {}
    for job in all_jobs:
        script, args = submit_args(job)
        if script != "cluster/test.sh":
            continue
        base = os.path.basename(os.path.normpath(args[0])) if args else "segesr"
        run_info = runs.setdefault(base, {"name": base, "rows": {}})
        # The section headers are at the start of a log that can be tens of MB, the progress at its end
        text = read_head(job["log"]) + read_tail(job["log"], 1024 * 1024) if job["state"] != "PENDING" else ""
        sections = re.findall(r"PROCESSING DATASET: (\S+) for CHECKPOINT: (\S+)", text)
        if not sections:
            # Not started yet (or no log): the dataset is the suffix of the job name when it is one
            dataset = next((d for d in ("RealLR200", "DRealSR", "RealSR", "DIV2K") if job.get("jobname", "").endswith(d)), "—")
            sections = [(dataset, None)]
        for i, (dataset, model) in enumerate(sections):
            current = i == len(sections) - 1
            row = {"jobid": job["jobid"], "dataset": dataset, "model": model, "state": job["state"],
                   "elapsed": job.get("elapsed"), "phase": None, "done": None, "total": None, "sec_per_item": None}
            if not current or "All checkpoints and datasets processed" in text:
                row["phase"] = "done"
            elif job["state"] == "PENDING":
                row["phase"] = "queued"
            elif job["state"] != "RUNNING":
                row["phase"] = "stopped"
            if model:
                folder = os.path.join("preset/datasets/output", model, dataset, "sample00")
                files = output_files(folder)
                try:
                    total = len(os.listdir(os.path.join("preset/datasets/test_datasets", dataset, "test_LR")))
                except OSError:
                    total = None
                if current and row["phase"] is None:
                    tail = text[text.rfind("PROCESSING DATASET"):]
                    latest = sorted(m for _, m in files)[-50:]
                    if "Step 2: Calculating metrics" in tail:
                        found = re.findall(r"Image (\d+)/(\d+):", tail)
                        row["phase"] = "metrics"
                        row["done"], row["total"] = (int(found[-1][0]), int(found[-1][1])) if found else (0, total)
                        if row["done"] and latest:
                            row["sec_per_item"] = (time.time() - latest[-1]) / row["done"]
                    else:
                        row["phase"] = "generation"
                        row["done"], row["total"] = len(files), total
                        if len(latest) > 1 and latest[-1] > latest[0]:
                            row["sec_per_item"] = (latest[-1] - latest[0]) / (len(latest) - 1)
            row["metrics"] = bool(model) and os.path.exists(os.path.join("metrics", dataset, f"results_{model}.json"))
            # The latest job of a (checkpoint, dataset) pair wins: a resubmission replaces the earlier rows
            run_info["rows"][(model or "", dataset)] = row
    result = []
    for run_info in runs.values():
        rows = list(run_info["rows"].values())
        # A queued row whose dataset already has a row of the same run with a known checkpoint replaces it
        known = {r["dataset"] for r in rows if r["model"]}
        rows = [r for r in rows if r["model"] or r["dataset"] not in known or r["state"] in ("PENDING", "RUNNING")]
        states = [r["state"] for r in rows]
        result.append({"name": run_info["name"], "rows": rows,
                       "state": "RUNNING" if "RUNNING" in states else "PENDING" if "PENDING" in states else "COMPLETED",
                       "last_jobid": max(int(re.sub(r"\D.*", "", r["jobid"]) or 0) for r in rows)})
    return sorted(result, key=lambda r: r["last_jobid"], reverse=True)


def errors(all_jobs):
    """Traceback of the failed jobs and of the running ones (a crash before the job ends). Cancelled jobs are
    left out: they were stopped on purpose."""
    result = []
    for job in all_jobs:
        if job["state"] in ("FAILED", "RUNNING", "NODE_FAIL", "OUT_OF_MEMORY", "TIMEOUT"):
            summary = traceback_summary(read_tail(job["log"], 256 * 1024))
            if summary or job["state"] != "RUNNING":
                result.append({"jobid": job["jobid"], "jobname": job.get("jobname"), "state": job["state"],
                               "error": summary, "log": job["log"]})
    return result


def disk_usage():
    home = os.path.expanduser("~")
    # du of the home folder takes 1-3 minutes on the NFS; a timeout or a failure is reported, not shown as 0
    out = run(["du", "--block-size=1", "--max-depth=1", home], timeout=1500)
    sizes = {}
    for line in out.splitlines():
        size, _, path = line.partition("\t")
        if size.isdigit():
            sizes[os.path.relpath(path, home)] = int(size)
    if "." not in sizes:
        return {"error": "du did not finish"}
    total = sizes.pop(".")
    # The big folders of the repository, one level deeper
    details = {}
    for sub in ("SegESR/preset/train_output", "SegESR/preset/datasets", "SegESR/preset/models", "SegESR/tensorboard"):
        out = run(["du", "--block-size=1", "--max-depth=1", os.path.join(home, sub)], timeout=1500)
        for line in out.splitlines():
            size, _, path = line.partition("\t")
            if size.isdigit():
                details[os.path.relpath(path, home)] = int(size)
    return {"total": total, "folders": sizes, "details": details, "time": time.time()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="~/SegESR")
    parser.add_argument("--days", type=int, default=30, help="Jobs submitted in the last N days.")
    parser.add_argument("--disk", action="store_true")
    args = parser.parse_args()
    os.chdir(os.path.expanduser(args.root))
    if args.disk:
        print(json.dumps(disk_usage()))
        return
    all_jobs = jobs(args.days)
    print(json.dumps({
        "time": time.time(), "host": os.uname().nodename, "jobs": all_jobs, "runs": training_runs(all_jobs),
        "evaluations": evaluations(), "tests": testing_runs(all_jobs), "errors": errors(all_jobs),
    }))


if __name__ == "__main__":
    main()
