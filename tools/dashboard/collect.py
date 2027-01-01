"""Collects the state of the SegESR jobs on the cluster and prints it as JSON.

It is not run from a checkout on the cluster: tools/dashboard/server.py sends it over SSH at every refresh
(`ssh segesr python3 - < collect.py`), so it uses only the standard library and changes nothing on disk.

    python3 collect.py [--root ~/SegESR] [--days 7]          # jobs, training runs, evaluations, errors
    python3 collect.py --disk                               # disk usage of the home folder (slow: minutes)
"""

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import time

SACCT_FIELDS = ["JobID", "JobName", "State", "Elapsed", "Timelimit", "Start", "End", "NodeList", "Reason", "Comment", "SubmitLine"]
STEP_RE = re.compile(r"Steps:\s*\d+%\|[^|]*\|\s*(\d+)/(\d+) \[([^<\]]*)<([^,\]]*),\s*([\d.]+)(s/it|it/s)(?:, ([^\]]*))?\]")
LOG_TAIL_BYTES = 64 * 1024
# Any tqdm bar: "<desc>: 12%|...| 2104/17740 [1:10:00<8:40:00, 1.99s/it]"
TQDM_RE = re.compile(r"(?:([^\n:|]{1,60}):\s*)?\d+%\|[^|\n]*\|\s*(\d+)/(\d+) \[([^<\]]*)<([^,\]]*),\s*([\d.]+)(s/it|it/s)")
# Scripts with their own section: their jobs are not shown again as generic jobs
KNOWN_SCRIPTS = {"cluster/train.sh", "cluster/test.sh", "cluster/onestep_baselines.sh", "cluster/seg_hallucination.sh"}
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
    # Jobs waiting since before the sacct window may be missing from it: the queue also gives name and comment
    queue = run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i|%T|%M|%R|%E|%j|%k"])
    for line in queue.splitlines():
        jobid, state, elapsed, reason, dependency, name, comment = (line.split("|", 6) + [""] * 7)[:7]
        job = result.setdefault(jobid, {"jobid": jobid, "jobname": name, "submitline": "",
                                        "comment": "" if comment == "(null)" else comment})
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
    for run_info in runs.values():
        run_info["sort"] = int(run_info["jobs"][-1]["jobid"].split("_")[0])
    return list(runs.values())


ONESTEP_OUT = "preset/train_output/binary"
ONESTEP_HEAD_RE = re.compile(r"^Run (\S+) \((.*?)\), segment (\d+)/(\d+), code (\S+), node (\S+)", re.M)
ONESTEP_DEFAULT_STEPS = 30000  # default of --max_steps in train.py


def read_jsonl(path, tail_bytes=None):
    text = read_tail(path, tail_bytes) if tail_bytes else read_head(path, 16 * 1024 * 1024)
    records = []
    for line in text.splitlines():
        try:
            records.append(json.loads(line))
        except ValueError:
            pass  # the first line of a tail can be cut
    return records


def clock(seconds):
    seconds = int(max(0, seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def onestep_runs(all_jobs):
    """One entry per folder of preset/train_output/binary (train.py: binary FreqOrtho-SR).

    The run of a job comes from the first line of its log ("Run <name> (<TRAIN_ARGS>), segment ..."); a job that
    resubmits itself prints "Submitted batch job <id>", so the next segment is attributed even while it waits."""
    by_id = {j["jobid"]: j for j in all_jobs}
    job_run, train_args = {}, {}
    for job in all_jobs:
        if job.get("jobname") != "onestep_train":
            continue
        head = read_head(job["log"], 4096)
        m = ONESTEP_HEAD_RE.search(head)
        if m:
            job_run[job["jobid"]] = m.group(1)
            train_args[m.group(1)] = m.group(2)
        else:   # not started yet: the run is in the environment, but the submission may name it ("run:<name>")
            c = re.search(r"\brun:(\S+)", job.get("comment", ""))
            if c:
                job_run[job["jobid"]] = c.group(1)
        if job["jobid"] in job_run:
            for child in re.findall(r"Submitted batch job (\d+)", read_tail(job["log"], 8192)):
                job_run.setdefault(child, job_run[job["jobid"]])
    try:
        names = sorted(e for e in os.listdir(ONESTEP_OUT) if os.path.isdir(os.path.join(ONESTEP_OUT, e)))
    except OSError:
        names = []
    names += [n for n in set(job_run.values()) if n not in names]

    runs = []
    for name in names:
        out = os.path.join(ONESTEP_OUT, name)
        run_jobs = [{k: by_id[i].get(k) for k in ("jobid", "state", "elapsed", "start", "end", "nodelist", "reason")}
                    for i in sorted(job_run, key=int) if job_run[i] == name and i in by_id
                    and by_id[i].get("jobname") == "onestep_train"]   # not the eval job it submits at the end
        args = shlex.split(train_args.get(name, ""))
        total = int(flag(args, "max_steps") or ONESTEP_DEFAULT_STEPS)
        log_path = os.path.join(out, "log.jsonl")
        logs = read_jsonl(log_path, 64 * 1024)
        finished = os.path.exists(os.path.join(out, "FINISHED"))
        progress = None
        if logs:
            last = logs[-1]
            recent = [r["sec_per_step"] for r in logs[-10:] if r.get("sec_per_step")]
            rate = sum(recent) / len(recent) if recent else None
            progress = {
                "step": last.get("step", 0), "total": total, "sec_per_it": rate, "jobid": run_jobs[-1]["jobid"] if run_jobs else None,
                "eta": clock((total - last.get("step", 0)) * rate) if rate else "—",
                "losses": {k: last[k] for k in ("mse", "lpips") if isinstance(last.get(k), (int, float))},
                "log_age_s": time.time() - os.path.getmtime(log_path),
                "extra": {k: last.get(k) for k in ("grad_norm", "peak_mem_gb", "image_out_abs", "mask_gamma_abs")},
            }
        try:
            checkpoints = sorted((e for e in os.listdir(os.path.join(out, "checkpoints"))), key=lambda e: int(re.sub(r"\D", "", e) or 0))
        except OSError:
            checkpoints = []
        states = [j["state"] for j in run_jobs]
        state = ("RUNNING" if "RUNNING" in states else "PENDING" if "PENDING" in states
                 else "COMPLETED" if finished else states[-1] if states else "STOPPED")
        runs.append({
            "output_dir": out, "name": f"binary/{name}", "kind": "onestep", "train_args": train_args.get(name),
            "jobs": run_jobs, "progress": progress, "checkpoints": checkpoints, "final_model": finished,
            "samples": [], "val": read_jsonl(os.path.join(out, "val.jsonl")), "state": state,
            "sort": max([int(j["jobid"].split("_")[0]) for j in run_jobs] or [0]),
            "mtime": os.path.getmtime(out) if os.path.isdir(out) else 0,
        })
    return runs


RELIABILITY_OUT = {"reliability_head": "preset/train_output/reliability_head",      # train_reliability.py
                   "reliability_probe": "preset/train_output/reliability_probe"}    # probe_reliability.py
RELIABILITY_HEAD_RE = re.compile(r"^Run (\S+) \((.*?)\), code (\S+), node (\S+)", re.M)
RELIABILITY_STEP_RE = re.compile(r"epoch (\d+) step (\d+)/(\d+): loss ([\d.]+) \(bce ([\d.]+), rho ([\d.]+)\)")


def read_args(out):
    try:
        with open(os.path.join(out, "args.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def reliability_test(path):
    """Test of best.pt (eval_best/results.json) -> {"results": {dataset: {model: {auroc, spearman_p, ece}}}, "verdict"}.
    train_reliability.py writes one model per dataset ("testa"), probe_reliability.py one entry per probe."""
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    keys = ("auroc", "spearman_p", "ece")
    results = {}
    for dataset, value in data.get("results", {}).items():
        models = {"testa": value} if "auroc" in value else value
        results[dataset] = {m: {k: v.get(k) for k in keys} for m, v in models.items() if isinstance(v, dict)}
        # Trivial indicators (AUROC) of train_reliability.py: HF energy of the output, std of the LR
        for name, auroc in (value.get("baselines") or {}).items() if "auroc" in value else ():
            results[dataset][name] = {"auroc": auroc}
    return {"results": results, "verdict": data.get("verdict")}


def reliability_runs(all_jobs):
    """One entry per run of train_reliability.py (cluster/reliability_head.sh) and probe_reliability.py
    (cluster/reliability_probe.sh): progress from the log lines "epoch E step S/T: loss ..." (before them, the last
    tqdm bar: the feature extraction of the probe job), validation from <out>/history.json (one record per epoch)."""
    by_run = {}
    for job in all_jobs:
        if job.get("jobname") not in RELIABILITY_OUT:
            continue
        m = RELIABILITY_HEAD_RE.search(read_head(job["log"], 4096))
        c = re.search(r"\brun:(\S+)", job.get("comment", ""))
        name = m.group(1) if m else c.group(1) if c else None
        if name:
            by_run.setdefault((job["jobname"], name), []).append(job)
    runs = []
    for (jobname, name), run_jobs in by_run.items():
        run_jobs.sort(key=lambda j: int(re.sub(r"\D.*", "", j["jobid"]) or 0))
        job = run_jobs[-1]
        out = os.path.join(RELIABILITY_OUT[jobname], name)
        progress = None
        text = read_tail(job["log"], 64 * 1024)
        steps = list(RELIABILITY_STEP_RE.finditer(text))
        if steps:
            m = steps[-1]
            step, total = int(m.group(2)), int(m.group(3))
            resumed = re.search(r"Resumed from epoch \d+, step (\d+)", read_head(job["log"], 8192))
            first = int(resumed.group(1)) if resumed else 0
            rate = None
            try:
                start = time.mktime(time.strptime(job.get("start") or "", "%Y-%m-%dT%H:%M:%S"))
                if step > first:
                    rate = (os.path.getmtime(job["log"]) - start) / (step - first)
            except (ValueError, OSError):
                pass
            progress = {
                "step": step, "total": total, "sec_per_it": rate, "jobid": job["jobid"],
                "eta": clock((total - step) * rate) if rate else "—",
                "losses": {"loss": float(m.group(4)), "bce": float(m.group(5)), "rho": float(m.group(6))},
                "log_age_s": time.time() - os.path.getmtime(job["log"]) if os.path.exists(job["log"]) else None,
                "extra": {"epoch": int(m.group(1)), "epochs": read_args(out).get("epochs")},
            }
        elif job["state"] == "RUNNING":
            bars = list(TQDM_RE.finditer(text.replace("\r", "\n")))
            if bars:
                m = bars[-1]
                rate = float(m.group(6))
                progress = {"desc": (m.group(1) or "").strip(), "step": int(m.group(2)), "total": int(m.group(3)),
                            "eta": m.group(5).strip(), "jobid": job["jobid"], "losses": {}, "extra": {},
                            "sec_per_it": rate if m.group(7) == "s/it" else (1 / rate if rate else None),
                            "log_age_s": time.time() - os.path.getmtime(job["log"])}
        try:
            with open(os.path.join(out, "history.json")) as f:
                history = json.load(f)
        except (OSError, ValueError):
            history = []
        checkpoints = [c for c in ("best.pt", "last.pt") if os.path.exists(os.path.join(out, c))]
        test = reliability_test(os.path.join(out, "eval_best", "results.json"))
        finished = test is not None
        if finished and progress and progress.get("total"):
            # The log prints the loss every 100 steps: the last steps after the last line are not in it
            progress["step"] = progress["total"]
        states = [j["state"] for j in run_jobs]
        state = ("RUNNING" if "RUNNING" in states else "PENDING" if "PENDING" in states
                 else "COMPLETED" if finished else states[-1])
        runs.append({
            "output_dir": out, "name": f"{jobname}/{name}", "kind": "reliability",
            "jobs": [{k: j.get(k) for k in ("jobid", "state", "elapsed", "start", "end", "nodelist", "reason")} for j in run_jobs],
            "progress": progress, "checkpoints": checkpoints, "final_model": finished, "samples": [],
            "val": history, "test": test, "state": state, "sort": int(re.sub(r"\D.*", "", job["jobid"]) or 0),
            "mtime": os.path.getmtime(out) if os.path.isdir(out) else 0,
        })
    return runs


def evaluations():
    """metrics/<dataset>/results_<model>.json -> {dataset: {model: {metric: value}}}, plus file times; plus the rows
    copied from articles (data_tools/paper_results.json) and their sources."""
    result, mtimes = {}, {}
    for dataset in sorted(os.listdir("metrics")) if os.path.isdir("metrics") else []:
        folder = os.path.join("metrics", dataset)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            prefix = "results_" if name.startswith("results_") else None
            if prefix is None or not name.endswith(".json"):
                continue
            model = name[len(prefix):-len(".json")]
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
            result.setdefault(dataset, {}).setdefault(model, {}).update(values)
            mtimes[model] = max(mtimes.get(model, 0), os.path.getmtime(path))
    # Methods without public code, from their articles (data_tools/paper_results.json: paper_<method> rows)
    sources = {}
    try:
        with open(os.path.join("data_tools", "paper_results.json")) as f:
            paper = json.load(f)
        for dataset, models in paper.get("results", {}).items():
            for model, values in models.items():
                result.setdefault(dataset, {}).setdefault(model, {}).update(values)
        sources = paper.get("sources", {})
    except (OSError, ValueError):
        pass
    return {"results": result, "mtimes": mtimes, "sources": sources}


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


ONESTEP_SECTION_RE = re.compile(r"^## (\S+) on (\S+): (generating|outputs already collected)", re.M)


def section_start(job, dataset, out_dir):
    """When the current section (model and dataset) of a test job started: the latest of the job start, the time
    its outputs were collected and the metrics files the job wrote for earlier sections. (The outputs folder alone
    is days old when the job only recomputes the metrics of outputs generated before.)"""
    try:
        job_start = time.mktime(time.strptime(job.get("start") or "", "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return None
    times = [job_start]
    sample = os.path.join(out_dir, "sample00")
    if os.path.isdir(sample):
        times.append(os.path.getmtime(sample))
    folder = os.path.join("metrics", dataset)
    if os.path.isdir(folder):
        times += [t for t in (os.path.getmtime(os.path.join(folder, n)) for n in os.listdir(folder)) if t >= job_start]
    return max(times)


def onestep_testing_runs(all_jobs):
    """One entry per model tested by cluster/onestep_baselines.sh, one row per dataset, from the logs.

    The script prints "## <model> on <dataset>: generating" (raw images in preset/datasets/output/<model>/<dataset>/raw,
    one per LR image) or "...: outputs already collected", then the metrics print "Image i/N"."""
    runs = {}
    for job in all_jobs:
        script, _ = submit_args(job)
        if script != "cluster/onestep_baselines.sh":
            continue
        # The whole log (a few MB at most): a model and dataset may sit anywhere in a long job of several models
        text = read_head(job["log"], 32 * 1024 * 1024) if job["state"] != "PENDING" else ""
        sections = ONESTEP_SECTION_RE.findall(text)
        if not sections:
            # Not started yet: the model is unknown (it is in the environment), the dataset may end the job name
            dataset = next((d for d in ("RealLR200", "DRealSR", "RealSR", "DIV2K") if job.get("jobname", "").endswith(d)), "—")
            sections = [(job.get("jobname") or "onestep_baselines", dataset, None)]
        for i, (model, dataset, how) in enumerate(sections):
            current = i == len(sections) - 1
            run_info = runs.setdefault(model, {"name": model, "rows": {}})
            row = {"jobid": job["jobid"], "dataset": dataset, "model": model if how else None, "state": job["state"],
                   "elapsed": job.get("elapsed"), "phase": None, "done": None, "total": None, "sec_per_item": None}
            if not current or job["state"] == "COMPLETED":
                row["phase"] = "done"
            elif job["state"] == "PENDING":
                row["phase"] = "queued"
            elif job["state"] != "RUNNING":
                row["phase"] = "stopped"
            if how and row["phase"] is None:
                tail = text[text.rfind(f"## {model} on {dataset}:"):]
                try:
                    total = len(os.listdir(os.path.join("preset/datasets/test_datasets", dataset, "test_LR")))
                except OSError:
                    total = None
                found = re.findall(r"Image (\d+)/(\d+):", tail)
                if found:
                    row["phase"] = "metrics"
                    row["done"], row["total"] = int(found[-1][0]), int(found[-1][1])
                    started = section_start(job, dataset, os.path.join("preset/datasets/output", model, dataset))
                    if started and row["done"]:
                        row["sec_per_item"] = (time.time() - started) / row["done"]
                else:
                    row["phase"] = "generation"
                    raw = os.path.join("preset/datasets/output", model, dataset, "raw")
                    if not os.path.isdir(raw):   # tests started before the outputs moved to output/
                        raw = os.path.join("preset/datasets/external_raw", model, dataset)
                    times = sorted(m for _, m in output_files(raw))
                    row["done"], row["total"] = len(times), total
                    latest = times[-50:]
                    if len(latest) > 1 and latest[-1] > latest[0]:
                        row["sec_per_item"] = (latest[-1] - latest[0]) / (len(latest) - 1)
            row["metrics"] = bool(how) and os.path.exists(os.path.join("metrics", dataset, f"results_{model}.json"))
            run_info["rows"][dataset] = row   # the latest job of a dataset wins
    return [{"name": r["name"], "rows": list(r["rows"].values()),
             "state": ("RUNNING" if any(x["state"] == "RUNNING" for x in r["rows"].values())
                       else "PENDING" if any(x["state"] == "PENDING" for x in r["rows"].values()) else "COMPLETED"),
             "last_jobid": max(int(re.sub(r"\D.*", "", x["jobid"]) or 0) for x in r["rows"].values())}
            for r in runs.values()]


SEGHALL_HEAD_RE = re.compile(r"^## seghall (\S+): (.+)$", re.M)
SEGHALL_PROGRESS_RE = re.compile(r"^(sam2|m2f): (\d+)/(\d+)", re.M)
SEGHALL_DONE_RE = re.compile(r"^(\S+) on (\S+) \(\d+ images\):", re.M)


def seconds(elapsed):
    """Slurm elapsed time ([D-]HH:MM:SS or MM:SS) in seconds."""
    days, _, clock_text = (elapsed or "").rpartition("-")
    parts = [int(x) for x in clock_text.split(":") if x.isdigit()]
    total = 0
    for part in parts:
        total = total * 60 + part
    return total + (int(days) * 86400 if days.isdigit() else 0)


def seghall_runs(all_jobs):
    """Jobs of cluster/seg_hallucination.sh (data_tools/seg_hallucination.py), one row per dataset (the latest job
    wins). The script prints "## seghall <dataset>: <models>", then "<segmenter>: i/N", then "<model> on <dataset>".
    Logs written before the header line existed give the dataset from the number of images."""
    by_count = {}
    for dataset in ("RealSR", "DRealSR", "DIV2K"):
        try:
            by_count[len(os.listdir(os.path.join("preset/datasets/test_datasets", dataset, "test_HR")))] = dataset
        except OSError:
            pass
    rows = {}
    for job in sorted(all_jobs, key=lambda j: int(re.sub(r"\D.*", "", j["jobid"]) or 0)):
        script, _ = submit_args(job)
        if script != "cluster/seg_hallucination.sh":
            continue
        text = read_tail(job["log"], 256 * 1024) if job["state"] != "PENDING" else ""
        heads, progress = SEGHALL_HEAD_RE.findall(text), SEGHALL_PROGRESS_RE.findall(text)
        finished = SEGHALL_DONE_RE.findall(text)
        if heads:
            dataset, models = heads[-1][0], heads[-1][1].split()
        elif finished:
            dataset, models = finished[-1][1], [m for m, d in finished if d == finished[-1][1]]
        else:
            dataset, models = (by_count.get(int(progress[-1][2]), "—") if progress else "—"), []
        if dataset == "—" and job["state"] not in ("RUNNING", "PENDING"):
            continue   # stopped before its first progress line
        row = {"jobid": job["jobid"], "dataset": dataset, "model": None, "kind": "seghall", "models": models,
               "state": job["state"], "elapsed": job.get("elapsed"), "phase": None, "done": None, "total": None,
               "sec_per_item": None}
        if job["state"] == "COMPLETED":
            row["phase"] = "done"
        elif job["state"] == "PENDING":
            row["phase"] = "queued"
        elif job["state"] != "RUNNING":
            row["phase"] = "stopped"
        elif progress:
            kind, done, total = progress[-1]
            row.update(phase=kind, done=int(done), total=int(total))
            if kind == "sam2" and int(done):
                row["sec_per_item"] = seconds(job.get("elapsed")) / int(done)
        else:
            row["phase"] = "loading"
        row["metrics"] = bool(models) and all(
            os.path.exists(os.path.join("metrics", dataset, f"seghall_{m}.json")) for m in models)
        rows[dataset] = row
    if not rows:
        return []
    states = [r["state"] for r in rows.values()]
    return [{"name": "Metrica allucinazioni", "rows": list(rows.values()),
             "state": "RUNNING" if "RUNNING" in states else "PENDING" if "PENDING" in states else "COMPLETED",
             "last_jobid": max(int(re.sub(r"\D.*", "", r["jobid"]) or 0) for r in rows.values())}]


def other_jobs(all_jobs, runs):
    """The active jobs that no section shows (data preparation, one-off checks, a training waiting for a dependency
    whose run is unknown...), each with the last progress bar of its log, so that every job is visible."""
    claimed = {j["jobid"] for r in runs for j in r.get("jobs") or []}
    result = []
    for job in all_jobs:
        if job["state"] not in ("RUNNING", "PENDING") or job["jobid"] in claimed:
            continue
        script, _ = submit_args(job)
        if script in KNOWN_SCRIPTS:
            continue
        progress = None
        if job["state"] == "RUNNING":
            matches = list(TQDM_RE.finditer(read_tail(job["log"], 16 * 1024).replace("\r", "\n")))
            if matches:
                m = matches[-1]
                rate = float(m.group(6))
                progress = {"desc": (m.group(1) or "").strip(), "step": int(m.group(2)), "total": int(m.group(3)),
                            "elapsed": m.group(4), "eta": m.group(5).strip(),
                            "sec_per_it": rate if m.group(7) == "s/it" else (1 / rate if rate else None), "losses": {}}
        result.append({
            "name": job.get("jobname") or job["jobid"], "kind": "job", "state": job["state"], "script": script,
            "jobs": [{k: job.get(k) for k in ("jobid", "state", "elapsed", "start", "nodelist", "reason", "dependency")}],
            "progress": progress, "checkpoints": [], "final_model": False, "samples": [],
            "sort": int(re.sub(r"\D.*", "", job["jobid"]) or 0), "mtime": 0,
        })
    return result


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


def finite(value):
    """NaN and infinity (e.g. a diverged validation) become null: they are not valid JSON for the browser."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="~/SegESR")
    parser.add_argument("--days", type=int, default=30, help="Jobs submitted in the last N days.")
    parser.add_argument("--disk", action="store_true")
    args = parser.parse_args()
    os.chdir(os.path.expanduser(args.root))
    if args.disk:
        print(json.dumps(finite(disk_usage())))
        return
    all_jobs = jobs(args.days)
    runs = training_runs(all_jobs) + onestep_runs(all_jobs) + reliability_runs(all_jobs)
    tests = testing_runs(all_jobs) + onestep_testing_runs(all_jobs) + seghall_runs(all_jobs)
    runs = sorted(runs + other_jobs(all_jobs, runs), key=lambda r: (r["sort"], r.get("mtime", 0)), reverse=True)
    print(json.dumps(finite({
        "time": time.time(), "host": os.uname().nodename, "jobs": all_jobs, "runs": runs,
        "evaluations": evaluations(), "tests": sorted(tests, key=lambda r: r["last_jobid"], reverse=True), "errors": errors(all_jobs),
    }), allow_nan=False))


if __name__ == "__main__":
    main()
