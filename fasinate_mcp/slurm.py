"""slurm for the agent's jobs: what is queued (squeue), submitting (sbatch),
cancelling (scancel), when a job would start (sbatch --test-only), the record
of every job the agent submitted (jobs.jsonl), and the lock submissions take
turns with.

Every job runs as the user, so slurm can't tell the agent's from the user's
own but by what the server names them: fasinate-agent-L<k>, after the lane k
it runs in, with --comment=<run_id>:<stage>. The caps (agent section of the
configuration) are held here, by the estimates of the jobs squeue shows.
"""

import datetime
import json
import os
import re
import shutil
import socket
import subprocess
import time

from ddml_bench.executors.slurm import ACTIVE_STATES

from .estimate import slurm_seconds

SQUEUE_FORMAT = "%i|%T|%r|%j|%M|%k"
# A job's estimate where the record has none (e.g. a job of another version)
UNKNOWN_JOB_S = 3600.0
# How long sbatch --test-only's answer is kept, and how long it may take
TEST_ONLY_KEEP_S = 600
TEST_ONLY_TIMEOUT_S = 8
_START = re.compile(r"to start at (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)")


class SlurmError(Exception):
    pass


def _run(command, timeout=30):
    try:
        return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              universal_newlines=True, timeout=timeout,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SlurmError("%s failed: %s" % (command[0], error))


def agent_jobs(settings):
    """{job: {state, reason, name, elapsed_s, comment, lane}} of the user's jobs
    named as the agent's that are still to run or running; None if squeue
    can't tell."""
    try:
        result = _run(["squeue", "-h", "-u", settings.user, "-o", SQUEUE_FORMAT])
    except SlurmError:
        return None
    if result.returncode != 0:
        return None
    jobs = {}
    for line in result.stdout.splitlines():
        fields = line.strip().split("|", 5)
        if len(fields) < 4 or not fields[3].startswith(settings.job_prefix):
            continue
        fields += [""] * (6 - len(fields))
        job, state, reason, name, elapsed, comment = fields
        # (A job waiting for one that failed never runs)
        if state not in ACTIVE_STATES or reason == "DependencyNeverSatisfied":
            continue
        lane = name[len(settings.job_prefix):]
        jobs[job] = {"state": state, "reason": reason, "name": name,
                     "elapsed_s": slurm_seconds(elapsed) or 0, "comment": comment,
                     "lane": int(lane) if lane.isdigit() else None}
    return jobs


def submit(command):
    """sbatch --parsable COMMAND...; the job's ID."""
    result = _run(command, timeout=60)
    job = result.stdout.strip().split(";")[0]
    if result.returncode != 0 or not job.isdigit():
        raise SlurmError("sbatch failed: %s" % (result.stderr or result.stdout).strip())
    return job


# What sacct says of a finished job (ElapsedRaw in seconds, TimelimitRaw in
# minutes, MaxRSS of each step)
SACCT_FIELDS = ("JobID", "State", "ExitCode", "ElapsedRaw", "TimelimitRaw", "MaxRSS",
                "NodeList")
# The states sacct ends a job in
FINISHED_STATES = ("COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",
                   "PREEMPTED", "CANCELLED", "BOOT_FAIL", "DEADLINE")
_SIZE = re.compile(r"^(\d+(?:\.\d+)?)([KMGTP]?)$")


def _megabytes(text):
    found = _SIZE.match(text.strip())
    if not found:
        return None
    power = " KMGTP".index(found.group(2) or " ") - 2
    return round(float(found.group(1)) * 1024.0 ** power, 1)


def accounting(jobs):
    """{job: {state, cancelled_by, exit_code, signal, elapsed_s, time_limit_s,
    max_rss_mb, node}} that sacct has of the jobs (IDs), for those it has; None
    if sacct can't say at all (not there, or no accounting)."""
    ids = sorted({str(j) for j in jobs if str(j).isdigit()}, key=lambda j: (len(j), j))
    found = {}
    for start in range(0, len(ids), 200):
        chunk = ids[start:start + 200]
        try:
            result = _run(["sacct", "-n", "-P", "-j", ",".join(chunk), "-o",
                           ",".join(SACCT_FIELDS)])
        except SlurmError:
            return found or None
        if result.returncode != 0:
            return found or None
        for line in result.stdout.splitlines():
            fields = line.split("|")
            if len(fields) < len(SACCT_FIELDS):
                continue
            job, state, exit_code, elapsed, limit, rss, nodes = fields[:len(SACCT_FIELDS)]
            base, _, step = job.partition(".")
            if base not in chunk:
                continue
            entry = found.setdefault(base, {})
            if not step:
                words = state.split()
                code, _, signal = exit_code.partition(":")
                entry.update(
                    state=words[0] if words else "",
                    cancelled_by=words[2] if len(words) > 2 and words[1] == "by" else None,
                    exit_code=int(code) if code.isdigit() else None,
                    signal=int(signal) if signal.isdigit() else None,
                    elapsed_s=int(elapsed) if elapsed.isdigit() else None,
                    time_limit_s=int(limit) * 60 if limit.isdigit() else None,
                    node=nodes if nodes and nodes not in ("None assigned", "(null)") else None)
            size = _megabytes(rss) if rss else None
            if size is not None:
                entry["max_rss_mb"] = max(entry.get("max_rss_mb") or 0.0, size)
    return found


def expected_starts(jobs):
    """{job: seconds from now} until slurm expects the pending jobs to start
    (squeue --start), of those it has an estimate for (none for a job that
    waits for another)."""
    ids = [str(j) for j in jobs if str(j).isdigit()]
    if not ids:
        return {}
    try:
        result = _run(["squeue", "-h", "--start", "-j", ",".join(ids), "-o", "%i|%S"])
    except SlurmError:
        return {}
    found = {}
    now = datetime.datetime.now()
    for line in result.stdout.splitlines() if result.returncode == 0 else []:
        job, _, text = line.strip().partition("|")
        try:
            start = datetime.datetime.strptime(text.strip(), "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            continue
        found[job] = max((start - now).total_seconds(), 0.0)
    return found


def jobs_ahead(job, partition):
    """How many jobs pending in the partition slurm ranks above the job (by
    priority), or None if squeue doesn't say."""
    command = ["squeue", "-h", "-t", "PENDING", "-o", "%i|%Q"]
    if partition:
        command[2:2] = ["-p", partition]
    try:
        result = _run(command)
    except SlurmError:
        return None
    if result.returncode != 0:
        return None
    priorities = {}
    for line in result.stdout.splitlines():
        name, _, priority = line.strip().partition("|")
        if priority.isdigit():
            priorities[name] = int(priority)
    if job not in priorities:
        return None
    return sum(1 for other, value in priorities.items()
               if other != job and value > priorities[job])


def cancel(jobs):
    if not jobs:
        return
    result = _run(["scancel"] + list(jobs))
    if result.returncode != 0:
        raise SlurmError("scancel failed: %s" % (result.stderr or result.stdout).strip())


_starts = {}


def earliest_start(partition, constraint, time_text):
    """Seconds from now until slurm would start a job of these settings
    (sbatch --test-only), or None if it doesn't say; kept a while."""
    key = (partition, constraint, time_text)
    found = _starts.get(key)
    if found and time.time() - found[0] < TEST_ONLY_KEEP_S:
        return found[1]
    command = ["sbatch", "--test-only", "--time=" + time_text, "--wrap=true"]
    if partition:
        command.append("--partition=" + partition)
    if constraint:
        command.append("--constraint=" + constraint)
    value = None
    try:
        result = _run(command, timeout=TEST_ONLY_TIMEOUT_S)
        match = _START.search(result.stderr + result.stdout)
        if match:
            start = datetime.datetime.strptime(match.group(1), "%Y-%m-%dT%H:%M:%S")
            value = max((start - datetime.datetime.now()).total_seconds(), 0.0)
    except SlurmError:
        value = None
    _starts[key] = (time.time(), value)
    return value


class JobIndex(object):
    """Every job the agent submitted, a JSON line each: job, run_id, lane,
    stage, key, kind, events, estimate_s, time_limit_s, simulator, pid,
    energy, fixed_s, log, submitted."""

    def __init__(self, path):
        self.path = path

    def add(self, entries):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a") as stream:
            for entry in entries:
                stream.write(json.dumps(entry, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def entries(self):
        try:
            with open(self.path) as stream:
                lines = stream.read().splitlines()
        except OSError:
            return []
        found = []
        for line in lines:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict) and str(entry.get("job", "")).isdigit():
                found.append(entry)
        return found

    def by_job(self):
        return dict((entry["job"], entry) for entry in self.entries())

    def of_run(self, run_id):
        return [entry for entry in self.entries() if entry.get("run_id") == run_id]


def outstanding(settings, index, active):
    """What the agent's jobs in the queue still have to run, by their
    estimates: {cpu_s, jobs, lanes: {lane: seconds}, unrecorded}."""
    records = index.by_job()
    loads = dict((lane, 0.0) for lane in range(settings.lanes))
    total, unrecorded = 0.0, 0
    for job, info in (active or {}).items():
        entry = records.get(job)
        if entry is None:
            unrecorded += 1
        estimate = float(entry.get("estimate_s", UNKNOWN_JOB_S)) if entry else UNKNOWN_JOB_S
        left = estimate - (info["elapsed_s"] if info["state"] == "RUNNING" else 0)
        # (A job past its estimate is still running: count a little of it)
        left = max(left, 0.05 * estimate if info["state"] == "RUNNING" else estimate)
        total += left
        lane = entry.get("lane") if entry else info.get("lane")
        if lane is not None:
            loads[lane] = loads.get(lane, 0.0) + left
    return {"cpu_s": total, "jobs": len(active or {}), "lanes": loads,
            "unrecorded": unrecorded}


def assign_lanes(chains, loads):
    """{chain: lane} for chains {name: seconds}, the longest first, each to
    the lane with the least to do so far; and the lanes' loads after."""
    loads = dict(loads)
    assigned = {}
    for name, seconds in sorted(chains.items(), key=lambda item: (-item[1], item[0])):
        lane = min(loads, key=lambda k: (loads[k], k))
        assigned[name] = lane
        loads[lane] += seconds
    return assigned, loads


class LockBusy(Exception):
    pass


class SubmitLock(object):
    """Held while a submission checks the caps and submits: an atomic mkdir
    in the agent's data folder (which holds on network file systems), so that
    two servers, of boxes in two projects, can't both take the last of the
    headroom. A lock older than stale_s is taken to be left behind."""

    def __init__(self, path, wait_s=120, stale_s=1800):
        self.path, self.wait_s, self.stale_s = path, wait_s, stale_s

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        deadline = time.time() + self.wait_s
        while True:
            try:
                os.mkdir(self.path)
                with open(os.path.join(self.path, "owner"), "w") as stream:
                    stream.write("%s %d %s\n" % (socket.gethostname(), os.getpid(),
                                                 time.strftime("%Y-%m-%d %H:%M:%S")))
                return self
            except FileExistsError:
                try:
                    age = time.time() - os.path.getmtime(self.path)
                except OSError:
                    continue
                if age > self.stale_s:
                    shutil.rmtree(self.path, ignore_errors=True)
                    continue
                if time.time() > deadline:
                    raise LockBusy("another submission has held %s for %d s" % (self.path, age))
                time.sleep(0.5)

    def __exit__(self, *exc):
        shutil.rmtree(self.path, ignore_errors=True)
        return False
