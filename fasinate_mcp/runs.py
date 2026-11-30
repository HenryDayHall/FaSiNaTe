"""The agent's runs: one per request, named by its run_id (request.py).

A run is planned as any run of the pipeline is: make_plan() with the run's
configuration after the others (FASINATE_CONFIG), the stages generate, geant4
or models, reconstruct and extract, and the one simulator asked for; then
Graph(plan).find_status() says what is done, here, as every stage it plans
says so by its files alone. Nothing else keeps track of a run but its
files, the jobs.tsv of its submissions and the agent's record of its jobs.

Submitting runs in the background, a run at a time, as the slurm executor
does (ddml_bench/executors/slurm.py), into a submission folder of the run's
slurm/ of its own, so that the pipeline's own tools read it too:

  1. the plan, and what is done, worked out in the environment the jobs run
     in, which checks that it can run them (ddml-bench tasks, through
     scripts/run_in_environment.sh, which builds DDML first if it must);
  2. the job script, job.sh;
  3. under the lock (slurm.SubmitLock): the caps checked again with what the
     queue has now, and a job per task still to do, each segment's chain
     (generate, simulate, reconstruct, extract) in one lane, named after it
     with --dependency=singleton, each waiting for the jobs of what it needs
     (afterok, --kill-on-invalid-dep=yes), with its estimate times the margin
     as its time limit, --nice and --comment=<run_id>:<stage>.

A task that a job of an earlier submission of the run is still queued or
running for isn't submitted again: its job is waited for.
"""

import datetime
import json
import math
import os
import queue
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time

import yaml

from ddml_bench.config import REPO_DIR
from ddml_bench.environment import launcher_command
from ddml_bench.executors.slurm import RECORDS, RECORDS_HEADER, log_name, sbatch_command, \
    write_job_script
from ddml_bench.graph import DONE, TODO, Graph, PlanError, make_plan
from ddml_bench.layout import segment_bounds
from ddml_bench.models import ModelError, load_models, reference

from . import request as gun
from . import results
from . import simulators as sims
from . import slurm
from .estimate import STAGE_KIND, Estimator, slurm_seconds, time_limit, worst

# make_plan() reads FASINATE_CONFIG from the environment, so plans are made
# one at a time
PLAN_LOCK = threading.Lock()
# How long the environment's step of a submission may take (it may build DDML)
ENVIRONMENT_TIMEOUT_S = 3 * 3600
# The states of a run, as state.json records them; the rest (queued, running,
# done, failed) get_status() works out from the files and the queue
SUBMITTING, SUBMITTED, REFUSED, FAILED, CANCELLED, INTERRUPTED = (
    "submitting", "submitted", "refused", "failed", "cancelled", "interrupted")
FINAL_STATES = (REFUSED, FAILED, CANCELLED, INTERRUPTED, "done")
# The keys of particles.npz, and what each is
SCHEMA = [
    ("event_offsets", "(n_events + 1,) int64", "event i's particles are "
     "[event_offsets[i], event_offsets[i + 1])"),
    ("event_number", "(n_events,) int64", "each event's number among the gun's, from 0"),
    ("pfo_energy", "(n_particles,) float32", "GeV"),
    ("pfo_px", "(n_particles,) float32", "GeV"),
    ("pfo_py", "(n_particles,) float32", "GeV"),
    ("pfo_pz", "(n_particles,) float32", "GeV"),
    ("pfo_mass", "(n_particles,) float32", "GeV"),
    ("pfo_type", "(n_particles,) int32", "Pandora's particle type, a PDG code"),
    ("pfo_charge", "(n_particles,) float32", "e"),
    ("true_pdg", "(n_events,) int32", "the gun's particle"),
    ("true_energy", "(n_events,) float32", "GeV"),
    ("true_px", "(n_events,) float32", "GeV"),
    ("true_py", "(n_events,) float32", "GeV"),
    ("true_pz", "(n_events,) float32", "GeV"),
    ("true_vertex", "(n_events, 3) float32", "mm, where the gun starts the particle"),
    ("metadata", "() str", "JSON: the request, run_id, simulator, seeds, Key4hep release, "
     "DDML commit, the model's sha256 sums, the trigger's coverage, the schema version"),
]
MAX_ROWS = 50
# The failures get_status describes, at most
MAX_FAILURES = 5
# Why a job ended without its task done, by what slurm and its log say
CAUSES = {
    "time_limit": "killed at its time limit, which is its estimate times the margin: smaller "
                  "jobs (events_per_job) get done within theirs",
    "memory": "killed for using more memory than slurm gave it",
    "node_failure": "its node failed, which has nothing to do with the request: retry_run",
    "preempted": "slurm preempted it, which has nothing to do with the request: retry_run",
    "cancelled": "cancelled while it ran",
    "crashed": "its program failed: the tails of its logs say why",
    "no_output": "it finished, but without its output",
    "killed": "slurm ended it before it finished (its time limit, memory, node or "
              "preemption; sacct, which would say which, isn't there)",
    "not_run": "it never ran: a job it needed failed, or it was cancelled while it waited",
}
# What of a log may reach the agent: no terminal control sequences, nor more
# than so many characters
_CONTROL = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b[@-_]|[\x00-\x08\x0b-\x1f\x7f]")
MAX_TAIL = 2500
# What job.sh says as a job starts and finishes (ddml_bench/executors/slurm.py)
_STARTED = re.compile(r"^ddml-bench: job (\S*) on \S+, (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d): ")
_ENDED = re.compile(r"^ddml-bench: job (\S*) finished (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d), "
                    r"with status (\d+)")


class RunError(Exception):
    pass


def _now():
    return datetime.datetime.now().replace(microsecond=0).isoformat()


def _read_json(path, default=None):
    try:
        with open(path) as stream:
            return json.load(stream)
    except (OSError, ValueError):
        return default


def _write_json(path, data):
    partial = "%s.%s.%d.partial" % (path, socket.gethostname(), os.getpid())
    with open(partial, "w") as stream:
        json.dump(data, stream, indent=1, sort_keys=True, default=str)
        stream.write("\n")
    os.replace(partial, path)


def _hours(seconds):
    return round(seconds / 3600.0, 3)


class Run(object):
    """A run's folder: request.json, config.yaml, state.json, submit.log, and
    data/, its data folder."""

    def __init__(self, settings, run_id):
        self.settings = settings
        self.id = run_id
        self.dir = settings.run_dir(run_id)
        self.data_dir = os.path.join(self.dir, "data")
        self.config_path = os.path.join(self.dir, "config.yaml")
        self.request_path = os.path.join(self.dir, "request.json")
        self.state_path = os.path.join(self.dir, "state.json")
        self.log_path = os.path.join(self.dir, "submit.log")
        self.slurm_dir = os.path.join(self.data_dir, "slurm")
        self.particles_path = os.path.join(self.dir, "particles.npz")

    @property
    def exists(self):
        return os.path.isfile(self.request_path)

    @property
    def record(self):
        return _read_json(self.request_path, {})

    @property
    def state(self):
        return _read_json(self.state_path, {})

    def set_state(self, **fields):
        state = self.state
        state.update(fields, updated=_now())
        _write_json(self.state_path, state)
        return state

    def log(self, message):
        with open(self.log_path, "a") as stream:
            stream.write("%s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), message))

    def submissions(self):
        """The run's submission folders, oldest first."""
        try:
            names = sorted(os.listdir(self.slurm_dir))
        except OSError:
            return []
        return [os.path.join(self.slurm_dir, n) for n in names if n.startswith("pipeline_")]

    def jobs(self):
        """{task key: (job, stage, log)} of the latest job of each task."""
        found = {}
        for folder in self.submissions():
            try:
                with open(os.path.join(folder, RECORDS)) as stream:
                    lines = stream.read().splitlines()
            except OSError:
                continue
            for line in lines:
                fields = line.split("\t")
                if not line.startswith("#") and len(fields) >= 4:
                    found[fields[2]] = (fields[0], fields[1], fields[3])
        return found


class Runs(object):
    """Everything the tools do to runs."""

    def __init__(self, settings):
        self.settings = settings
        self.estimator = Estimator(settings)
        self.index = slurm.JobIndex(settings.index_path)
        self._queue = queue.Queue()
        self._pending = set()  # run_ids queued or being submitted here
        self._cancelled = set()
        self._lock = threading.Lock()
        self._worker = None
        self._size = (0.0, None)  # (when, bytes) of the agent's data folder
        # This server, as the jobs it submits record it: its session
        self.server = "%s:%d:%d" % (socket.gethostname(), os.getpid(), int(time.time()))
        os.makedirs(settings.runs_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # The simulators, and planning

    def simulators(self):
        """{name: simulator} of Geant4 and the models, as the plans have them."""
        try:
            models = load_models()
        except ModelError as error:
            raise RunError(str(error))
        found = {"geant4": reference(self.settings.config)}
        for model in models:
            found[model["name"]] = model
        return found

    def describe_simulators(self):
        found = self.simulators()
        plan = {"reference": found["geant4"],
                "models": [s for name, s in found.items() if name != "geant4"]}
        return sims.describe(plan, self.estimator.timing, self.settings)

    def _configuration(self, request, data_dir, segments):
        return gun.configuration(request, data_dir, segments,
                                 list((self.settings.config.get("scenarios") or {}).keys()))

    def _plan(self, config_path, simulator):
        """The plan of a run's configuration, and its graph with each task's
        status, here."""
        files = self.settings.base_config_files + [config_path]
        stage = "geant4" if simulator == "geant4" else "models"
        with PLAN_LOCK:
            before = os.environ.get("FASINATE_CONFIG")
            os.environ["FASINATE_CONFIG"] = ":".join(files)
            try:
                plan = make_plan(simulators=[simulator],
                                 stages=["generate", stage, "reconstruct", "extract"],
                                 slurm=True)
            except PlanError as error:
                raise RunError("the pipeline can't plan it: %s" % error)
            finally:
                if before is None:
                    os.environ.pop("FASINATE_CONFIG", None)
                else:
                    os.environ["FASINATE_CONFIG"] = before
        try:
            graph = Graph(plan).find_status()
        except PlanError as error:
            raise RunError("the pipeline can't plan it: %s" % error)
        return plan, graph

    def plan_run(self, run):
        return self._plan(run.config_path, run.record["request"]["simulator"])

    def _plan_request(self, request, run, segments):
        """The plan of a request, from its run's configuration if it has one,
        or else from one written for the moment."""
        if run.exists:
            return self.plan_run(run)
        folder = os.path.join(self.settings.data_dir, "tmp")
        os.makedirs(folder, exist_ok=True)
        handle, path = tempfile.mkstemp(dir=folder, prefix=run.id + ".", suffix=".yaml")
        try:
            with os.fdopen(handle, "w") as stream:
                yaml.safe_dump(self._configuration(request, run.data_dir, segments), stream,
                               sort_keys=False)
            return self._plan(path, request["simulator"])
        finally:
            os.remove(path)

    # ------------------------------------------------------------------
    # A request: checked, costed

    def _prepare(self, raw):
        simulators = self.simulators()
        try:
            request = gun.normalise(raw, self.settings, list(simulators))
        except gun.RequestError as error:
            raise RunError(str(error))
        simulator = simulators[request["simulator"]]
        run = Run(self.settings, gun.run_id(request, self.settings, simulator))
        rates, coverage = self.estimator.rates(request, simulator)
        # A run keeps the segments it was first planned with, so that its
        # files keep their names
        segments = run.record.get("segments") if run.exists else None
        if not segments:
            segments = self.estimator.segments(request, rates)
        return request, simulator, run, rates, coverage, segments

    @staticmethod
    def _events_of(plan, request):
        """{input file: its events} of the plan's agent_gun inputs."""
        found = {}
        for group in plan["scenarios"]:
            for entry in group["inputs"]:
                if "segment" in entry:
                    index, count = entry["segment"]
                    start, stop = segment_bounds(request["n_events"], count)[index - 1]
                    found[entry["file"]] = stop - start
                else:
                    found[entry["file"]] = request["n_events"]
        return found

    def _cost(self, tasks, rates, events_of):
        """[{key, stage, kind, input, events, seconds, low, high}] of the tasks."""
        costed = []
        fixed = self.settings.fixed_s
        for task in tasks:
            kind = STAGE_KIND[task["stage"]]
            events = events_of.get(task["input_file"], 0)
            rate = rates[kind]
            costed.append({"key": task["key"], "stage": task["stage"], "kind": kind,
                           "input": task["input_file"], "events": events,
                           "seconds": fixed[kind] + events * rate.seconds,
                           "low": fixed[kind] + events * rate.low,
                           "high": fixed[kind] + events * rate.high})
        return costed

    def _queue_wait(self, plan, costed):
        """Seconds slurm says the first job would wait, or None."""
        if not costed:
            return None
        first = costed[0]
        settings = plan["slurm"]["stages"][first["stage"]]
        text, _ = time_limit(first["seconds"], self.settings)
        return slurm.earliest_start(settings.get("partition"), settings.get("constraint"), text)

    def estimate(self, raw, for_submit=False):
        """What time_estimate_gun returns, and (with for_submit) what
        submitting needs: the run, the plan's tasks and their costs."""
        request, simulator, run, rates, coverage, segments = self._prepare(raw)
        plan, graph = self._plan_request(request, run, segments)
        selected = [t for t in graph.list if t["status"] in (DONE, TODO)]
        extracts = [t for t in selected if t["stage"] == "extract"]
        todo = [t for t in graph.tasks(TODO) if not t.get("fetch")]
        # What jobs of earlier submissions of the run are still queued for
        active = slurm.agent_jobs(self.settings)
        earlier = run.jobs()
        queued = dict((t["key"], earlier[t["key"]][0]) for t in todo
                      if t["key"] in earlier and active is not None
                      and earlier[t["key"]][0] in active)
        to_submit = [t for t in todo if t["key"] not in queued]
        events_of = self._events_of(plan, request)
        costed = self._cost(to_submit, rates, events_of)
        cpu = sum(c["seconds"] for c in costed)
        low = sum(c["low"] for c in costed)
        high = sum(c["high"] for c in costed)

        # The lanes: each segment's chain in one, after what is there already
        out = slurm.outstanding(self.settings, self.index, active)
        chains = {}
        for item in costed:
            chains[item["input"]] = chains.get(item["input"], 0.0) + item["seconds"]
        assigned, loads = slurm.assign_lanes(chains, out["lanes"])
        used = sorted(set(assigned.values()))
        compute = max([sum(chains[c] for c in chains if assigned[c] == lane)
                       for lane in used] or [0.0])
        finish = max([loads[lane] for lane in used] or [0.0])
        wait = None if for_submit else self._queue_wait(plan, costed)

        settings = self.settings
        cap_s = settings.max_cpu_hours * 3600
        headroom_s = max(cap_s - out["cpu_s"], 0.0)
        headroom_jobs = max(settings.max_queued_jobs - out["jobs"], 0)
        alone = cpu <= cap_s
        fits = alone and cpu <= headroom_s and len(costed) <= headroom_jobs
        reasons = []
        if not alone:
            reasons.append("it alone is %.1f CPU hours, over the cap of %g"
                           % (cpu / 3600.0, settings.max_cpu_hours))
        elif cpu > headroom_s:
            reasons.append("it is %.1f CPU hours, and the agent's jobs already queued have "
                           "%.1f of the cap of %g still to run"
                           % (cpu / 3600.0, out["cpu_s"] / 3600.0, settings.max_cpu_hours))
        if len(costed) > headroom_jobs:
            reasons.append("it is %d jobs, and the agent has %d of its %d in the queue"
                           % (len(costed), out["jobs"], settings.max_queued_jobs))
        confidence = worst(rates["simulate"].confidence, rates["reconstruct"].confidence)
        notes = list(dict.fromkeys(rates["simulate"].notes + rates["reconstruct"].notes))
        outside = sims.outside(request, simulator, self.settings)
        if simulator["name"] != "geant4":
            notes += sims.notes(request, simulator, self.settings)
        if active is None:
            notes.append("squeue can't be read, so the jobs already queued aren't counted")
        if out["unrecorded"]:
            notes.append("%d of the agent's queued jobs have no estimate on record; each is "
                         "counted as %g CPU hours" % (out["unrecorded"],
                                                      slurm.UNKNOWN_JOB_S / 3600))
        if confidence == "unknown":
            notes.append("the estimate is a guess: submit a short calibration run of the same "
                         "request first (e.g. n_events=20, a few minutes of CPU), and later "
                         "estimates of it take that run's times")
        if not costed and extracts and all(t["status"] == DONE for t in extracts):
            notes.append("everything is made already: get_particles(run_id) has it")
        longest = max([c["seconds"] for c in costed] or [0.0])
        result = {
            "run_id": run.id,
            "request": request,
            "plan": {
                "simulator": simulator["name"], "events": request["n_events"],
                "segments": segments, "jobs": len(costed),
                "events_per_job": -(-request["n_events"] // segments),
                "events_per_job_asked": request.get("events_per_job"),
                "recommended_events_per_job": self.estimator.recommended_events_per_job(rates),
                "longest_job_hours": _hours(longest),
                "already_done": sorted({t["stage"] for t in selected if t["status"] == DONE}),
                "already_queued": len(queued),
                "complete": bool(extracts) and all(t["status"] == DONE for t in extracts),
            },
            "per_event_s": dict((kind, round(rates[kind].seconds, 4))
                                for kind in ("simulate", "reconstruct")),
            "fixed_per_job_s": dict((kind, settings.fixed_s[kind])
                                    for kind in ("simulate", "reconstruct")),
            "per_event_sources": dict((kind, rates[kind].source)
                                      for kind in ("simulate", "reconstruct")),
            "cpu_hours": {"total": _hours(cpu), "low": _hours(low), "high": _hours(high)},
            "wall_hours": {"compute": _hours(compute),
                           "lane_wait": _hours(max(finish - compute, 0.0)),
                           "queue_estimate": None if wait is None else _hours(wait),
                           "queue_reliable": False,
                           "lanes": len(used)},
            "confidence": confidence,
            "model_coverage": coverage,
            "validity": {"inside": not outside, "outside": outside,
                         "if_outside": self.settings.outside_validity},
            "caps": {
                "outstanding_cpu_hours": _hours(out["cpu_s"]),
                "cpu_hours_cap": settings.max_cpu_hours,
                "queued_jobs": out["jobs"], "queued_jobs_cap": settings.max_queued_jobs,
                "fits_now": fits,
                "max_events_that_fit": self.estimator.max_events(
                    request, rates, min(headroom_s, cap_s), headroom_jobs),
            },
            "notes": notes,
        }
        if reasons:
            result["caps"]["why_not"] = reasons
        if for_submit:
            return result, {"request": request, "simulator": simulator, "run": run,
                            "plan": plan, "rates": rates, "coverage": coverage,
                            "segments": segments, "fits": fits, "reasons": reasons,
                            "outside": outside}
        return result

    # ------------------------------------------------------------------
    # Submitting

    def _disk_problems(self):
        settings = self.settings
        problems = []
        try:
            free = shutil.disk_usage(settings.data_dir).free / 1e9
            if free < settings.min_free_gb:
                problems.append("the file system of the agent's data folder has %.0f GB free, "
                                "less than agent.min_free_gb, %g" % (free, settings.min_free_gb))
        except OSError:
            pass
        when, size = self._size
        if size is None or time.time() - when > 600:
            size = 0
            for root, _, files in os.walk(settings.data_dir):
                for name in files:
                    try:
                        size += os.lstat(os.path.join(root, name)).st_size
                    except OSError:
                        pass
            self._size = (time.time(), size)
        if size / 1e9 > settings.max_data_gb:
            problems.append("the agent's data folder holds %.0f GB, over agent.max_data_gb, %g; "
                            "cancel or wait for runs to expire" % (size / 1e9,
                                                                   settings.max_data_gb))
        return problems

    def submit(self, raw):
        estimate, context = self.estimate(raw, for_submit=True)
        run = context["run"]
        response = {"run_id": run.id, "estimate": estimate}
        with self._lock:
            if run.id in self._pending:
                response.update(submitted=False, state=SUBMITTING,
                                note="this run is being submitted already: get_status(run_id)")
                return response
        if estimate["plan"]["jobs"] == 0:
            done = estimate["plan"]["complete"]
            response.update(submitted=False, state="done" if done else "queued",
                            note="nothing to submit: %s" % (
                                "it is all made; get_particles(run_id) has it" if done
                                else "the jobs of an earlier submission are still queued; "
                                "get_status(run_id) follows them"))
            self._write_run(run, context)
            return response
        if context["outside"] and self.settings.outside_validity == "refuse":
            response.update(submitted=False, state=REFUSED, refused=(
                "it is outside %s's validity (agent.outside_validity is refuse): %s" % (
                    context["simulator"]["name"], "; ".join(
                        sims.notes(context["request"], context["simulator"], self.settings)))))
            return response
        if not context["fits"]:
            response.update(submitted=False, state=REFUSED,
                            refused="; ".join(context["reasons"]),
                            headroom={"cpu_hours": round(max(
                                self.settings.max_cpu_hours
                                - estimate["caps"]["outstanding_cpu_hours"], 0), 3),
                                "jobs": max(self.settings.max_queued_jobs
                                            - estimate["caps"]["queued_jobs"], 0),
                                "max_events_that_fit": estimate["caps"]["max_events_that_fit"]})
            return response
        problems = self._disk_problems()
        if problems:
            response.update(submitted=False, state=REFUSED, refused="; ".join(problems))
            return response
        self._write_run(run, context)
        run.set_state(state=SUBMITTING, step="queued here", server="%s:%d" % (
            socket.gethostname(), os.getpid()), error=None, submitted_jobs=[],
            results_dir=self.settings.results_dir)
        with self._lock:
            self._pending.add(run.id)
            self._cancelled.discard(run.id)
        self._queue.put(run.id)
        self._start_worker()
        response.update(submitted=True, state=SUBMITTING,
                        note="submitting in the background (the environment's checks can take "
                             "a few minutes); get_status(run_id) says when it is queued")
        return response

    def _write_run(self, run, context):
        """The run's folder, request.json and configuration, if they aren't
        there; and this launch folder among those that asked for it."""
        os.makedirs(run.data_dir, exist_ok=True)
        if run.exists:
            record = run.record
            if self.settings.results_dir not in record.get("results_dirs", []):
                record["results_dirs"] = record.get("results_dirs", []) + [
                    self.settings.results_dir]
                _write_json(run.request_path, record)
        else:
            with open(run.config_path, "w") as stream:
                stream.write("# The configuration of the agent's run %s (fasinate_mcp), after "
                             "the others\n" % run.id)
                yaml.safe_dump(self._configuration(context["request"], run.data_dir,
                                                   context["segments"]), stream, sort_keys=False)
            _write_json(run.request_path, {
                "run_id": run.id, "request": context["request"],
                "segments": context["segments"], "created": _now(),
                "results_dirs": [self.settings.results_dir],
                "software": gun.software(self.settings, context["simulator"])})

    def _start_worker(self):
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._work, name="fasinate-submit",
                                                daemon=True)
                self._worker.start()

    def _work(self):
        while True:
            run_id = self._queue.get()
            run = Run(self.settings, run_id)
            try:
                self._submit_run(run)
            except Exception as error:  # anything: the run says why
                run.log("failed: %s: %s" % (type(error).__name__, error))
                run.set_state(state=FAILED, error="%s: %s" % (type(error).__name__, error))
            finally:
                with self._lock:
                    self._pending.discard(run_id)

    def _environment(self, run, directory):
        """ddml-bench tasks in the environment the jobs run in; its status."""
        env = dict(os.environ)
        env["FASINATE_CONFIG"] = ":".join(self.settings.base_config_files + [run.config_path])
        command = launcher_command(["tasks", os.path.join(directory, "plan.json"),
                                    os.path.join(directory, "tasks.json")], [directory])
        run.log("in the environment: %s" % " ".join(command))
        with open(run.log_path, "a") as stream:
            try:
                return subprocess.call(command, stdout=stream, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, env=env,
                                       timeout=ENVIRONMENT_TIMEOUT_S, cwd=REPO_DIR)
            except subprocess.TimeoutExpired:
                return None

    def _submit_run(self, run):
        record = run.record
        request = record["request"]
        run.set_state(step="planning")
        plan, _ = self.plan_run(run)
        directory = os.path.join(run.slurm_dir, "pipeline_%s_%d" % (
            time.strftime("%Y%m%d_%H%M%S"), os.getpid()))
        os.makedirs(os.path.join(directory, "logs"))
        _write_json(os.path.join(directory, "plan.json"), plan)
        run.set_state(step="checking the environment the jobs run in (it builds DDML first if "
                           "it isn't there)", submission=directory)
        status = self._environment(run, directory)
        if status != 0:
            shutil.rmtree(directory, ignore_errors=True)
            raise RunError("working out the jobs in their environment %s; the end of %s:\n%s"
                           % ("timed out" if status is None else "failed (status %d)" % status,
                              run.log_path, _tail(run.log_path)))
        found = _read_json(os.path.join(directory, "tasks.json"), {})
        if found.get("problems"):
            shutil.rmtree(directory, ignore_errors=True)
            raise RunError("the environment can't run the jobs: " + "; ".join(found["problems"]))
        if run.id in self._cancelled:
            shutil.rmtree(directory, ignore_errors=True)
            run.set_state(state=CANCELLED, step=None)
            return
        job_script = write_job_script(directory, plan)
        tasks = found["tasks"]
        by_key = dict((t["key"], t) for t in tasks)
        simulator = self.simulators()[request["simulator"]]
        rates, _ = self.estimator.rates(request, simulator)
        events_of = self._events_of(plan, request)
        records_path = os.path.join(directory, RECORDS)

        run.set_state(step="waiting for the lock: %s" % self.settings.lock_dir)
        with slurm.SubmitLock(self.settings.lock_dir):
            active = slurm.agent_jobs(self.settings)
            if active is None:
                raise RunError("squeue can't say what the agent has queued, so nothing was "
                               "submitted")
            earlier = run.jobs()
            queued = dict((t["key"], earlier[t["key"]][0]) for t in tasks
                          if t["status"] == TODO and t["key"] in earlier
                          and earlier[t["key"]][0] in active)
            to_submit = [t for t in tasks if t["status"] == TODO and not t.get("fetch")
                         and t["key"] not in queued]
            if not to_submit:
                shutil.rmtree(directory, ignore_errors=True)
                run.set_state(state=SUBMITTED, step=None, note="nothing new to submit")
                return
            costed = dict((c["key"], c) for c in self._cost(to_submit, rates, events_of))
            out = slurm.outstanding(self.settings, self.index, active)
            cpu = sum(c["seconds"] for c in costed.values())
            cap_s = self.settings.max_cpu_hours * 3600
            if cpu > cap_s or out["cpu_s"] + cpu > cap_s \
                    or out["jobs"] + len(costed) > self.settings.max_queued_jobs:
                shutil.rmtree(directory, ignore_errors=True)
                run.set_state(state=REFUSED, step=None, error=(
                    "by the time it was submitted, the caps no longer held: %.1f CPU hours and "
                    "%d jobs, with %.1f and %d of the agent's queued (caps %g and %d)"
                    % (cpu / 3600, len(costed), out["cpu_s"] / 3600, out["jobs"],
                       self.settings.max_cpu_hours, self.settings.max_queued_jobs)))
                return
            chains = {}
            for item in costed.values():
                chains[item["input"]] = chains.get(item["input"], 0.0) + item["seconds"]
            assigned, _ = slurm.assign_lanes(chains, out["lanes"])
            ids = dict(queued)
            submitted = []
            run.set_state(step="submitting %d jobs" % len(to_submit))
            try:
                for number, task in enumerate(to_submit, 1):
                    if run.id in self._cancelled:
                        break
                    item = costed[task["key"]]
                    lane = assigned[item["input"]]
                    stage_limit = slurm_seconds(plan["slurm"]["stages"][task["stage"]].get("time"))
                    # (The high end of the band, where that is more: for an
                    # estimate marked unknown, four times it)
                    text, seconds = time_limit(max(item["seconds"], item["high"]
                                                   / self.settings.margin),
                                               self.settings, stage_limit)
                    log = os.path.join(directory, "logs", log_name(number, task))
                    after = [ids[key] for key in task["after"] if not by_key[key].get("fetch")]
                    command = self._sbatch(plan, task, after, log, job_script, lane, run.id,
                                           text)
                    job = slurm.submit(command)
                    new = not os.path.exists(records_path)
                    with open(records_path, "a") as stream:
                        if new:
                            stream.write(RECORDS_HEADER)
                        stream.write("%s\t%s\t%s\t%s\n" % (job, task["stage"], task["key"], log))
                    low, high = gun.energy_bounds(request)
                    self.index.add([{
                        "job": job, "run_id": run.id, "lane": lane, "stage": task["stage"],
                        "kind": item["kind"], "key": task["key"], "events": item["events"],
                        "estimate_s": round(item["seconds"], 1), "time_limit_s": seconds,
                        "simulator": request["simulator"], "pid": request["pid"],
                        "energy": (low + high) / 2,
                        "fixed_s": self.settings.fixed_s[item["kind"]], "log": log,
                        "submitted": _now(), "server": self.server}])
                    ids[task["key"]] = job
                    submitted.append(job)
                    run.log("submitted %s: %s, lane %d, %s, after %s"
                            % (job, task["stage"], lane, text, ",".join(after) or "nothing"))
            except slurm.SlurmError as error:
                run.set_state(state=FAILED, step=None, submitted_jobs=submitted,
                              error="%s; the %d job(s) submitted before it are queued, so "
                                    "submitting the same request again waits for them"
                                    % (error, len(submitted)))
                return
        if run.id in self._cancelled:
            self.cancel(run.id)
            return
        run.set_state(state=SUBMITTED, step=None, submitted_jobs=submitted,
                      submitted_at=_now(), error=None)

    def _sbatch(self, plan, task, after, log, job_script, lane, run_id, time_text):
        """The slurm executor's sbatch command of the task, as an agent's job:
        named after its lane (singleton), nice, commented, with its time."""
        command = sbatch_command(plan, task, [], log, job_script, [])
        head, tail = command[:-2], command[-2:]
        head = [arg for arg in head if not arg.startswith(("--job-name=", "--time="))]
        dependency = "singleton" + ("" if not after else ",afterok:" + ":".join(after))
        head += ["--job-name=" + self.settings.lane_name(lane), "--time=" + time_text,
                 "--nice=%d" % self.settings.nice, "--comment=%s:%s" % (run_id, task["stage"]),
                 "--dependency=" + dependency, "--kill-on-invalid-dep=yes"]
        return head + tail

    # ------------------------------------------------------------------
    # Status

    def _run(self, run_id):
        if not gun.is_run_id(run_id):
            raise RunError("%r isn't a run_id (16 hex digits, from submit_gun)" % (run_id,))
        run = Run(self.settings, run_id)
        if not run.exists:
            raise RunError("there's no run %s; list_runs() has the agent's runs" % run_id)
        return run

    def _job_log(self, log):
        """What a job's slurm log says: {started, status, elapsed_s}; status
        and elapsed_s only if job.sh got to its last line (a job slurm killed,
        at its time limit, for its memory, or with its node, never does)."""
        started = finished = status = None
        try:
            with open(log, errors="replace") as stream:
                for line in stream:
                    ended = _ENDED.match(line)
                    if ended:
                        finished, status = _stamp(ended.group(2)), int(ended.group(3))
                        continue
                    begun = _STARTED.match(line)
                    if begun and started is None:
                        started = _stamp(begun.group(2))
        except (OSError, TypeError):
            pass
        elapsed = (finished - started).total_seconds() if started and finished else None
        return {"started": started is not None, "status": status, "elapsed_s": elapsed}

    def _accounted(self, entries, active):
        """The jobs' records (the agent's index), each finished one with what
        slurm's accounting says of it ("final"), asked of sacct once per job
        and kept in the index."""
        records = dict((entry["job"], entry) for entry in entries)
        unknown = [job for job, entry in records.items() if "final" not in entry
                   and not (active and job in active)]
        if unknown:
            found = slurm.accounting(unknown) or {}
            kept = []
            for job in unknown:
                final = found.get(job)
                if final and final.get("state") in slurm.FINISHED_STATES:
                    records[job] = dict(records[job], final=final)
                    kept.append(records[job])
            if kept:
                self.index.add(kept)
        return records

    def _diagnose(self, job, log, entry, task):
        """Why a job ended without its task done: its cause, in a word, and
        what slurm and the logs say."""
        final = (entry or {}).get("final") or {}
        state = final.get("state")
        said = self._job_log(log)
        started = said["started"] or bool(final.get("elapsed_s")) or bool(final.get("node"))
        if state in ("TIMEOUT", "DEADLINE"):
            cause = "time_limit"
        elif state == "OUT_OF_MEMORY":
            cause = "memory"
        elif state in ("NODE_FAIL", "BOOT_FAIL"):
            cause = "node_failure"
        elif state == "PREEMPTED":
            cause = "preempted"
        elif state == "CANCELLED":
            cause = "cancelled" if started else "not_run"
        elif state == "FAILED" or (said["status"] not in (None, 0)):
            cause = "crashed"
        elif state == "COMPLETED" or said["status"] == 0:
            cause = "no_output"
        elif not started:
            cause = "not_run"
        else:
            cause = "killed"
        found = {"stage": task["stage"], "task": task["name"], "job": job, "cause": cause,
                 "what": CAUSES[cause], "slurm_state": state,
                 "exit_code": final.get("exit_code", said["status"]),
                 "signal": final.get("signal"), "cancelled_by": final.get("cancelled_by"),
                 "elapsed_s": final.get("elapsed_s", said["elapsed_s"]),
                 "time_limit_s": final.get("time_limit_s") or (entry or {}).get("time_limit_s"),
                 "estimate_s": (entry or {}).get("estimate_s"),
                 "max_rss_mb": final.get("max_rss_mb"), "node": final.get("node")}
        if cause != "not_run":
            own = task["params"].get("log") or (task["params"]["base"] + ".log"
                                                if task["params"].get("base") else None)
            found.update(log=log, log_tail=_clean(_tail(log, 15)))
            if own and os.path.isfile(own):
                found.update(task_log=own, task_log_tail=_clean(_tail(own, 25)))
        return dict((k, v) for k, v in found.items() if v not in (None, ""))

    def _spend(self, records, active):
        """CPU hours of the jobs: spent (finished), running (so far), and
        remaining (by the estimates), and how many finished ones nothing says
        the time of. Each job is one core, so its CPU time is its wall time."""
        spent = running = remaining = 0.0
        unaccounted = 0
        for job, entry in records.items():
            estimate = float(entry.get("estimate_s", slurm.UNKNOWN_JOB_S))
            if active and job in active:
                if active[job]["state"] == "RUNNING":
                    running += active[job]["elapsed_s"]
                    remaining += max(estimate - active[job]["elapsed_s"], 0.0)
                else:
                    remaining += estimate
                continue
            elapsed = (entry.get("final") or {}).get("elapsed_s")
            if elapsed is None:
                said = self._job_log(entry.get("log"))
                elapsed = said["elapsed_s"] if said["started"] else 0.0
            if elapsed is None:
                unaccounted += 1
            else:
                spent += elapsed
        found = {"spent": _hours(spent), "running": _hours(running),
                 "remaining": _hours(remaining)}
        if unaccounted:
            found["unaccounted_jobs"] = unaccounted
        return found

    def status(self, run_id, record_actuals=True):
        run = self._run(run_id)
        state = run.state
        record = run.record
        result = {"run_id": run.id, "request": record.get("request"),
                  "submitted": state.get("submitted_at"), "error": state.get("error")}
        if state.get("state") == SUBMITTING:
            result.update(state=SUBMITTING, step=state.get("step"),
                          next_check_after_s=120)
            return result
        # (The queue first: a job that finishes after it is read is done by
        # the time the files are)
        active = slurm.agent_jobs(self.settings)
        plan, graph = self.plan_run(run)
        tasks = [t for t in graph.list if t["status"] in (DONE, TODO, "unneeded")]
        jobs = run.jobs()
        records = self._accounted(self.index.of_run(run.id), active)
        stages = {}
        running_left, pending, failures, not_run, actuals = [], [], [], 0, []
        for task in tasks:
            counts = stages.setdefault(task["stage"], dict(
                (key, 0) for key in ("done", "running", "pending", "failed", "not_run",
                                     "to_submit")))
            job, _, log = jobs.get(task["key"], (None, None, None))
            entry = records.get(job) if job else None
            if task["status"] != TODO:
                counts["done"] += 1
                if entry and record_actuals and not entry.get("recorded"):
                    elapsed = (entry.get("final") or {}).get("elapsed_s")
                    if elapsed is None:
                        elapsed = self._job_log(log)["elapsed_s"]
                    if elapsed is not None:
                        actuals.append(dict(entry, elapsed_s=elapsed, recorded=_now()))
                continue
            if job is None:
                counts["to_submit"] += 1
                continue
            if active is not None and job in active:
                info = active[job]
                estimate = float(entry.get("estimate_s", slurm.UNKNOWN_JOB_S)) if entry \
                    else slurm.UNKNOWN_JOB_S
                if info["state"] == "RUNNING":
                    counts["running"] += 1
                    running_left.append(max(estimate - info["elapsed_s"], 0.0))
                else:
                    counts["pending"] += 1
                    pending.append((job, task, estimate, info))
                continue
            found = self._diagnose(job, log, entry, task)
            if found["cause"] == "not_run":
                counts["not_run"] += 1
                not_run += 1
            else:
                counts["failed"] += 1
                failures.append(found)
        if actuals:
            self._record(run, actuals)
        extracts = [t for t in graph.list if t["stage"] == "extract"
                    and t["status"] in (DONE, TODO)]
        done = bool(extracts) and all(t["status"] == DONE for t in extracts)
        busy = sum(c["running"] + c["pending"] for c in stages.values())
        if done:
            overall = "done"
        elif busy:
            overall = "running" if any(c["running"] for c in stages.values()) else "queued"
        elif state.get("state") in (REFUSED, CANCELLED, INTERRUPTED, FAILED):
            overall = state["state"]
        elif failures or not_run:
            overall = FAILED
        elif any(c["to_submit"] for c in stages.values()):
            overall = "not submitted"
        else:
            overall = state.get("state") or "not submitted"
        spend = self._spend(records, active)
        result.update(state=overall,
                      stages=dict((stage, dict((k, v) for k, v in counts.items() if v))
                                  for stage, counts in stages.items()),
                      cpu_hours=spend, remaining_cpu_hours=spend["remaining"])
        if failures:
            result["failures"] = failures[:MAX_FAILURES]
            if not result["error"]:
                first = failures[0]
                result["error"] = "%s job %s (%s): %s" % (first["stage"], first["job"],
                                                         first["task"], first["what"])
        if not done and not busy and overall not in (REFUSED,):
            left = dict((stage, c["failed"] + c["not_run"] + c["to_submit"])
                        for stage, c in stages.items()
                        if c["failed"] + c["not_run"] + c["to_submit"])
            if left:
                result["resume"] = {
                    "to_run": left,
                    "how": "what is made stays: retry_run(run_id) (or submit_gun with the same "
                           "request) submits only what is left"}
        if pending:
            result["queue"] = self._queue_position(plan, pending)
        if busy:
            soonest = min(running_left) if running_left else None
            queue = result.get("queue") or {}
            if soonest is None and queue.get("expected_start_in_s") is not None:
                soonest = queue["expected_start_in_s"] + min(e for _, _, e, _ in pending)
            wait = int(min(max(1800 if soonest is None else soonest, 120), 3600))
            result["next_check_after_s"] = wait
            result["next_check_after"] = (datetime.datetime.now() + datetime.timedelta(
                seconds=wait)).replace(microsecond=0).isoformat()
        if done:
            result["note"] = "done: get_particles(run_id) copies the particles into /work"
        elif state.get("state") == CANCELLED and not busy:
            result["note"] = "cancelled"
        return result

    def _queue_position(self, plan, pending):
        """Where the run's pending jobs are in the queue: when slurm expects
        the first to start (squeue --start), and how many jobs of its
        partition it ranks above it; neither is reliable, both are rough."""
        starts = slurm.expected_starts([job for job, _, _, _ in pending])
        found = {"pending_jobs": len(pending), "reliable": False}
        waiting = [(job, task) for job, task, _, info in pending
                   if info.get("reason") != "Dependency"]
        if starts:
            job = min(starts, key=starts.get)
            found["expected_start_in_s"] = int(starts[job])
            found["expected_start"] = (datetime.datetime.now() + datetime.timedelta(
                seconds=starts[job])).replace(microsecond=0).isoformat()
        if waiting:
            job, task = waiting[0]
            partition = plan["slurm"]["stages"][task["stage"]].get("partition")
            ahead = slurm.jobs_ahead(job, partition)
            if ahead is not None:
                found["jobs_ahead_in_partition"] = ahead
                found["partition"] = partition
        return found

    def _record(self, run, actuals):
        """Record the finished jobs' times (actuals.jsonl), once each."""
        self.estimator.actuals.record([dict((k, v) for k, v in entry.items()
                                            if k not in ("recorded", "final"))
                                       for entry in actuals])
        self.index.add(actuals)

    # ------------------------------------------------------------------
    # The particles

    def particles(self, run_id, limit=0, offset=0):
        import numpy as np
        run = self._run(run_id)
        if not isinstance(limit, int) or not isinstance(offset, int) or limit < 0 or offset < 0:
            raise RunError("limit and offset should be whole numbers, at least 0")
        plan, graph = self.plan_run(run)
        extracts = [t for t in graph.list if t["stage"] == "extract"
                    and t["status"] in (DONE, TODO)]
        if not extracts or any(t["status"] != DONE for t in extracts):
            status = self.status(run_id)
            raise RunError("run %s isn't done (%s): get_status(run_id) follows it"
                           % (run_id, status["state"]))
        parts = [t["output"] for t in sorted(extracts, key=lambda t: t["input_file"])]
        record = run.record
        stale = not os.path.isfile(run.particles_path) or any(
            os.path.getmtime(p) > os.path.getmtime(run.particles_path) for p in parts)
        if stale:
            self._merge(run, record, parts)
        # The copies in the launch folder, which the agent can change: written
        # without following anything it may have put there (results.py)
        parts, box_dir = self.settings.results_of(run.id)
        request = json.dumps({"run_id": run.id, "request": record["request"],
                              "software": record.get("software")}, indent=1, sort_keys=True,
                             default=str) + "\n"
        try:
            with results.Folder(self.settings.launch_dir, parts) as folder:
                if not folder.current("particles.npz", run.particles_path):
                    folder.write("particles.npz", source=run.particles_path)
                folder.write("request.json", data=request.encode())
        except results.ResultsError as error:
            raise RunError(str(error))
        except OSError as error:
            raise RunError("copying the particles into %s failed: %s"
                           % (os.path.join(self.settings.launch_dir, *parts), error))
        with np.load(run.particles_path, allow_pickle=False) as data:
            result = {"run_id": run.id, "path": box_dir + "/particles.npz",
                      "request_path": box_dir + "/request.json",
                      "schema": [{"key": k, "shape": s, "what": w} for k, s, w in SCHEMA],
                      "load": "np.load(path, allow_pickle=False)",
                      "summary": _summary(data)}
            if limit:
                result["rows"] = _rows(data, offset, min(limit, MAX_ROWS))
        return result

    def _merge(self, run, record, parts):
        """The run's particles.npz: its segments' files, in order."""
        import numpy as np
        arrays, metadata = {}, []
        offset = 0  # the particles of the segments so far
        events = 0  # and their events
        for path in parts:
            with np.load(path, allow_pickle=False) as data:
                info = json.loads(str(data["metadata"]))
                metadata.append(info)
                for key in data.files:
                    if key == "metadata":
                        continue
                    values = data[key]
                    if key == "event_offsets":
                        values = values[:-1] + offset
                        offset += int(data[key][-1])
                    elif key == "event_number" and "EventHeader.eventNumber" in (
                            info.get("missing_members") or []):
                        # (Numbered in the segment's file, so after those before it)
                        values = values + events
                    arrays.setdefault(key, []).append(values)
                events += len(data["true_pdg"])
        merged = dict((key, np.concatenate(values)) for key, values in arrays.items())
        merged["event_offsets"] = np.concatenate([merged["event_offsets"],
                                                  [offset]]).astype(np.int64)
        first = metadata[0] if metadata else {}
        request = record["request"]
        _, coverage = self.estimator.rates(request, self.simulators()[request["simulator"]])
        info = {
            "schema_version": first.get("schema_version"),
            "run_id": run.id, "request": request,
            "simulator": first.get("simulator"),
            "seeds": {"gun": request["seed"], "ddsim": gun.simulation_seed(request)},
            "segments": [dict((k, m.get(k)) for k in ("input", "reconstruction",
                                                       "missing_members")) for m in metadata],
            "key4hep_release": first.get("key4hep_release"),
            "ddml_commit": first.get("ddml_commit"),
            "trigger_coverage": coverage,
            "software": record.get("software"),
            "made": _now(),
        }
        partial = run.particles_path + ".partial.npz"
        with open(partial, "wb") as stream:
            np.savez_compressed(stream, metadata=np.array(json.dumps(info, default=str)),
                                **merged)
        os.replace(partial, run.particles_path)

    # ------------------------------------------------------------------
    # Listing and cancelling

    def list(self, state=None, scope="project"):
        if scope not in ("project", "all"):
            raise RunError("scope is project (the runs asked for from this folder) or all")
        active = slurm.agent_jobs(self.settings) or {}
        entries = self.index.entries()
        runs = []
        for name in sorted(os.listdir(self.settings.runs_dir)):
            if not gun.is_run_id(name):
                continue
            run = Run(self.settings, name)
            record = run.record
            if not record:
                continue
            if scope == "project" and self.settings.results_dir not in record.get(
                    "results_dirs", []):
                continue
            runs.append((run, record))
        listed = set(run.id for run, _ in runs)
        # What slurm's accounting says of their finished jobs, asked once
        records = self._accounted([e for e in entries if e.get("run_id") in listed
                                   or e.get("server") == self.server], active)
        jobs_of = {}
        for job, entry in records.items():
            jobs_of.setdefault(entry["run_id"], {})[job] = entry
        found = []
        totals = {"spent": 0.0, "running": 0.0, "remaining": 0.0}
        for run, record in runs:
            mine = jobs_of.get(run.id, {})
            states = [active[job]["state"] for job in mine if job in active]
            saved = run.state.get("state")
            if states:
                overall = "running" if "RUNNING" in states else "queued"
            elif saved == SUBMITTING:
                overall = SUBMITTING
            elif os.path.isfile(run.particles_path) or self._all_extracted(run):
                overall = "done"
            elif saved in (REFUSED, CANCELLED, INTERRUPTED, FAILED):
                overall = saved
            elif saved == SUBMITTED:
                overall = FAILED
            else:
                overall = "not submitted"
            if state and overall != state:
                continue
            spend = self._spend(mine, active)
            for key in totals:
                totals[key] += spend[key]
            found.append({"run_id": run.id, "state": overall, "request": record.get("request"),
                          "cpu_hours": spend, "created": record.get("created"),
                          "updated": run.state.get("updated")})
        session = self._spend(dict((job, entry) for job, entry in records.items()
                                   if entry.get("server") == self.server), active)
        return {"runs": found, "scope": scope,
                "cpu_hours": dict((key, round(value, 3)) for key, value in totals.items()),
                "this_session_cpu_hours": session,
                "note": "cpu_hours: spent by the runs' finished jobs, running so far, and "
                        "remaining by the estimates of their queued ones; the session's are "
                        "those of the jobs this server submitted"}

    @staticmethod
    def _all_extracted(run):
        """Whether the latest submission's extract tasks all have their files."""
        for folder in reversed(run.submissions()):
            found = _read_json(os.path.join(folder, "tasks.json"))
            if found:
                outputs = [t["output"] for t in found["tasks"] if t["stage"] == "extract"
                           and t["status"] in (DONE, TODO)]
                return bool(outputs) and all(os.path.isfile(p) for p in outputs)
        return False

    def cancel(self, run_id):
        """scancel the run's own jobs that are still queued or running: those
        in its jobs.tsv, named as the agent's, with its run_id as comment."""
        run = self._run(run_id)
        with self._lock:
            if run.id in self._pending:
                self._cancelled.add(run.id)
        active = slurm.agent_jobs(self.settings)
        if active is None:
            raise RunError("squeue can't say which of the run's jobs are queued, so none was "
                           "cancelled")
        mine = set(job for job, _, _ in run.jobs().values())
        to_cancel = sorted((job for job in mine if job in active
                            and active[job]["name"].startswith(self.settings.job_prefix)
                            and active[job]["comment"].split(":")[0] == run.id),
                           key=lambda j: (len(j), j))
        try:
            slurm.cancel(to_cancel)
        except slurm.SlurmError as error:
            raise RunError(str(error))
        run.set_state(state=CANCELLED, step=None)
        return {"run_id": run.id, "cancelled_jobs": to_cancel,
                "note": "cancelled %d job(s)%s" % (
                    len(to_cancel), "; its submission was stopped too"
                    if run.id in self._cancelled else "")}

    def retry(self, run_id):
        """Submit what of a run is left (its request again): what it made
        stays, and the jobs still queued are waited for."""
        run = self._run(run_id)
        request = dict(run.record["request"])
        _, _, again, _, _, _ = self._prepare(request)
        if again.id != run.id:
            raise RunError("the simulator or the software changed since run %s was made, so "
                           "its request is now the run %s, which starts afresh: submit_gun "
                           "with the request makes it" % (run.id, again.id))
        return self.submit(request)

    def delete(self, run_id):
        """Delete a run's data from the agent's data folder: its inputs,
        what is left of its simulations and reconstructions, its particles
        and logs. Not the copy in the launch folder, which is the agent's to
        delete from the box (the server doesn't delete there: nothing there
        can be trusted not to lead elsewhere)."""
        run = self._run(run_id)
        with self._lock:
            if run.id in self._pending:
                raise RunError("run %s is being submitted: cancel_run(run_id) first" % run.id)
        if run.state.get("state") == SUBMITTING and _alive(run.state.get("server")):
            raise RunError("run %s is being submitted by another server: cancel it there, or "
                           "wait" % run.id)
        active = slurm.agent_jobs(self.settings)
        if active is None:
            raise RunError("squeue can't say whether run %s has jobs queued, so it wasn't "
                           "deleted" % run.id)
        queued = sorted({e["job"] for e in self.index.of_run(run.id) if e["job"] in active}
                        | {job for job, _, _ in run.jobs().values() if job in active})
        if queued:
            raise RunError("run %s has %d job(s) queued or running: cancel_run(run_id) first"
                           % (run.id, len(queued)))
        record = run.record
        asked = record.get("results_dirs", [])
        if self.settings.results_dir not in asked:
            raise RunError("run %s was asked for from other projects, not this one, so it isn't "
                           "this project's to delete" % run.id)
        _, box_dir = self.settings.results_of(run.id)
        others = [folder for folder in asked if folder != self.settings.results_dir]
        if others:
            record["results_dirs"] = others
            _write_json(run.request_path, record)
            return {"run_id": run.id, "deleted": False,
                    "note": "%d other project(s) asked for this run too, so its data stays for "
                            "them; it is no longer among this project's runs (list_runs). The "
                            "copy in %s is yours to delete from the box" % (len(others),
                                                                            box_dir)}
        runs_dir = os.path.realpath(self.settings.runs_dir)
        if os.path.islink(run.dir) or os.path.dirname(os.path.realpath(run.dir)) != runs_dir:
            raise RunError("run %s's folder isn't where the agent's runs are; it wasn't deleted"
                           % run.id)
        size = 0
        for root, _, files in os.walk(run.dir):
            for name in files:
                try:
                    size += os.lstat(os.path.join(root, name)).st_size
                except OSError:
                    pass
        shutil.rmtree(run.dir)
        self._size = (0.0, None)
        return {"run_id": run.id, "deleted": True, "freed_gb": round(size / 1e9, 3),
                "note": "its data in the agent's data folder is deleted (its jobs stay in the "
                        "spend records); the copy in %s is yours to delete from the box"
                        % box_dir}

    # ------------------------------------------------------------------
    # Housekeeping

    def tidy(self):
        """Mark submissions a stopped server left as interrupted, and delete
        runs that expired (agent.results_ttl_days after they last changed,
        none of their jobs queued)."""
        active = slurm.agent_jobs(self.settings)
        busy = set()
        if active is not None:
            busy = set(e["run_id"] for e in self.index.entries() if e["job"] in active)
        for name in sorted(os.listdir(self.settings.runs_dir)):
            if not gun.is_run_id(name):
                continue
            run = Run(self.settings, name)
            state = run.state
            if state.get("state") == SUBMITTING and not _alive(state.get("server")):
                run.set_state(state=INTERRUPTED, step=None,
                              error="the server stopped while submitting it; submit_gun with "
                                    "the same request carries on")
                state = run.state
            if active is None or name in busy or self.settings.ttl_days <= 0:
                continue
            try:
                age = time.time() - os.path.getmtime(run.state_path if os.path.exists(
                    run.state_path) else run.request_path)
            except OSError:
                continue
            if age > self.settings.ttl_days * 86400 and state.get("state") != SUBMITTING:
                shutil.rmtree(run.dir, ignore_errors=True)
        tmp = os.path.join(self.settings.data_dir, "tmp")
        for name in os.listdir(tmp) if os.path.isdir(tmp) else []:
            path = os.path.join(tmp, name)
            try:
                if time.time() - os.path.getmtime(path) > 3600:
                    os.remove(path)
            except OSError:
                pass


def _alive(server):
    """Whether the server (host:pid) that a state names is still running,
    as far as this host can tell."""
    if not server or ":" not in server:
        return False
    host, pid = server.rsplit(":", 1)
    if host != socket.gethostname():
        return True
    if not pid.isdigit():
        return False
    if int(pid) == os.getpid():
        return True
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _stamp(text):
    try:
        return datetime.datetime.strptime(text.strip(), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _clean(text):
    """A log's text as it may reach the agent."""
    text = _CONTROL.sub("", text)
    return text[-MAX_TAIL:]


def _tail(path, lines=20):
    try:
        with open(path, errors="replace") as stream:
            return "\n".join(stream.read().splitlines()[-lines:])
    except OSError:
        return ""


def _float(value):
    """A float JSON can hold: None for NaN or infinity."""
    value = float(value)
    return value if math.isfinite(value) else None


def _summary(data):
    import numpy as np
    offsets = data["event_offsets"]
    counts = np.diff(offsets)
    n_events, n_particles = len(counts), int(offsets[-1]) if len(offsets) else 0
    summary = {"events": int(n_events), "particles": n_particles}
    if not n_events:
        return summary
    energy = data["pfo_energy"].astype(np.float64)
    event_of = np.repeat(np.arange(n_events), counts)
    per_event = np.bincount(event_of, weights=energy, minlength=n_events)
    true = data["true_energy"].astype(np.float64)
    ratio = per_event[true > 0] / true[true > 0]
    types, type_counts = np.unique(data["pfo_type"], return_counts=True)
    order = np.argsort(-type_counts)[:8]
    summary.update({
        "particles_per_event_mean": round(float(counts.mean()), 3),
        "events_without_particles": int((counts == 0).sum()),
        "pfo_types": dict((str(int(types[i])), int(type_counts[i])) for i in order),
        "true_pdg": sorted(set(int(p) for p in np.unique(data["true_pdg"]))),
        "true_energy_gev": {"min": _float(np.nanmin(true)), "max": _float(np.nanmax(true))},
        "reconstructed_over_true_energy": {
            "mean": _float(round(float(ratio.mean()), 4)) if len(ratio) else None,
            "std": _float(round(float(ratio.std()), 4)) if len(ratio) else None},
    })
    return summary


def _rows(data, offset, limit):
    offsets = data["event_offsets"]
    rows = []
    for event in range(offset, min(offset + limit, len(offsets) - 1)):
        start, stop = int(offsets[event]), int(offsets[event + 1])
        rows.append({
            "event": event,
            "true": {"pdg": int(data["true_pdg"][event]),
                     "energy": _float(data["true_energy"][event]),
                     "p": [_float(data[k][event]) for k in ("true_px", "true_py", "true_pz")],
                     "vertex": [_float(v) for v in data["true_vertex"][event]]},
            "particles": [{"energy": _float(data["pfo_energy"][i]),
                           "p": [_float(data[k][i]) for k in ("pfo_px", "pfo_py", "pfo_pz")],
                           "mass": _float(data["pfo_mass"][i]),
                           "type": int(data["pfo_type"][i]),
                           "charge": _float(data["pfo_charge"][i])}
                          for i in range(start, stop)]})
    return rows
