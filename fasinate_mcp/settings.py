"""The agent tool's settings, from the agent section of the configuration
(configs/default.yaml), and where its things are.

  <agent.data_dir>/runs/<run_id>/   a run: request.json, config.yaml (the
                                    run's configuration, over the others),
                                    state.json, submit.log, and data/, its
                                    paths.data_dir (inputs, simulations,
                                    reconstructions, particles, and slurm/,
                                    the submissions, as slurm_pipeline.sh
                                    makes them)
  <agent.data_dir>/jobs.jsonl       every job the agent submitted: its run,
                                    lane, stage, task and estimate
  <agent.data_dir>/actuals.jsonl    the time each finished job took, against
                                    its estimate
  <agent.data_dir>/submit.lock/     held while a submission checks the caps
                                    and submits
  <results_dir>/<run_id>/           in the folder the box was started in: the
                                    copy of a run's particles.npz the agent
                                    reads, as <box_path>/fasinate/<run_id>/
"""

import getpass
import os

from ddml_bench.config import load_config

# The agent's jobs are named after their lane: <prefix><k>
JOB_PREFIX = "fasinate-agent-L"


class SettingsError(Exception):
    pass


def _within(path, folder):
    path, folder = os.path.realpath(path), os.path.realpath(folder)
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def _number(agent, key, kind=float, low=0, allow_none=False):
    value = agent.get(key)
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < low \
            or (kind is int and not isinstance(value, int)):
        raise SettingsError("agent.%s should be %s of at least %s, not %r"
                            % (key, "a whole number" if kind is int else "a number", low, value))
    return kind(value)


class Settings(object):
    """The agent section of the configuration, checked."""

    def __init__(self, results_dir, box_path="/work", config=None, launch_dir=None):
        self.config = config if config is not None else load_config()
        agent = self.config.get("agent")
        if not isinstance(agent, dict):
            raise SettingsError("the configuration has no agent section")
        # The configuration files the server was started with, which every
        # run's own configuration goes after
        self.base_config_files = [f for f in os.environ.get("FASINATE_CONFIG", "").split(":")
                                  if f]
        self.data_dir = agent["data_dir"]
        self.bench_data_dir = self.config["paths"]["data_dir"]
        self.results_dir = os.path.abspath(results_dir)
        self.launch_dir = os.path.abspath(launch_dir or os.path.dirname(self.results_dir))
        self.box_path = box_path.rstrip("/") or "/"
        if not _within(self.results_dir, self.launch_dir) or os.path.realpath(
                self.results_dir) == os.path.realpath(self.launch_dir):
            raise SettingsError("the results folder (%s) should be inside the folder the box "
                                "sees (%s)" % (self.results_dir, self.launch_dir))
        if not self.data_dir:
            raise SettingsError("agent.data_dir is empty")
        if _within(self.data_dir, self.launch_dir) or _within(self.launch_dir, self.data_dir):
            raise SettingsError("agent.data_dir (%s) and the folder the box sees (%s) overlap; "
                                "the agent's data and records must be where the box can't "
                                "reach them" % (self.data_dir, self.launch_dir))
        if _within(self.data_dir, self.bench_data_dir) \
                or _within(self.bench_data_dir, self.data_dir):
            raise SettingsError("agent.data_dir (%s) and paths.data_dir (%s) overlap; keep the "
                                "agent's runs beside the benchmark's data, not in it"
                                % (self.data_dir, self.bench_data_dir))
        self.max_cpu_hours = _number(agent, "max_outstanding_cpu_hours", low=0.01)
        self.max_queued_jobs = _number(agent, "max_queued_jobs", int, low=1)
        self.lanes = _number(agent, "lanes", int, low=1)
        self.nice = _number(agent, "nice", int, low=0)
        self.margin = _number(agent, "time_limit_margin", low=1)
        self.min_time_minutes = _number(agent, "min_time_minutes", low=1)
        self.segment_hours = _number(agent, "segment_hours", low=0.01)
        self.max_events = _number(agent, "max_events", int, low=1, allow_none=True)
        self.max_energy_gev = _number(agent, "max_energy_gev", low=0.001)
        self.max_data_gb = _number(agent, "max_data_gb", low=0)
        self.min_free_gb = _number(agent, "min_free_gb", low=0)
        self.ttl_days = _number(agent, "results_ttl_days", low=0)
        self.outside_validity = agent.get("outside_validity", "flag")
        if self.outside_validity not in ("flag", "refuse"):
            raise SettingsError("agent.outside_validity should be flag or refuse, not %r"
                                % (self.outside_validity,))
        allowed = agent.get("allowed_pdg") or []
        if not isinstance(allowed, list) or not all(
                isinstance(p, int) and not isinstance(p, bool) for p in allowed):
            raise SettingsError("agent.allowed_pdg should be a list of PDG codes")
        self.allowed_pdg = list(allowed)
        estimate = agent.get("estimate") or {}
        self.fixed_s = dict(estimate.get("fixed_s") or {})
        self.per_event_s = dict(estimate.get("per_event_s") or {})
        for stage in ("generate", "simulate", "reconstruct", "extract"):
            self.fixed_s.setdefault(stage, 60)
        for stage in ("generate", "extract"):
            self.per_event_s.setdefault(stage, 0.002)
        fallback = estimate.get("geant4_fallback") or [0.5, 0.08]
        if not (isinstance(fallback, list) and len(fallback) == 2
                and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                        for v in fallback)):
            raise SettingsError("agent.estimate.geant4_fallback should be [a, b], seconds per "
                                "event a + b E")
        self.geant4_fallback = [float(v) for v in fallback]
        low_cost = (self.config.get("low_cost") or {}).get("estimate") or {}
        self.stand_in_model = low_cost.get("stand_in")
        self.stand_in_simulation_s = (low_cost.get("simulation_s") or {}).get("single_photon")
        self.reconstruction_s = (low_cost.get("reconstruction_s") or {}).get("single_photon")
        self.user = os.environ.get("USER") or getpass.getuser()
        self.job_prefix = JOB_PREFIX

    # Where things are

    @property
    def runs_dir(self):
        return os.path.join(self.data_dir, "runs")

    def run_dir(self, run_id):
        return os.path.join(self.runs_dir, run_id)

    @property
    def index_path(self):
        return os.path.join(self.data_dir, "jobs.jsonl")

    @property
    def actuals_path(self):
        return os.path.join(self.data_dir, "actuals.jsonl")

    @property
    def lock_dir(self):
        return os.path.join(self.data_dir, "submit.lock")

    @property
    def timing_summary(self):
        from ddml_bench.layout import TIMING_DIR, TIMING_SUMMARY
        return os.path.join(self.bench_data_dir, TIMING_DIR, TIMING_SUMMARY)

    def results_of(self, run_id):
        """The folders from the launch folder to a run's copy there, and how
        the box sees that copy's folder."""
        relative = os.path.relpath(os.path.join(self.results_dir, run_id), self.launch_dir)
        return (relative.split(os.sep),
                self.box_path.rstrip("/") + "/" + relative.replace(os.sep, "/"))

    def lane_name(self, lane):
        return "%s%d" % (self.job_prefix, lane)
