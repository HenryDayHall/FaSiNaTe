"""The agent tool's tools, as plain functions of plain values, which
the MCP server (server.py) exposes and the tests call directly.

Every tool answers well inside an MCP client's request timeout: submitting
goes on in the background, and the rest only reads files and the queue.
"""

import os
import threading

from .runs import RunError, Runs
from .settings import Settings


class ToolError(Exception):
    """What the agent did wrong, or what stops the tool, in words."""


def _tool(method):
    def call(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except RunError as error:
            raise ToolError(str(error))
    call.__name__ = method.__name__
    call.__doc__ = method.__doc__
    return call


class Service(object):
    def __init__(self, settings, tidy=True):
        self.settings = settings
        self.runs = Runs(settings)
        if tidy:
            threading.Thread(target=self._tidy, name="fasinate-tidy", daemon=True).start()

    @classmethod
    def from_options(cls, results_dir, box_path="/work", **kwargs):
        return cls(Settings(results_dir, box_path), **kwargs)

    def _tidy(self):
        try:
            self.runs.tidy()
        except Exception:  # housekeeping only
            pass

    @_tool
    def list_simulators(self):
        timing = self.runs.estimator.timing
        settings = self.settings
        return {
            "simulators": self.runs.describe_simulators(),
            "gun": {
                "allowed_pdg": settings.allowed_pdg,
                "max_energy_gev": settings.max_energy_gev,
                "max_events": settings.max_events,
                "geometry": "ILD (the detector the models were trained in); with gun_from_ip "
                            "the particle starts where its direction from the IP crosses the "
                            "plane of the top ECAL barrel stave's front face (y = 1804.7 mm), so "
                            "theta and phi are strictly between 0 and 180 degrees; without, it "
                            "starts at (0, 1804.7, -50) mm",
            },
            "caps": {"cpu_hours": settings.max_cpu_hours,
                     "queued_jobs": settings.max_queued_jobs,
                     "jobs_running_at_once": settings.lanes},
            "outside_validity": settings.outside_validity,
            "timing_table": timing.path if timing.exists else None,
            "notes": [] if timing.exists else [
                "there's no timing table (%s), so the estimates are guesses until the "
                "benchmark's timing runs, or a calibration run of the agent's" % timing.path],
        }

    @_tool
    def time_estimate_gun(self, **gun):
        return self.runs.estimate(gun)

    @_tool
    def submit_gun(self, **gun):
        return self.runs.submit(gun)

    @_tool
    def get_status(self, run_id):
        return self.runs.status(run_id)

    @_tool
    def get_particles(self, run_id, limit=0, offset=0):
        return self.runs.particles(run_id, limit, offset)

    @_tool
    def list_runs(self, state=None, scope="project"):
        return self.runs.list(state, scope)

    @_tool
    def cancel_run(self, run_id):
        return self.runs.cancel(run_id)

    @_tool
    def retry_run(self, run_id):
        return self.runs.retry(run_id)

    @_tool
    def delete_run(self, run_id):
        return self.runs.delete(run_id)


def results_dir_default():
    return os.path.join(os.getcwd(), "fasinate")
