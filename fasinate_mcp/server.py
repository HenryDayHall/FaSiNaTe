"""The MCP server: the tools of service.py over MCP's streamable HTTP, on a
unix socket, for an agent's box to reach through opencode-c's Caddy
(docs/agent.md).

  scripts/fasinate-mcp --socket PATH [--results-dir DIR] [--box-path /work]

--results-dir is the launch folder's fasinate/, where each run's particles
are copied for the agent, and --box-path how the box sees the launch folder,
for the paths the tools return. The configuration is FaSiNaTe's, as every
script reads it (configs/local.yaml, $FASINATE_CONFIG): its agent section has
the caps and where the agent's runs go.

This module needs the mcp package (2.x), which needs Python 3.10 or newer:
fasinate_mcp/pyproject.toml is its environment, which scripts/fasinate-mcp
makes with uv.
"""

import argparse
import logging
import os
import socket
import stat
import sys
import time
from typing import Annotated, Any, List, Literal, Optional

from pydantic import Field

from . import __version__
from .service import Service, ToolError as ServiceError
from .settings import Settings, SettingsError

INSTRUCTIONS = """\
FaSiNaTe runs particle guns through ILD's full simulation (Geant4, or a
generative fast-simulation model through DDML) and ILD's standard
reconstruction, as slurm jobs on the cluster, and gives back the reconstructed
particles (PandoraPFOs) with each event's true particle, as an .npz file in
/work that numpy reads.

Most runs take hours, so nothing blocks. The workflow:
  1. list_simulators(): the simulators, what each covers, the gun's limits and
     the caps.
  2. time_estimate_gun(...): what a request costs (CPU hours, wall hours, how
     sure), spending nothing; per_event_s and fixed_per_job_s let you scale
     n_events, and caps.max_events_that_fit is the most that fits now.
  3. submit_gun(...) with the same options: a run_id at once. An identical
     request (same seed) is the same run, and finds what it made before.
  4. get_status(run_id), no sooner than next_check_after: don't poll. It
     gives the CPU hours spent, slurm's guess of when queued jobs start, and
     for a failed job why (failures: time_limit, memory, crashed, ...) with
     the end of its logs.
  5. get_particles(run_id) when done: the path of particles.npz in /work, its
     schema and a summary; np.load(path, allow_pickle=False).
A failed or cancelled run resumes with retry_run(run_id): only what is
missing runs again. list_runs() finds runs of earlier sessions and the CPU
hours spent; cancel_run(run_id) stops one; delete_run(run_id) deletes a run's
files on the cluster when nothing needs it any more. The estimate says
whether a request is inside what the simulator is valid for (validity).
The agent's jobs together may not exceed the caps (CPU hours and jobs queued,
by the estimate); a request that would is refused, with the headroom left.
"""

log = logging.getLogger("fasinate_mcp")

# The gun's options, as the tools take them
Pid = Annotated[int, Field(description="PDG code of the particle: 22 photon, 11 electron, -11 "
                                       "positron, 13 muon, 211 pi+, -211 pi-, 2112 neutron, "
                                       "... (list_simulators() has those allowed)")]
NEvents = Annotated[int, Field(ge=1, description="events to generate, simulate and "
                                                 "reconstruct; time_estimate_gun says what "
                                                 "they cost")]
Energy = Annotated[Optional[float], Field(
    gt=0, description="a fixed energy, GeV; or give energy_range")]
EnergyRange = Annotated[Optional[List[float]], Field(
    min_length=2, max_length=2, description="[min, max] GeV: each event's energy uniform in it")]
Theta = Annotated[Optional[float], Field(description="the polar angle, degrees from the beam "
                                                     "axis (global ILD frame); default 90")]
ThetaRange = Annotated[Optional[List[float]], Field(
    min_length=2, max_length=2, description="[min, max] degrees, spread by distribution")]
Phi = Annotated[Optional[float], Field(description="the azimuth, degrees (global ILD frame; 90 "
                                                   "points up, at the top barrel stave); "
                                                   "default 90")]
PhiRange = Annotated[Optional[List[float]], Field(
    min_length=2, max_length=2, description="[min, max] degrees, spread by distribution")]
Distribution = Annotated[Literal["spherical", "angular", "surface"], Field(
    description="how the directions spread within the ranges: spherical (uniform in solid "
                "angle), angular (uniform in theta and phi), surface (start points uniform over "
                "the stave's face; needs gun_from_ip)")]
FromIp = Annotated[bool, Field(description="true: the particle flies from the IP and starts "
                                           "where that line crosses the face of the top ECAL "
                                           "barrel stave (y = 1804.7 mm), so theta and phi must "
                                           "be strictly between 0 and 180; false: it starts "
                                           "at (0, 1804.7, -50) mm")]
Seed = Annotated[int, Field(ge=0, le=999998, description="the gun's seed (ddsim's is seed + "
                                                         "1); the same request and seed is the "
                                                         "same run")]
Simulator = Annotated[str, Field(description="geant4, or a model from list_simulators()")]
EventsPerJob = Annotated[Optional[int], Field(
    ge=1, description="events in each simulation job; by default a job is sized to the "
                      "segment hours (time_estimate_gun's recommended_events_per_job). "
                      "Smaller jobs fail less and resume finer, more of them queue longer. "
                      "Part of the request: a different value is a different run")]
RunId = Annotated[str, Field(description="the run_id submit_gun gave")]

GUN_OPTIONS = """
The options are those of ILD_Particle_Gun.py: pid; energy or energy_range
(GeV); theta or theta_range, phi or phi_range (degrees, global ILD frame);
distribution; gun_from_ip; n_events; seed; simulator. events_per_job sizes the jobs."""


def _call(method, **kwargs):
    from mcp.server.mcpserver.exceptions import ToolError
    try:
        return method(**kwargs)
    except ServiceError as error:
        raise ToolError(str(error))


def build(service):
    """The MCP server of the service's tools."""
    from mcp.server.mcpserver import MCPServer
    from mcp_types import ToolAnnotations

    server = MCPServer("fasinate", title="FaSiNaTe particle guns", instructions=INSTRUCTIONS,
                       version=__version__)
    settings = service.settings
    caps = ("The caps: the agent's queued and running jobs, with a new request's, at most "
            "%g CPU hours by the estimate and %d jobs; at most %d of them run at once."
            % (settings.max_cpu_hours, settings.max_queued_jobs, settings.lanes))
    reading = ToolAnnotations(read_only_hint=True, open_world_hint=False)

    @server.tool(annotations=reading)
    def list_simulators() -> dict[str, Any]:
        """The simulators a gun can be simulated with: geant4 (everything), and
        each generative model, with what it was trained on (fixed_at_training:
        particle and detector), its context training ranges, and its trigger
        (DDML gives a model only showers of its particles above its energy, in
        its calorimeter regions; Geant4 simulates the rest of each event, e.g.
        CaloClouds3's preset leaves photons below 10 GeV to Geant4). Also the
        particles and energies a gun may have, the caps, and the energies the
        timing table timed each simulator at."""
        return _call(service.list_simulators)

    @server.tool(annotations=reading)
    def time_estimate_gun(pid: Pid, n_events: NEvents, energy: Energy = None,
                          energy_range: EnergyRange = None, theta: Theta = None,
                          theta_range: ThetaRange = None, phi: Phi = None,
                          phi_range: PhiRange = None, distribution: Distribution = "spherical",
                          gun_from_ip: FromIp = True, seed: Seed = 0,
                          simulator: Simulator = "geant4",
                          events_per_job: EventsPerJob = None) -> dict[str, Any]:
        """What submit_gun with exactly these options would cost, spending
        nothing: the plan (segments, jobs, what is made already), cpu_hours
        (total, low, high), wall_hours (compute through the agent's lanes,
        lane_wait behind the agent's queued jobs, slurm's queue_estimate,
        which is unreliable), confidence (measured, calibrated, interpolated,
        extrapolated, unknown), model_coverage (the share of events a model is
        given; Geant4 costs the rest), and caps (what is queued, whether it fits
        now, max_events_that_fit). per_event_s and fixed_per_job_s scale with
        n_events: CPU seconds ~ jobs x fixed + n_events x per event, per stage.
        validity says whether the request is inside what the simulator is
        valid for (a model's training ranges and trigger); outside lists what
        isn't, and if_outside what submit_gun does then (flag: runs, noted;
        refuse: refused). recommended_events_per_job and longest_job_hours
        size the jobs.
        As a guide, a 100 GeV photon takes Geant4 seconds and a model a tenth of
        a second, and reconstruction a fraction of a second, per event. With
        confidence unknown (e.g. hadrons, never timed), submit a calibration run
        of ~20 events first; later estimates of the same request use its times.
        """ + caps + GUN_OPTIONS
        return _call(service.time_estimate_gun, pid=pid, n_events=n_events, energy=energy,
                     energy_range=energy_range, theta=theta, theta_range=theta_range, phi=phi,
                     phi_range=phi_range, distribution=distribution, gun_from_ip=gun_from_ip,
                     seed=seed, simulator=simulator, events_per_job=events_per_job)

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False,
                                             idempotent_hint=True, open_world_hint=False))
    def submit_gun(pid: Pid, n_events: NEvents, energy: Energy = None,
                   energy_range: EnergyRange = None, theta: Theta = None,
                   theta_range: ThetaRange = None, phi: Phi = None, phi_range: PhiRange = None,
                   distribution: Distribution = "spherical", gun_from_ip: FromIp = True,
                   seed: Seed = 0, simulator: Simulator = "geant4",
                   events_per_job: EventsPerJob = None) -> dict[str, Any]:
        """Generate, simulate and reconstruct a particle gun as slurm jobs, and
        extract the reconstructed particles. Returns at once: run_id, the
        estimate (as time_estimate_gun), and state (submitting, in the
        background; or done, if an identical request made it all already).
        Refused (submitted: false, with why and the headroom) if it would take
        the agent's jobs over the caps; resize with max_events_that_fit. Then
        get_status(run_id) at next_check_after, and get_particles(run_id)."""
        return _call(service.submit_gun, pid=pid, n_events=n_events, energy=energy,
                     energy_range=energy_range, theta=theta, theta_range=theta_range, phi=phi,
                     phi_range=phi_range, distribution=distribution, gun_from_ip=gun_from_ip,
                     seed=seed, simulator=simulator, events_per_job=events_per_job)

    @server.tool(annotations=reading)
    def get_status(run_id: RunId) -> dict[str, Any]:
        """A run's state (submitting, queued, running, done, failed, cancelled,
        refused); each stage's tasks (done, running, pending, failed, not_run,
        to_submit); cpu_hours (spent, running, remaining by the estimate);
        queue (slurm's expected start of the first pending job, unreliable,
        and the jobs ahead of it); failures, each with its cause (time_limit,
        memory, node_failure, preempted, cancelled, crashed, no_output,
        killed; not_run: never started because a job before it failed),
        slurm's state, exit code, time used and limit, peak memory, and the
        end of its logs; resume, when retry_run would carry on; and
        next_check_after: when to look again. Check then, not sooner:
        nothing changes between jobs."""
        return _call(service.get_status, run_id=run_id)

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False,
                                             idempotent_hint=True, open_world_hint=False))
    def get_particles(run_id: RunId,
                      limit: Annotated[int, Field(ge=0, le=50, description="events of rows to "
                                                                           "return, 0 for none")] = 0,
                      offset: Annotated[int, Field(ge=0, description="the first event of the "
                                                                     "rows")] = 0) -> dict[str, Any]:
        """When a run is done: copies its particles to
        /work/fasinate/<run_id>/particles.npz (with request.json) and returns
        that path, the schema, a summary (events, particles, Pandora types,
        reconstructed over true energy), and with limit some events as rows.
        Flat arrays with offsets: event i's particles are
        [event_offsets[i], event_offsets[i+1]) of the pfo_* arrays; true_* are
        per event. Load with np.load(path, allow_pickle=False). Deleting the
        copy is fine: the next call copies it again."""
        return _call(service.get_particles, run_id=run_id, limit=limit, offset=offset)

    @server.tool(annotations=reading)
    def list_runs(state: Annotated[Optional[str], Field(
                      description="only runs in this state: submitting, queued, running, done, "
                                  "failed, cancelled, refused")] = None,
                  scope: Annotated[Literal["project", "all"], Field(
                      description="project: the runs asked for from this /work; all: every "
                                  "run of the agent's")] = "project") -> dict[str, Any]:
        """The agent's runs, with their requests, states and CPU hours, to
        pick up runs from earlier sessions; and the CPU hours spent in total
        and by this server since it started (this_session_cpu_hours)."""
        return _call(service.list_runs, state=state, scope=scope)

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True,
                                             idempotent_hint=True, open_world_hint=False))
    def cancel_run(run_id: RunId) -> dict[str, Any]:
        """Cancel a run's jobs still queued or running (only that run's own
        jobs). What it made so far stays; submit_gun with the same request
        carries on from there."""
        return _call(service.cancel_run, run_id=run_id)

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False,
                                             idempotent_hint=True, open_world_hint=False))
    def retry_run(run_id: RunId) -> dict[str, Any]:
        """Resume a failed or cancelled run: submits its request again, so only
        what is missing runs (the stages done stay done), within the caps.
        Returns as submit_gun. Look at get_status's failures first: a job
        that hit its time limit or ran out of memory fails again the same
        way; submit with a smaller events_per_job instead (a new run). Jobs
        still queued aren't submitted twice. Refused if the software changed
        since, so the same request is no longer the same run."""
        return _call(service.retry_run, run_id=run_id)

    @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True,
                                             idempotent_hint=True, open_world_hint=False))
    def delete_run(run_id: RunId) -> dict[str, Any]:
        """Delete a run's files on the cluster (simulated and reconstructed
        events, logs) to free the agent's disk, when nothing will need it
        again: the same request later runs it all again. Only runs asked for
        from this /work; if other projects asked for it too, it's only
        forgotten here. Refused while it has jobs queued or running
        (cancel_run first). The copy in /work is untouched: delete that
        yourself."""
        return _call(service.delete_run, run_id=run_id)

    return server


def app(service):
    """The ASGI app of the server: MCP's streamable HTTP at /mcp, stateless,
    answering JSON, for requests from the box through Caddy (Host
    127.0.0.1:8080)."""
    from mcp.server.transport_security import TransportSecuritySettings
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["127.0.0.1", "127.0.0.1:*", "localhost", "localhost:*"],
        allowed_origins=["http://127.0.0.1:*", "http://localhost:*"])
    return build(service).streamable_http_app(streamable_http_path="/mcp", json_response=True,
                                              stateless_http=True, transport_security=security,
                                              host="127.0.0.1")


def _log_to(folder):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "server_%s_%s_%d.log" % (time.strftime("%Y%m%d_%H%M%S"),
                                                         socket.gethostname().split(".")[0],
                                                         os.getpid()))
    handler = logging.FileHandler(path)
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    for name in ("fasinate_mcp", "mcp", "uvicorn", "uvicorn.error"):
        logging.getLogger(name).addHandler(handler)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="fasinate-mcp", description="FaSiNaTe's agent tool: an MCP server (streamable "
        "HTTP on a unix socket) that runs particle guns through the pipeline as slurm jobs.")
    parser.add_argument("--socket", metavar="PATH",
                        help="the unix socket to serve on (made private to the user)")
    parser.add_argument("--results-dir", default=os.path.join(os.getcwd(), "fasinate"),
                        metavar="DIR", help="where each run's particles are copied for the "
                        "agent (default: ./fasinate)")
    parser.add_argument("--box-path", default="/work", metavar="PATH",
                        help="how the box sees the folder that holds --results-dir "
                        "(default: /work)")
    parser.add_argument("--log-level", default="info",
                        choices=("debug", "info", "warning", "error"))
    parser.add_argument("--check", action="store_true",
                        help="check the settings and the plan of a small request, then exit")
    args = parser.parse_args(argv)
    if not args.socket and not args.check:
        parser.error("give --socket PATH (or --check)")
    logging.basicConfig(level=getattr(logging, args.log_level.upper()), stream=sys.stderr,
                        format="fasinate-mcp: %(levelname)s %(message)s")
    try:
        settings = Settings(args.results_dir, args.box_path)
    except SettingsError as error:
        print("fasinate-mcp: %s" % error, file=sys.stderr)
        return 1
    if args.check:
        service = Service(settings, tidy=False)
        try:
            names = [s["name"] for s in service.list_simulators()["simulators"]]
            estimate = service.time_estimate_gun(pid=22, energy=50.0, n_events=10)
        except ServiceError as error:
            print("fasinate-mcp: %s" % error, file=sys.stderr)
            return 1
        print("fasinate-mcp: simulators %s; 10 photons of 50 GeV with Geant4: %.3f CPU hours "
              "(%s); agent's data in %s" % (", ".join(names), estimate["cpu_hours"]["total"],
                                            estimate["confidence"], settings.data_dir))
        return 0

    import uvicorn
    path = _log_to(os.path.join(settings.data_dir, "logs"))
    log.info("fasinate-mcp %s for %s, the agent's data in %s, log %s", __version__,
             settings.results_dir, settings.data_dir, path)
    service = Service(settings)
    try:
        listening = bind(args.socket)
    except OSError as error:
        print("fasinate-mcp: can't serve on %s: %s" % (args.socket, error), file=sys.stderr)
        return 1
    # (uvicorn would make a socket it binds itself open to everyone, 0666)
    config = uvicorn.Config(app(service), fd=listening.fileno(), log_level=args.log_level,
                            lifespan="on", access_log=False)
    try:
        uvicorn.Server(config).run()
    finally:
        listening.close()
        if os.path.lexists(args.socket):
            os.remove(args.socket)
    return 0


def bind(path):
    """A unix socket at path, private to the user (0600), replacing a socket
    left there (but nothing else)."""
    if os.path.lexists(path):
        if not stat.S_ISSOCK(os.lstat(path).st_mode):
            raise OSError("%s is there, and isn't a socket" % path)
        os.remove(path)
    listening = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    before = os.umask(0o177)
    try:
        listening.bind(path)
    finally:
        os.umask(before)
    os.chmod(path, 0o600)
    listening.listen(64)
    return listening


if __name__ == "__main__":
    sys.exit(main())
