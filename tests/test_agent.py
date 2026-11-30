"""The agent tool (fasinate_mcp, docs/agent.md): its requests, estimates,
submissions, lanes, caps and particles, on the fakes of tests/fakes (slurm's
sbatch, squeue and scancel among them), and the extract stage it uses.

The service runs here, in-process, as the config_env fixture runs the
harness: its submissions run the pipeline's jobs through the same launcher
and setup.sh as the other tests. The MCP server itself (server.py) needs the
mcp package, and is tested over a unix socket where that is installed.
"""

import csv
import json
import os
import threading
import time

import pytest

from conftest import _write

REQUEST = {"pid": 22, "energy": 50.0, "n_events": 12, "seed": 3}


def timing_table(bench, rows):
    """A timing table with rows (simulator, energy, mean_s) of single photons
    on the CPU nodes."""
    path = bench.path("timing", "summary.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as stream:
        writer = csv.DictWriter(stream, ["device", "scenario", "simulator", "input", "events",
                                         "mean_s", "sem_s"])
        writer.writeheader()
        for simulator, energy, mean in rows:
            writer.writerow({"device": "cpu", "scenario": "single_photon",
                             "simulator": simulator, "events": 200,
                             "input": "p22_th43-137_ph79-109_en%g_seed0_ip_surface_t200" % energy,
                             "mean_s": mean, "sem_s": mean * 0.01})
        for simulator in sorted({s for s, _, _ in rows}):
            writer.writerow({"device": "cpu", "scenario": "single_photon",
                             "simulator": simulator, "input": "all", "mean_s": 1.0})


@pytest.fixture
def agent(bench, monkeypatch, tmp_path):
    """The agent tool's service, configured as the bench is, its results going
    to a launch folder of the test's own."""
    from ddml_bench import models
    from fasinate_mcp.service import Service
    from fasinate_mcp.settings import Settings
    for key in list(os.environ):
        if key.startswith(("FASINATE_", "DDML_", "FAKE_")) or key in ("KEY4HEP_STACK",
                                                                     "k4geo_DIR"):
            monkeypatch.delenv(key)
    for key, value in bench.env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(models, "MODELS_DIR", os.path.join(bench.repo, "models"))
    launch = str(tmp_path / "launch")
    os.makedirs(launch)
    settings = Settings(os.path.join(launch, "fasinate"), "/work")
    # (Whatever the disk the tests run on has free)
    settings.min_free_gb = 0
    service = Service(settings, tidy=False)
    service.bench = bench
    service.launch = launch
    return service


def wait_for(service, run_id, timeout=300):
    """The run's status once it isn't being submitted any more."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = service.get_status(run_id)
        if status["state"] != "submitting":
            return status
        time.sleep(0.5)
    pytest.fail("run %s is still submitting: %s" % (run_id, status))


def fake_jobs(bench):
    return bench.slurm_jobs()


def option(job, name):
    return next((arg[len(name) + 1:] for arg in job["options"] if arg.startswith(name + "=")),
                None)


# ---------------------------------------------------------------------------
# Requests


def test_requests_are_checked_and_named(agent):
    from fasinate_mcp import request as gun
    settings = agent.settings
    names = ["geant4", "caloclouds3_paper"]
    found = gun.normalise(dict(REQUEST), settings, names)
    # The gun's defaults where the request leaves an option out
    assert found == {"pid": 22, "energy": 50.0, "theta": 90.0, "phi": 90.0,
                     "distribution": "spherical", "gun_from_ip": True, "n_events": 12,
                     "seed": 3, "simulator": "geant4"}
    for bad, words in [
            ({"energy": 50.0, "n_events": 5}, "pid"),
            ({"pid": 22, "n_events": 5}, "energy"),
            ({"pid": 22, "energy": 5, "energy_range": [1, 2], "n_events": 5}, "one of them"),
            ({"pid": 22, "energy_range": [20, 10], "n_events": 5}, "min below max"),
            ({"pid": 22, "energy": 5000, "n_events": 5}, "at most"),
            ({"pid": 999, "energy": 5, "n_events": 5}, "allowed_pdg"),
            ({"pid": 2212, "energy": 0.5, "n_events": 5}, "above"),
            ({"pid": 22, "energy": 5, "n_events": 0}, "n_events"),
            ({"pid": 22, "energy": 5, "n_events": 5, "phi": 200}, "phi"),
            ({"pid": 22, "energy": 5, "n_events": 5, "theta": 0}, "theta"),
            ({"pid": 22, "energy": 5, "n_events": 5, "gun_from_ip": False,
              "distribution": "surface"}, "surface"),
            ({"pid": 22, "energy": 5, "n_events": 5, "simulator": "geant4_2"}, "simulator"),
            ({"pid": 22, "energy": 5, "n_events": 5, "colour": "red"}, "colour"),
            ({"pid": 22, "energy": 5, "n_events": 5, "seed": 10 ** 6}, "seed")]:
        with pytest.raises(gun.RequestError) as error:
            gun.normalise(bad, settings, names)
        assert words in str(error.value), (bad, str(error.value))
    # Without gun_from_ip, the gun can fire downwards too
    assert gun.normalise({"pid": 11, "energy": 5, "n_events": 5, "gun_from_ip": False,
                          "phi": -90}, settings, names)["phi"] == -90.0

    simulators = agent.runs.simulators()
    first = gun.run_id(found, settings, simulators["geant4"])
    assert gun.is_run_id(first)
    assert gun.run_id(dict(found), settings, simulators["geant4"]) == first
    for change in ({"seed": 4}, {"n_events": 13}, {"simulator": "caloclouds3_paper"}):
        other = dict(found, **change)
        assert gun.run_id(other, settings, simulators[other["simulator"]]) != first

    # The run's configuration: its gun as agent_gun, the rest disabled
    config = gun.configuration(dict(found, energy_range=[1.0, 2.0], energy=None), "/x/data", 2,
                               ["single_photon", "di_photon", "agent_gun"])
    assert config["paths"] == {"data_dir": "/x/data"}
    assert config["scenarios"]["single_photon"] == {"enabled": False}
    gun_options = config["scenarios"]["agent_gun"]
    assert gun_options["input"]["energy_min_max"] == [1.0, 2.0]
    assert gun_options["input"]["energy"] is None and gun_options["input"]["segments"] == 2
    assert gun_options["simulation_seeds"] == [4]
    assert config["extract"]["scenarios"] == ["agent_gun"]
    assert config["published"] == {"enabled": False}


def test_the_settings_keep_the_agents_data_away_from_the_box(agent, tmp_path):
    from fasinate_mcp.settings import Settings, SettingsError
    config = agent.settings.config
    inside = json.loads(json.dumps(config))
    inside["agent"]["data_dir"] = os.path.join(agent.launch, "agent")
    with pytest.raises(SettingsError, match="box"):
        Settings(os.path.join(agent.launch, "fasinate"), config=inside)
    inside["agent"]["data_dir"] = os.path.join(config["paths"]["data_dir"], "agent")
    with pytest.raises(SettingsError, match="beside"):
        Settings(os.path.join(agent.launch, "fasinate"), config=inside)


# ---------------------------------------------------------------------------
# Estimates


def test_estimates_from_the_timing_table(agent):
    bench = agent.bench
    # No table: Geant4's fallback, a guess
    estimate = agent.time_estimate_gun(**REQUEST)
    assert estimate["confidence"] == "unknown"
    assert any("calibration" in note for note in estimate["notes"])
    assert estimate["plan"]["jobs"] == 4 and estimate["plan"]["segments"] == 1
    assert estimate["caps"]["fits_now"]

    timing_table(bench, [("geant4", 20, 2.0), ("geant4", 80, 8.0),
                         ("caloclouds3_paper", 20, 0.05), ("caloclouds3_paper", 80, 0.08)])
    # The benchmark's reconstructions of single photons (6 events each in the
    # tests' configuration), 12 s beyond the fixed 90 each: 2 s per event
    for energy in (20, 80):
        _write(bench.path("rec_output", "single_photon", "geant4",
                          "p22_th43-137_ph79-109_en%d_seed0_ip_surface.log" % energy),
               "# ddml-bench reconstruct\n# finished  2026-11-01 10:00:00, after 102 s\n")
    measured = agent.time_estimate_gun(pid=22, energy=20.0, n_events=100)
    assert measured["confidence"] == "measured"
    assert measured["per_event_s"]["simulate"] == pytest.approx(2.0, rel=1e-3)
    assert measured["per_event_s"]["reconstruct"] == pytest.approx(2.0, rel=1e-3)
    between = agent.time_estimate_gun(pid=22, energy=50.0, n_events=100)
    assert between["per_event_s"]["simulate"] == pytest.approx(5.0, rel=1e-3)
    # The fixed time of each of the 4 jobs, and the events' times
    fixed = sum(agent.settings.fixed_s.values())
    per_event = 5.0 + 2.0 + sum(agent.settings.per_event_s.values())
    assert between["cpu_hours"]["total"] == pytest.approx((fixed + 100 * per_event) / 3600,
                                                          abs=2e-3)
    assert between["cpu_hours"]["low"] < between["cpu_hours"]["total"] \
        < between["cpu_hours"]["high"]
    # The timed directions (from the IP into the stave) are interpolated in
    inside = agent.time_estimate_gun(pid=22, energy=50.0, n_events=100, theta_range=[60, 120],
                                     phi_range=[80, 100], distribution="surface")
    assert inside["confidence"] == "interpolated"
    beyond = agent.time_estimate_gun(pid=22, energy=150.0, n_events=100, theta_range=[60, 120],
                                     phi_range=[80, 100])
    assert beyond["confidence"] == "extrapolated"
    hadron = agent.time_estimate_gun(pid=211, energy=50.0, n_events=100)
    assert hadron["confidence"] == "unknown"

    # A model is given only its trigger's part (CaloClouds3: photons above
    # 10 GeV), and the rest costs Geant4's time
    below = agent.time_estimate_gun(pid=22, energy=5.0, n_events=100,
                                    simulator="caloclouds3_paper")
    assert below["model_coverage"]["fraction_to_model"] == 0
    assert below["per_event_s"]["simulate"] == pytest.approx(2.0 * 5 / 20, rel=0.2)
    half = agent.time_estimate_gun(pid=22, energy_range=[5.0, 15.0], n_events=100,
                                   simulator="caloclouds3_paper")
    assert half["model_coverage"]["fraction_to_model"] == pytest.approx(0.5)
    above = agent.time_estimate_gun(pid=22, energy=50.0, n_events=100,
                                    simulator="caloclouds3_paper")
    assert above["model_coverage"]["fraction_to_model"] == 1
    assert above["per_event_s"]["simulate"] == pytest.approx(0.065, rel=1e-3)

    # Over the cap of CPU hours: it doesn't fit, and says how many would
    big = agent.time_estimate_gun(pid=22, energy=80.0, n_events=100000)
    caps = big["caps"]
    assert not caps["fits_now"] and "cap" in caps["why_not"][0]
    assert 0 < caps["max_events_that_fit"] < 100000
    fitting = agent.time_estimate_gun(pid=22, energy=80.0, n_events=caps["max_events_that_fit"])
    assert fitting["caps"]["fits_now"]
    assert fitting["cpu_hours"]["total"] <= agent.settings.max_cpu_hours
    assert big["plan"]["segments"] == agent.settings.lanes
    refused = agent.submit_gun(pid=22, energy=80.0, n_events=100000)
    assert refused["submitted"] is False and refused["state"] == "refused"
    assert refused["headroom"]["max_events_that_fit"] == caps["max_events_that_fit"]
    assert not os.path.exists(agent.settings.run_dir(refused["run_id"]))


# ---------------------------------------------------------------------------
# Runs


def test_a_gun_is_run_and_its_particles_handed_over(agent):
    import numpy as np
    bench = agent.bench
    submitted = agent.submit_gun(**REQUEST)
    assert submitted["submitted"] is True and submitted["state"] == "submitting", submitted
    run_id = submitted["run_id"]
    status = wait_for(agent, run_id)
    assert status["state"] == "done", status
    assert status["stages"]["extract"]["done"] == 1
    assert "next_check_after" not in status

    # The jobs, as the agent's: in a lane, nice, with the run as comment,
    # each after what it needs, and a time limit of their own
    jobs = fake_jobs(bench)
    assert [job["state"] for job in jobs] == ["COMPLETED"] * 4
    assert {option(job, "--job-name") for job in jobs} == {"fasinate-agent-L0"}
    assert [option(job, "--comment") for job in jobs] == [
        "%s:%s" % (run_id, stage) for stage in ("generate", "geant4", "reconstruct", "extract")]
    assert all(option(job, "--nice") == "100" for job in jobs)
    assert all(job.get("singleton") for job in jobs)
    assert [len(job["after"]) for job in jobs] == [0, 1, 1, 1]
    assert all(option(job, "--time") == "00:15:00" for job in jobs)

    particles = agent.get_particles(run_id, limit=2)
    assert particles["path"] == "/work/fasinate/%s/particles.npz" % run_id
    path = os.path.join(agent.launch, "fasinate", run_id, "particles.npz")
    with np.load(path, allow_pickle=False) as data:
        assert len(data["event_offsets"]) == 13 and data["event_offsets"][-1] == len(
            data["pfo_energy"])
        assert (data["true_pdg"] == 22).all()
        assert data["true_energy"] == pytest.approx(50.0, rel=1e-4)
        assert data["true_vertex"].shape == (12, 3)
        assert np.isfinite(data["pfo_px"]).all() and np.isfinite(data["pfo_charge"]).all()
        metadata = json.loads(str(data["metadata"]))
    assert metadata["run_id"] == run_id and metadata["request"]["n_events"] == 12
    assert metadata["seeds"] == {"gun": 3, "ddsim": 4}
    assert metadata["segments"][0]["missing_members"] == ["EventHeader.eventNumber"]
    assert particles["summary"]["events"] == 12
    assert 0.8 < particles["summary"]["reconstructed_over_true_energy"]["mean"] < 1.2
    assert [row["event"] for row in particles["rows"]] == [0, 1]
    assert particles["rows"][0]["true"]["pdg"] == 22
    with open(os.path.join(agent.launch, "fasinate", run_id, "request.json")) as stream:
        assert json.load(stream)["request"]["seed"] == 3

    # What the particles were extracted from is deleted, its logs kept
    data_dir = os.path.join(agent.settings.run_dir(run_id), "data")
    for folder in ("sim_output", "rec_output"):
        made = [name for _, _, names in os.walk(os.path.join(data_dir, folder))
                for name in names]
        assert made and all(name.endswith(".log") for name in made), made

    # The same request again is the same run, made already
    again = agent.submit_gun(**REQUEST)
    assert again["run_id"] == run_id and again["submitted"] is False
    assert again["state"] == "done" and again["estimate"]["plan"]["complete"]
    assert again["estimate"]["plan"]["jobs"] == 0 and again["estimate"]["cpu_hours"]["total"] == 0
    assert len(fake_jobs(bench)) == 4
    # The finished jobs' times are on record, to calibrate later estimates
    with open(agent.settings.actuals_path) as stream:
        actuals = [json.loads(line) for line in stream]
    assert sorted(entry["kind"] for entry in actuals) == [
        "extract", "generate", "reconstruct", "simulate"]
    assert all(entry["elapsed_s"] >= 0 and entry["run_id"] == run_id for entry in actuals)
    calibrated = agent.time_estimate_gun(**dict(REQUEST, seed=4))
    assert calibrated["confidence"] == "calibrated"

    listed = agent.list_runs()
    assert [(run["run_id"], run["state"]) for run in listed["runs"]] == [(run_id, "done")]
    assert agent.list_runs(state="running")["runs"] == []
    # Deleting the copy only means it is copied again
    os.remove(path)
    agent.get_particles(run_id)
    assert os.path.isfile(path)


def test_the_copies_follow_nothing_the_agent_put_in_the_launch_folder(agent, tmp_path):
    """The box can write anywhere in the launch folder, and the server writes
    there as the user: a symlink the agent leaves on the way, or in place of
    a file, must not send the copies outside it."""
    from fasinate_mcp.service import ToolError
    import numpy as np
    run_id = agent.submit_gun(**REQUEST)["run_id"]
    assert wait_for(agent, run_id)["state"] == "done"
    outside = tmp_path / "outside"
    outside.mkdir()
    victim = outside / "precious"
    victim.write_text("precious\n")
    results = os.path.join(agent.launch, "fasinate")

    # The run's folder, or the results folder, a symlink to a folder elsewhere
    os.makedirs(results)
    os.symlink(str(outside), os.path.join(results, run_id))
    with pytest.raises(ToolError, match="isn't a folder"):
        agent.get_particles(run_id)
    os.remove(os.path.join(results, run_id))
    os.rmdir(results)
    os.symlink(str(outside), results)
    with pytest.raises(ToolError, match="isn't a folder"):
        agent.get_particles(run_id)
    os.remove(results)
    assert sorted(os.listdir(str(outside))) == ["precious"]

    # The files symlinks to a file elsewhere: replaced, not written through
    folder = os.path.join(results, run_id)
    os.makedirs(folder)
    for name in ("particles.npz", "request.json"):
        os.symlink(str(victim), os.path.join(folder, name))
    agent.get_particles(run_id)
    assert victim.read_text() == "precious\n"
    for name in ("particles.npz", "request.json"):
        assert not os.path.islink(os.path.join(folder, name))
    with np.load(os.path.join(folder, "particles.npz"), allow_pickle=False) as data:
        assert len(data["true_pdg"]) == REQUEST["n_events"]
    assert sorted(os.listdir(folder)) == ["particles.npz", "request.json"]


def test_segments_are_merged_in_order(agent):
    import numpy as np
    agent.settings.segment_hours = 1e-6
    submitted = agent.submit_gun(pid=11, energy_range=[10.0, 30.0], n_events=10, seed=5)
    assert submitted["estimate"]["plan"]["segments"] == agent.settings.lanes
    status = wait_for(agent, submitted["run_id"])
    assert status["state"] == "done", status
    assert status["stages"]["extract"]["done"] == agent.settings.lanes
    # Each segment in a lane of its own
    jobs = fake_jobs(agent.bench)
    assert len({option(job, "--job-name") for job in jobs}) == agent.settings.lanes
    agent.get_particles(submitted["run_id"])
    path = os.path.join(agent.launch, "fasinate", submitted["run_id"], "particles.npz")
    with np.load(path, allow_pickle=False) as data:
        assert list(data["event_number"]) == list(range(10))
        assert (data["true_pdg"] == 11).all()
        assert ((data["true_energy"] >= 10) & (data["true_energy"] <= 30)).all()
        assert np.all(np.diff(data["event_offsets"]) >= 0)
        assert data["event_offsets"][-1] == len(data["pfo_type"])
        assert len(json.loads(str(data["metadata"]))["segments"]) == agent.settings.lanes


def test_lanes_caps_and_cancelling(agent, monkeypatch):
    bench = agent.bench
    monkeypatch.setenv("FAKE_SLURM_MODE", "queue")
    settings = agent.settings
    # Three segments, in three lanes
    settings.segment_hours = 1e-6
    settings.lanes = 3
    submitted = agent.submit_gun(**dict(REQUEST, n_events=9))
    assert submitted["estimate"]["plan"]["segments"] == 3
    run_id = submitted["run_id"]
    status = wait_for(agent, run_id)
    assert status["state"] == "queued", status
    assert status["stages"]["geant4"]["pending"] == 3 and status["next_check_after_s"] >= 120
    jobs = fake_jobs(bench)
    assert len(jobs) == 12 and {job["state"] for job in jobs} == {"PENDING"}
    lanes = {}
    for job in jobs:
        lanes.setdefault(option(job, "--job-name"), []).append(option(job, "--comment"))
    assert sorted(lanes) == ["fasinate-agent-L0", "fasinate-agent-L1", "fasinate-agent-L2"]
    # Each lane has one segment's chain, in order
    assert all(comments == ["%s:%s" % (run_id, s) for s in ("generate", "geant4", "reconstruct",
                                                             "extract")]
               for comments in lanes.values())

    from fasinate_mcp.service import ToolError
    with pytest.raises(ToolError, match="isn't done"):
        agent.get_particles(run_id)

    # What is queued counts against the caps
    other = dict(REQUEST, n_events=9, seed=8)
    estimate = agent.time_estimate_gun(**other)
    assert estimate["caps"]["queued_jobs"] == 12
    assert estimate["caps"]["outstanding_cpu_hours"] > 0
    assert estimate["wall_hours"]["lane_wait"] > 0
    settings.max_queued_jobs = 15
    refused = agent.submit_gun(**other)
    assert refused["state"] == "refused" and "jobs" in refused["refused"]
    assert refused["headroom"]["jobs"] == 3

    # Submitting the same run again waits for its queued jobs
    again = agent.submit_gun(**dict(REQUEST, n_events=9))
    assert again["submitted"] is False and again["estimate"]["plan"]["already_queued"] == 12

    cancelled = agent.cancel_run(run_id)
    assert len(cancelled["cancelled_jobs"]) == 12
    assert {job["state"] for job in fake_jobs(bench)} == {"CANCELLED"}
    status = agent.get_status(run_id)
    assert status["state"] == "cancelled"
    assert status["stages"]["geant4"]["cancelled"] == 3


def test_the_extract_stage_in_the_pipeline(bench):
    """The benchmark extracts nothing; a scenario in extract.scenarios gets the
    particles of each reconstruction, which stays, as an observable measures
    it."""
    status, output = bench.run("pipeline.sh", "--dry-run")
    assert "  extract " not in output
    override = os.path.join(bench.tmp, "extract.yaml")
    _write(override, "extract:\n  scenarios: [single_photon]\n")
    bench.env["FASINATE_CONFIG"] += ":" + override
    status, output = bench.run("pipeline.sh", "--stages", "generate,geant4,reconstruct,extract",
                               "geant4")
    assert "  extract " in output
    particles = bench.files("particles", "single_photon", "geant4")
    assert len([name for name in particles if name.endswith(".npz")]) == 2
    assert len([name for name in particles if name.endswith(".log")]) == 2
    assert len([name for name in bench.files("rec_output", "single_photon", "geant4")
                if name.endswith("_REC.edm4hep.root")]) == 2


# ---------------------------------------------------------------------------
# The MCP server


def test_the_server_over_a_unix_socket(agent, tmp_path):
    pytest.importorskip("mcp")
    import asyncio

    import httpx2
    import uvicorn
    from mcp import Client
    from mcp.client.streamable_http import streamable_http_client

    from fasinate_mcp.server import app, bind

    path = str(tmp_path / "mcp.sock")
    listening = bind(path)
    assert oct(os.stat(path).st_mode & 0o777) == "0o600"
    server = uvicorn.Server(uvicorn.Config(app(agent), fd=listening.fileno(), log_level="error",
                                           lifespan="on"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 30
        while not server.started and time.time() < deadline:
            time.sleep(0.1)

        async def talk():
            http = httpx2.AsyncClient(transport=httpx2.AsyncHTTPTransport(uds=path))
            url = "http://127.0.0.1:8080/mcp"
            async with Client(streamable_http_client(url, http_client=http)) as client:
                tools = sorted(tool.name for tool in (await client.list_tools()).tools)
                simulators = await client.call_tool("list_simulators", {})
                estimate = await client.call_tool("time_estimate_gun", dict(REQUEST))
                wrong = await client.call_tool("time_estimate_gun", {"pid": 22, "n_events": 3})
            return tools, simulators, estimate, wrong

        tools, simulators, estimate, wrong = asyncio.run(talk())
    finally:
        server.should_exit = True
        thread.join(10)
        listening.close()
    assert tools == ["cancel_run", "get_particles", "get_status", "list_runs", "list_simulators",
                     "submit_gun", "time_estimate_gun"]
    assert [s["name"] for s in simulators.structured_content["simulators"]] == [
        "geant4", "caloclouds3_paper"]
    assert estimate.structured_content["plan"]["jobs"] == 4
    assert wrong.is_error and "energy" in wrong.content[0].text
