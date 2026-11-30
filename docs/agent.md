# The agent tool

`fasinate_mcp/` makes FaSiNaTe a tool an agent can use: an MCP server that an agent harness (opencode in [opencode-c](https://gitlab.desy.de/henry.day-hall/opencode-c/-/tree/fasinate-mcp)'s box, or any MCP client) asks for a particle gun. FaSiNaTe generates the events, simulates them with Geant4 or one of the models, reconstructs them with ILD's standard reconstruction, and hands back the reconstructed particles as an `.npz` file that numpy reads. Everything runs as slurm jobs of the user who started the server, within caps the server holds.

The server is a thin layer over the harness ([harness.md](harness.md)): a request becomes a plan (`make_plan()`, with a configuration of the request's own), what is done comes from `Graph(plan).find_status()`, and the jobs are the slurm executor's, run by `ddml-bench run-task`. Nothing new keeps state beyond the files the pipeline writes, the submissions' `jobs.tsv`, and the server's record of the jobs it submitted.

## How it fits together

```
the box (opencode-c, no network, sees only the project at /work)
  opencode ── http://127.0.0.1:8080/fasinate/mcp ── key bridge ─┐
                                                                │ Caddy's socket
the login node, as you                                          │
  Caddy: /fasinate/... ──────────────────────────────────────── ┘
     └─> unix socket ─> fasinate-mcp (scripts/fasinate-mcp)
                          ├─ plans: make_plan(), Graph.find_status()
                          ├─ sbatch / squeue / scancel, as you
                          └─ copies particles.npz to <project>/fasinate/<run_id>/
slurm jobs, as you: generate → geant4 or models → reconstruct → extract
```

opencode-c's box has no network and nothing of the host but the project folder, so nothing in it can reach slurm or the data: the server runs on the host, and the box reaches it only through Caddy, like the model API. opencode-c's launchers start it with a hook, [`fasinate_mcp/opencode-c.sh`](../fasinate_mcp/opencode-c.sh) (opencode-c's README, *Services on the host*), on a unix socket in the launcher's private folder, with a route in Caddy for `/fasinate/...` and nothing else, and stop it when they exit. The box is the hard limit, so every check is in the server, which trusts nothing from opencode's side: code the agent runs gets the same tools, with the same checks.

## The tools

| Tool | What it does |
|---|---|
| `list_simulators()` | Geant4 and each model: what it was trained on (`fixed_at_training`), its `context` training ranges, its trigger (what DDML gives it; Geant4 simulates the rest), the energies the timing table timed it at; the gun's limits and the caps |
| `time_estimate_gun(<gun>)` | what `submit_gun` with the same options would cost, spending nothing, and whether the request is inside what the simulator is valid for (see below) |
| `submit_gun(<gun>)` | a `run_id` at once, and the estimate; the submission goes on in the background. Refused, with why and the headroom, if it would take the agent over the caps |
| `get_status(run_id)` | the run's state (submitting, queued, running, done, failed, cancelled, refused), each stage's tasks (done, running, pending, failed, not_run, to_submit), the CPU hours spent, running and left, where its pending jobs are in the queue, each failed job's cause and the ends of its logs, what `retry_run` would run again, and `next_check_after` |
| `get_particles(run_id, limit, offset)` | once done: copies the particles to `/work/fasinate/<run_id>/particles.npz` (with `request.json`) and returns that path, the schema, a summary, and with `limit` some events as rows |
| `list_runs(state, scope)` | the agent's runs, of this project or all, to pick up runs from earlier sessions, each with its CPU hours; and the CPU hours of them all, and of this server's jobs |
| `cancel_run(run_id)` | `scancel` of that run's own queued and running jobs |
| `retry_run(run_id)` | `submit_gun` of the run's own request: what is made stays, only what is missing runs again |
| `delete_run(run_id)` | deletes the run's folder in the agent's data folder, once none of its jobs is queued (never anything in the project) |

The gun's options are those of `ILD_Particle_Gun.py`: `pid`; `energy` or `energy_range` (GeV); `theta` or `theta_range`, `phi` or `phi_range` (degrees, global ILD frame); `distribution` (spherical, angular, surface); `gun_from_ip`; `n_events`; `seed`; `simulator` (`geant4` or a model of `models/`); and, the tool's own, `events_per_job`, which sizes the jobs (see below). With `gun_from_ip` (the default) the particle flies from the IP and starts where that line crosses the plane of the top ECAL barrel stave's front face, so both angles are strictly between 0 and 180 degrees. The particles a gun may fire and its highest energy are in the configuration (`agent.allowed_pdg`, `agent.max_energy_gev`).

No tool waits for slurm: each answers in well under opencode's request timeout. The tools' descriptions, which the agent reads from `tools/list`, give the units, ranges, typical costs, the caps and the workflow (estimate → submit → check at `next_check_after` → particles); the skill [`fasinate_mcp/skill/fasinate`](../fasinate_mcp/skill/fasinate/SKILL.md), which the hook gives opencode, has the longer guidance, on reading the `.npz` in particular.

## A run

A run is a request, named by its `run_id`: a hash of the request, normalised (the gun's defaults filled in), and of what the simulator and the software are (a model's sha256 sums and weights, the pins of Key4hep, DDML and ILDConfig). So the same request with the same seed is the same run, and submitting it again finds what it made: with everything there, `submit_gun` says `done` and submits nothing.

Each run has its own configuration, `config.yaml` in its folder, after the others in `$FASINATE_CONFIG`: a data folder of its own (`paths.data_dir`), its gun as the scenario `agent_gun` (in `configs/default.yaml`, disabled there), every other scenario disabled, its particles extracted (`extract.scenarios`), and nothing fetched. The request reaches the pipeline only as typed values in that file, never in a shell command. The run is then planned as any run is, with the stages `generate`, `geant4` or `models`, `reconstruct` and `extract`, and the one simulator asked for (Geant4 alone leaves out its second sample, `geant4_2`). ddsim's seed is the gun's plus 1, so a run is reproducible.

A large request is split into segments (`input.segments`), so that each simulation takes about `agent.segment_hours`, in at most `agent.lanes` of them; the estimate gives that size as `recommended_events_per_job`, and the longest job's hours. A request may size its jobs itself, with `events_per_job`: the events are split into as few segments as keep each at most that many (12 events at most 5 a job are 3 segments of 4), up to `agent.max_queued_jobs` / 4 segments, of 4 jobs each. Smaller jobs fit their time limits more surely and lose less when one fails, and more of them queue longer and pay the fixed time more often. `events_per_job` is part of the request, and so of the run, only when it is given, so that the requests without it keep their runs. A run keeps the segments it was first planned with, so that its files keep their names.

Submitting happens in the background, as the slurm executor does it, in a submission folder of the run's own: the plan and what is done worked out in the environment the jobs run in (`ddml-bench tasks`, through `scripts/run_in_environment.sh`, which builds DDML first if it must, and checks that the environment can run the jobs), then the job script, then, under a lock, the caps checked again and a job per task to do.

### When a job fails

`get_status` says of each job of a run that ended without its task done why it did (`failures`, the first 5; `error` sums up the first), from what `sacct` has of it (its state, exit code and signal, who cancelled it, its time used and time limit, its node, and its peak memory over its steps) and from its slurm log (the lines `job.sh` writes as it starts and finishes):

| `cause` | When |
|---|---|
| `time_limit` | slurm's `TIMEOUT` (or `DEADLINE`): the job's estimate times the margin was too short; smaller jobs (`events_per_job`) get done within theirs |
| `memory` | `OUT_OF_MEMORY` |
| `node_failure`, `preempted` | `NODE_FAIL` or `BOOT_FAIL`, `PREEMPTED`: nothing to do with the request; `retry_run` |
| `cancelled` | `CANCELLED` after it started |
| `crashed` | `FAILED`, or a log that says the job finished with a status other than 0 |
| `no_output` | it finished well, without its output |
| `killed` | without `sacct`: the log says it started and not that it finished |
| `not_run` | it never started: a job it needed failed (`--kill-on-invalid-dep=yes` cancels it), or it was cancelled while it waited. Counted in each stage's `not_run`, not as a failure |

Each failure (but `not_run`) has the end of the job's slurm log and of its task's own log (ddsim's or Marlin's), with terminal control sequences taken out and at most 2500 characters each. What `sacct` says of a finished job is kept in `jobs.jsonl` (`final`), so it is asked once. A run that isn't done, has nothing queued and wasn't refused has `resume`: how many tasks of each stage `retry_run` would submit. `retry_run` submits the run's own request again, within the caps as any submission is, so what is made stays; it is refused if the software changed since, as the same request is then another run.

### Spend and the queue

`get_status` and `list_runs` give `cpu_hours`: `spent` by the finished jobs (`sacct`'s `ElapsedRaw`, as each job is one single-threaded process; where `sacct` has nothing, from the job's log, and `unaccounted_jobs` counts those neither says), `running` so far, and `remaining` by the estimates of those still queued. `list_runs` adds those of all the runs it lists, and `this_session_cpu_hours`, those of the jobs this server submitted since it started.

For a run with jobs pending, `queue` has slurm's guess of when the first starts (`squeue --start`, `expected_start_in_s` and `expected_start`) and how many pending jobs of its partition slurm ranks above it (`squeue -t PENDING -o %Q`): `reliable` is always false, as both change with what else is submitted. `next_check_after` is then the expected start plus the shortest pending job's estimate.

### The extract stage

The pipeline's stage `extract` ([`ddml_bench/stages/extract.py`](../ddml_bench/stages/extract.py)) writes the reconstructed particles of each reconstruction of the scenarios in `extract.scenarios` as flat arrays, `particles/<scenario>/<simulator>/<name>.npz`. No scenario of the benchmark is extracted, so its runs have no such tasks. With `extract.delete_made_from`, a reconstruction and its simulation are deleted once their particles are written (their logs stay), unless an observable measures the scenario too; the graph then leaves both out as not needed, so they aren't made again. `get_particles` merges a run's segments, in order, into one file.

### `particles.npz`

Jagged per-event data as flat arrays with offsets, written with `np.savez_compressed`:

| Key | Shape | What |
|---|---|---|
| `event_offsets` | (n_events + 1,) int64 | the particles of event i are `[event_offsets[i], event_offsets[i+1])` |
| `event_number` | (n_events,) int64 | each event's number among the gun's, from 0 |
| `pfo_energy`, `pfo_px`, `pfo_py`, `pfo_pz`, `pfo_mass` | (n_particles,) float32 | GeV |
| `pfo_type`, `pfo_charge` | (n_particles,) int32, float32 | Pandora's particle type (a PDG code), and the charge |
| `true_pdg`, `true_energy`, `true_px`, `true_py`, `true_pz` | (n_events,) | the gun's particle, GeV |
| `true_vertex` | (n_events, 3) float32 | mm, where the gun starts it |
| `metadata` | () str | JSON: the request, `run_id`, simulator, seeds, Key4hep release, DDML commit, the model's sha256 sums, the trigger's coverage, the schema version |

The truth is each event's first MC particle of generator status 1, as the observables take it, read from the reconstructed file. There are no object arrays, so `np.load(path, allow_pickle=False)` reads it. The box has no Python of its own: [`fasinate_mcp/box/`](../fasinate_mcp/box/) adds Python and numpy to opencode-c's image (a `Dockerfile`, and `fasinate-box.def` for apptainer).

## The estimate

`time_estimate_gun` makes the same plan as `submit_gun` would, and costs the tasks still to do; with everything there, the estimate is zero. A job is one single-threaded process, which takes a fixed time (`agent.estimate.fixed_s`: the container, `setup.sh`, the program's start) plus a time per event times its events:

- **simulation**: the timing table, `timing/summary.csv` of the benchmark's data folder ([timing.md](timing.md)), timed on the EPYC 7402 nodes the slurm settings constrain the jobs to as well. For each simulator, the single photons' time per event is fitted against the energy with a straight line and taken at the request's energy (the middle of a range). A model is given only its trigger's part of the request (the particles it applies to, above its energy, by its description); the rest costs Geant4's time. A model the table hasn't timed takes `low_cost.estimate`'s stand-in; Geant4 untimed takes `agent.estimate.geant4_fallback`.
- **reconstruction**: the benchmark's reconstructions of single photons, each one's time (from its log, less the fixed time) over its events, fitted the same way; or `low_cost.estimate.reconstruction_s`.
- **generation and extraction**: `agent.estimate.per_event_s`.

`confidence` is the least sure of simulation's and reconstruction's: `measured` (a photon at an energy timed, in the timed directions), `calibrated` (see below), `interpolated` (between the energies timed), `extrapolated` (outside them, or other directions), or `unknown` (a particle never timed, costed as a photon of the same energy; or no timing table). The band (`low`, `high`) widens with it, to a factor of 4 either way for `unknown`. Every finished job's time is recorded against its estimate (`actuals.jsonl`, from the start and end its slurm log has), and where jobs of the same stage, simulator and particle ran near the request's energy, their median time per event is taken instead (`calibrated`). So for a request marked `unknown`, a calibration run of a few events of it makes the next estimates of it good ones.

The estimate also says whether the request is inside what the simulator is valid for (`validity`; `list_simulators` gives each simulator's box): for a model, the particle it was trained on (`fixed_at_training.particle`), its `context` training ranges of energy and direction, and its trigger. In a global frame, the request's theta and phi ranges are checked against the model's; in a local one (theta the angle to the normal of the calorimeter face), the angles between the gun's directions and +y, the normal of the top barrel stave the gun fires at. `outside` lists each quantity the request reaches beyond (`asked`, `valid`), and `notes` says it in words. Geant4 is valid wherever the gun may fire. With `agent.outside_validity: flag` (the default), such a request is submitted all the same; with `refuse`, `submit_gun` refuses it. A particle the model wasn't trained on isn't wrong as such: DDML doesn't give it to the model, and Geant4 simulates it.

The wall-clock time is the queue (`sbatch --test-only` for the first job, kept for 10 minutes and marked unreliable) plus the time to work through the lanes: each segment's chain (generation → simulation → reconstruction → extraction) in one lane, the least loaded by the estimates of the agent's jobs already in it. `per_event_s` and `fixed_per_job_s` let the agent scale `n_events` without asking again, and `caps.max_events_that_fit` is the most events of the same request within both caps now.

## Running as you

Every job runs under your own slurm association: your fairshare, your limit of running jobs, your quota and permissions. Slurm can't limit the agent apart from you, so the limits are in the server, and the slurm settings of the agent's jobs are ones any user can set:

- **Names and comments**: every agent job is `fasinate-agent-L<k>`, after its lane, with `--comment=<run_id>:<stage>`, so `squeue`, `sacct` and the server tell them from yours.
- **Lanes**: at most `agent.lanes` (6) of the agent's jobs run at once, by `--dependency=singleton` (a job waits for every earlier job of yours of the same name), so you keep the rest of your running jobs (8 on Maxwell's CPU nodes). Each chain is in one lane, its jobs also waiting for those they need (`afterok`, with `--kill-on-invalid-dep=yes`, so that a failed simulation's later jobs are cancelled and free the lane).
- **`--nice`** (`agent.nice`), so that where one of your jobs and one of the agent's are both waiting, yours starts first.
- **`--time`**: each job's estimate times `agent.time_limit_margin` (at least `agent.min_time_minutes`, and for an estimate marked unknown, its high end), not the stage's two days.

Before every submission, under a lock (an atomic `mkdir` in the agent's data folder, which holds on network file systems, so that the servers of two boxes can't both take the last of the headroom):

- **CPU hours**: what the agent's queued jobs still have to run (pending ones' estimates, and the rest of each running one's) plus the request's must be at most `agent.max_outstanding_cpu_hours` (24) by the estimate; a request over it alone is refused outright.
- **Queue**: the agent's pending and running jobs plus the request's at most `agent.max_queued_jobs` (100).
- **Disk**: the agent's data folder under `agent.max_data_gb`, with `agent.min_free_gb` free on its file system (the file system's, not your quota). Runs expire `agent.results_ttl_days` after they last changed, once none of their jobs is queued.

There is no watchdog (`scrontab` isn't allowed), and nothing needs one: a job can't run past its time limit, so what the agent's jobs can use is bounded whether anyone is watching or not. The server cancels only job IDs of a run's own submissions, after checking each one's name and comment; never `scancel -u`, and never a job the agent didn't submit.

### Where the files are

- **The agent's data folder**, `agent.data_dir` (by default `<paths.data_dir>_agent`, beside the benchmark's data folder, not in it, and seen by the compute nodes): `runs/<run_id>/` (`request.json`, `config.yaml`, `state.json`, `submit.log`, `particles.npz`, and `data/`, the run's data folder with its submissions in `data/slurm/`), `jobs.jsonl` (every job the agent submitted, with its estimate), `actuals.jsonl`, `logs/` (the server's) and the lock. The box can't see any of it, and the server refuses a data folder inside the project.
- **`/work/fasinate/<run_id>/`** in the box, which is `fasinate/<run_id>/` of the project on the host: each finished run's `particles.npz` and `request.json`, copied there by `get_particles`. The agent can do what it likes with the copies; deleting one only means the next `get_particles` copies it again. `delete_run` deletes a run's folder in the agent's data folder (after checking that it is a folder there, not a symlink), once none of its jobs is queued and nothing is submitting it, and only for a run asked for from this project; if other projects asked for it too, it only takes this one off its list. It never deletes anything in the project, the copies included: those are the agent's to delete from the box. The run's jobs stay in `jobs.jsonl`, so the CPU hours they took still count. As the box can write anywhere in the project and the server writes there as you, nothing below the project folder is trusted ([`fasinate_mcp/results.py`](../fasinate_mcp/results.py)): each folder on the way is opened without following a symlink, relative to the one above it, and each file is written to a new name of its own and renamed over the old one, so a symlink the agent leaves there is replaced, not written through, and a symlinked folder is refused.

## Running it

On a Maxwell login node, where slurm and DUST are:

1. The pipeline set up as for `slurm_pipeline.sh` ([running.md](running.md)): `configs/local.yaml` with `paths.software_dir` and `paths.data_dir`, and DDML built (the first submission builds it if it isn't).
2. [uv](https://docs.astral.sh/uv/) on `PATH`: `scripts/fasinate-mcp` makes the server's environment with it, from [`fasinate_mcp/pyproject.toml`](../fasinate_mcp/pyproject.toml) and `uv.lock`, in `fasinate_mcp/.venv`, the first time it runs. The MCP SDK (2.x) needs Python 3.10 or newer, while the pipeline is planned with the 3.9 of EL9 login nodes; uv fetches a Python of its own if it must. Or set `FASINATE_MCP_PYTHON` to a Python with the packages of `pyproject.toml`.
3. Check the settings: `scripts/fasinate-mcp --check` plans a small request and prints what it would cost.
4. The box's image, with Python and numpy: `apptainer build ~/images/fasinate-box.sif fasinate_mcp/box/fasinate-box.def`.
5. From a project folder of its own (not this repository, which the agent mustn't be able to change, as the server runs from it):

   ```bash
   "$OPENCODE_C"/start_apptainer --image ~/images/fasinate-box.sif \
       --hook /path/to/FaSiNaTe/fasinate_mcp/opencode-c.sh
   ```

   The launcher starts the server (waiting for it the first time, while uv sets up its environment), and opencode has the tools `fasinate_*` and the skill `fasinate`.

The caps and the rest are in the configuration's `agent` section ([`configs/default.yaml`](../configs/default.yaml)); set them in `configs/local.yaml`. The server reads the configuration once, when it starts.

Any MCP client can use the server without opencode-c: it serves MCP's streamable HTTP at `/mcp` on the socket, stateless, answering JSON, to requests whose `Host` is `127.0.0.1` or `localhost`.

## The tests

[`tests/test_agent.py`](../tests/test_agent.py) runs the service on the fakes of the other tests, slurm's included (`sbatch`, with `singleton` and `--test-only`; `squeue` with the fields, `--start` and filters the server uses, and other users' jobs from `others.json`; `scancel`; and `sacct`, which says what the fake jobs ended as, or what `sacct.json` makes it say): requests and their run_ids, estimates from a timing table, a run from submission to particles, segments in lanes, `events_per_job`, the caps, the queue, cancelling, failures and their causes, spend, resuming, validity, deleting, and the extract stage in the pipeline; and, where the `mcp` package is installed, the server over a unix socket.

## Open questions

- The number of lanes (6) and the `--nice` value.
- Whether model simulation should use the GPU slots, which would need a GPU row in the timing table for each model and a GPU partition for the models stage.
- Whether to time a few non-photon guns (electrons, charged pions), so that common requests aren't `unknown` until calibrated.
- The disk check is of the file system's free space, not of the user's quota on DUST.
