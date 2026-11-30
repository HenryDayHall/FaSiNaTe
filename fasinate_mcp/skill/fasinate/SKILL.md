---
name: fasinate
description: Running particle guns through ILD's full simulation and reconstruction with the fasinate MCP tools (Geant4 or a fast-simulation model, as slurm jobs that take hours), and analysing the reconstructed particles they hand back in /work/fasinate/<run_id>/particles.npz with numpy. Use for any question that needs simulated and reconstructed events of single particles in ILD.
---

# Particle guns with FaSiNaTe

The `fasinate` MCP server generates a particle gun, simulates it in ILD with
Geant4 or a generative model (through DDML), runs ILD's standard
reconstruction, and gives back the reconstructed particles (PandoraPFOs) with
each event's true particle. It runs on the cluster as slurm jobs, so a run
takes from minutes to hours, and every run spends CPU hours of a shared
budget.

## The workflow

1. `list_simulators()` once: the simulators, what each covers (a model is
   given only showers of its trigger, e.g. photons above 10 GeV entering the
   ECAL; Geant4 simulates the rest), the gun's limits and the caps.
2. `time_estimate_gun(...)` before submitting anything. It costs nothing. Read
   `cpu_hours`, `wall_hours`, `confidence`, `caps` and `validity`. Scale
   `n_events` with `per_event_s` and `fixed_per_job_s` yourself instead of
   calling it for each number; `caps.max_events_that_fit` is the most that
   fits now.
3. `submit_gun(...)` with exactly the same options. It returns a `run_id` at
   once and submits in the background. A refusal (`submitted: false`) says why
   and how much headroom is left: make the request smaller, or wait for the
   queued runs.
4. `get_status(run_id)` no sooner than its `next_check_after`. Nothing changes
   between jobs, so don't poll; do other work, or end your turn and say when
   to look again. `queue` says when slurm expects the first pending job to
   start (a guess: `reliable` is false).
5. `get_particles(run_id)` once it is `done`: the file is then at
   `/work/fasinate/<run_id>/particles.npz`.

`list_runs()` finds runs from earlier sessions, with the CPU hours each took.
`cancel_run(run_id)` stops a run you no longer need, and `delete_run(run_id)`
deletes its files on the cluster once you won't need it again (the copy in
`/work` is yours to delete).

## When a run fails

`get_status` lists `failures`, each with a `cause`, what slurm said, and the
ends of the job's logs (`log_tail`, and `task_log_tail`, the program's own).
Jobs that never started because one before them failed are `not_run`, not
failures. Then:

- `node_failure`, `preempted`, or a `crashed` job whose logs point at the
  cluster (a file system, a node): `retry_run(run_id)`. Only what is missing
  runs again; what was made stays.
- `time_limit`: the same jobs would time out again. Submit the request with a
  smaller `events_per_job` (it is a new run), e.g. half the `events_per_job`
  of the estimate's plan.
- `memory`: smaller jobs rarely help, as events are simulated one at a time;
  say what happened, with `max_rss_mb`.
- `crashed` with a program error in the logs, or `no_output`: retrying won't
  help; report the tails rather than spending more.

## Spending well

- Start small: a few hundred events usually show whether an idea works.
- With `confidence: unknown` (particles never timed, such as hadrons), submit
  a calibration run of about 20 events of the same request first; later
  estimates of it use that run's times (`calibrated`).
- The same request with the same `seed` is the same run: submitting it again
  costs nothing, and finds what it made. Change `seed` for an independent
  sample.
- A model only speeds up what its trigger covers (`model_coverage`); below its
  energy threshold, or for other particles, the model run costs Geant4's time.
- `validity.inside: false` means the request reaches beyond what the model was
  trained on (`outside` says which quantity, asked and valid). Results there
  aren't the model's to trust; say so, or keep the request inside. A
  configuration may refuse such requests (`if_outside: refuse`).
- `cpu_hours.spent` in `get_status` and `list_runs` is what was used; report
  it with your results.
- `events_per_job` sizes the jobs: by default each simulation job is sized
  to take about an hour (`recommended_events_per_job`). Leave it, unless a run
  timed out.

## The gun

- `pid`: PDG code (22 photon, 11 electron, 13 muon, 211 pi+, 2112 neutron, ...).
- `energy` (GeV) or `energy_range` `[min, max]` (uniform).
- `theta`/`theta_range`, `phi`/`phi_range`: degrees in the global ILD frame;
  `phi = 90` points up, at the top ECAL barrel stave. With `gun_from_ip`
  (the default) the particle flies from the IP and starts where that line
  crosses the stave's front face (y = 1804.7 mm), so both angles must be
  strictly between 0 and 180; theta of about 40-140 degrees keeps it on the
  barrel. `distribution`: spherical, angular, or surface (start points uniform
  over the face).

## Reading the particles

```python
import json
import numpy as np

data = np.load("/work/fasinate/<run_id>/particles.npz", allow_pickle=False)
offsets = data["event_offsets"]          # event i: offsets[i]:offsets[i + 1]
n_events = len(offsets) - 1
meta = json.loads(str(data["metadata"]))  # the request, seeds, software

# Per particle (flat): pfo_energy, pfo_px, pfo_py, pfo_pz, pfo_mass (GeV),
# pfo_type (Pandora's PDG code), pfo_charge
# Per event: true_pdg, true_energy, true_px, true_py, true_pz (GeV),
# true_vertex (n_events, 3) in mm, event_number

# Each particle's event, to select or sum by event
event_of = np.repeat(np.arange(n_events), np.diff(offsets))

# The reconstructed energy of each event (0 where it has no particles), and
# its ratio to the true energy
reco = np.bincount(event_of, weights=data["pfo_energy"], minlength=n_events)
ratio = reco / data["true_energy"]

# The photons of each event
photons = data["pfo_type"] == 22
photons_per_event = np.bincount(event_of[photons], minlength=n_events)

# The particles of event 7
start, stop = offsets[7], offsets[8]
types = data["pfo_type"][start:stop]
```

Sum by event with `np.bincount(event_of, weights=..., minlength=n_events)`
rather than `np.add.reduceat`, which mishandles events without particles.

For a resolution, prefer robust measures over the mean and the standard
deviation, which tails dominate: e.g. the mean and spread of the central 90%
of the events (mu90, sigma90), as the benchmark does.
