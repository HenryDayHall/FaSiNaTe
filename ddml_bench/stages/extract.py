"""The extract stage: the reconstructed particles of each reconstruction of
the scenarios in extract.scenarios, one task per reconstruction, as flat
arrays in an .npz file, particles/<scenario>/<simulator>/<name>.npz
(ddml_bench/layout.py).

No scenario of the benchmark is extracted by default (extract.scenarios is
empty), so the pipeline's runs have no tasks of this stage. The agent tool
(fasinate_mcp, docs/agent.md) extracts its own scenario, agent_gun: the
particles of a particle gun, simulated and reconstructed, for an agent to
analyse with numpy alone.

Each file has, for its reconstruction's events (an event's particles are
those from event_offsets[i] to event_offsets[i + 1]):

  event_offsets                                  (n_events + 1,) int64
  event_number                                   (n_events,) int64
  pfo_energy, pfo_px, pfo_py, pfo_pz, pfo_mass   (n_particles,) float32, GeV
  pfo_type                                       (n_particles,) int32, the PDG
                                                 code Pandora gives each
  pfo_charge                                     (n_particles,) float32
  true_pdg                                       (n_events,) int32
  true_energy, true_px, true_py, true_pz         (n_events,) float32, GeV
  true_vertex                                    (n_events, 3) float32, mm
  metadata                                       () str, JSON

The truth is each event's first MC particle of generator status 1, as the
observables take it (ddml_bench/measure.py): the particle gun's. A member a
file doesn't have is NaN (or 0 for the type), and the metadata says which.
Nothing is an object array, so np.load(path, allow_pickle=False) reads it.

With extract.delete_made_from, a reconstruction and its simulation are
deleted once their particles are written (their logs stay), unless an
observable measures the scenario too; the graph then leaves both out as not
needed (ddml_bench/graph.py), so they aren't made again.
"""

import json
import os
import sys

from .. import process
from ..layout import REC_SUFFIX, REC_SUFFIX_LCIO_ONLY
from .base import Stage, StageError, missing_modules

# What the npz files hold; a change to them is a new version
SCHEMA_VERSION = 1
# The files of a reconstruction beside its log, by their endings after its base
RECONSTRUCTION_ENDINGS = (REC_SUFFIX, REC_SUFFIX_LCIO_ONLY, "_AIDA.root", "_PfoAnalysis.root")
# The MC truth collection, by the names it can have (as in measure.py)
MC_COLLECTIONS = ("MCParticles", "MCParticle")


def say(message):
    print("extract: " + message, file=sys.stderr)


def settings_of(config, scenarios, disabled=()):
    """The extract section of the configuration, checked: {scenarios (those
    enabled of extract.scenarios), particle_collection, delete_made_from}."""
    section = config.get("extract") or {}
    names = section.get("scenarios") or []
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise StageError("extract.scenarios should be a list of scenarios, e.g. [agent_gun]")
    for name in names:
        if name not in scenarios and name not in disabled:
            raise StageError("extract.scenarios has %s, which the configuration has no scenario "
                             "of; it has: %s" % (name, ", ".join(list(scenarios) + list(disabled))))
    collection = section.get("particle_collection") or "PandoraPFOs"
    if not isinstance(collection, str):
        raise StageError("extract.particle_collection should be the name of a collection of "
                         "reconstructed particles, e.g. PandoraPFOs")
    delete = section.get("delete_made_from", True)
    if not isinstance(delete, bool):
        raise StageError("extract.delete_made_from should be true or false")
    return {"scenarios": [n for n in names if n in scenarios], "particle_collection": collection,
            "delete_made_from": delete}


class Extract(Stage):
    name = "extract"

    def add_tasks(self, graph):
        settings = graph.plan.get("extract") or {}
        scenarios = [group["scenario"] for group in graph.groups
                     if group["scenario"] in (settings.get("scenarios") or [])]
        if not scenarios:
            return
        plan = graph.plan
        simulators = dict((sim["name"], sim) for sim in
                          [plan["reference"], plan["second_geant4"]] + plan["models"])
        for (simulator, scenario), tasks in graph.reconstructions.items():
            if scenario not in scenarios:
                continue
            # (A scenario an observable measures needs its reconstructions)
            delete = settings["delete_made_from"] and scenario not in graph.measured
            for reconstruction in tasks:
                if reconstruction["input_file"] is None:
                    continue
                output = graph.layout.particles(scenario, simulator,
                                                reconstruction["input_file"],
                                                reconstruction["seed"])
                base = reconstruction["params"]["base"]
                identity = simulators.get(simulator) or {"name": simulator}
                graph.add(self.name, output, [reconstruction["key"]], scenario=scenario,
                          simulator=simulator, name=reconstruction["name"],
                          inputs=[reconstruction["output"]],
                          input_file=reconstruction["input_file"], seed=reconstruction["seed"],
                          params={"collection": settings["particle_collection"],
                                  "log": output[:-len(".npz")] + ".log",
                                  "delete": [base + ending for ending in RECONSTRUCTION_ENDINGS]
                                  + list(reconstruction["inputs"]) if delete else [],
                                  "simulator": dict((key, identity.get(key)) for key in (
                                      "name", "compact_file", "presets", "model_configs",
                                      "weights_md5", "description_sha256", "python")
                                      if key in identity),
                                  "data_dir": plan["data_dir"]})

    def check_environment(self, tasks):
        return missing_modules(("numpy", "uproot", "awkward"),
                               "extracting the reconstructed particles")

    def run(self, task):
        params = task["params"]
        reconstruction, output = task["inputs"][0], task["output"]
        if not os.path.isfile(reconstruction):
            raise StageError("%s isn't there to extract the particles of" % reconstruction)
        folder = os.path.dirname(output)
        os.makedirs(folder, exist_ok=True)
        partial = os.path.join(folder, ".%s.%s.%d.npz" % (os.path.basename(output)[:-4],
                                                          process.host(), os.getpid()))
        say("the particles of %s" % reconstruction)
        try:
            arrays, missing = read_particles(reconstruction, params["collection"])
        except StageError:
            raise
        except Exception as error:  # a file uproot can't read, ...
            raise StageError("reading %s failed: %s: %s"
                             % (reconstruction, type(error).__name__, error))
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "scenario": task["scenario"],
            "simulator": params.get("simulator"),
            "input": os.path.relpath(task["input_file"], params["data_dir"]),
            "simulation_seed": task["seed"],
            "reconstruction": os.path.relpath(reconstruction, params["data_dir"]),
            "collection": params["collection"],
            "missing_members": missing,
            "key4hep_release": os.environ.get("DDML_KEY4HEP_RELEASE"),
            "ddml_commit": os.environ.get("DDML_COMMIT"),
            "made": process.now(),
        }
        import numpy as np
        try:
            with open(partial, "wb") as stream:
                np.savez_compressed(stream, metadata=np.array(json.dumps(metadata)), **arrays)
            os.replace(partial, output)
        finally:
            process.remove(partial)
        with open(params["log"], "w") as stream:
            stream.write("# ddml-bench extract: %s on %s\n# input     %s\n# output    %s\n"
                         "# events    %d, particles %d%s\n# finished  %s\n"
                         % (task["simulator"], task["scenario"], reconstruction, output,
                            len(arrays["true_pdg"]), len(arrays["pfo_energy"]),
                            ", without %s" % ", ".join(missing) if missing else "",
                            process.now()))
        say("wrote %s: %d events, %d particles" % (output, len(arrays["true_pdg"]),
                                                   len(arrays["pfo_energy"])))
        deleted = [path for path in params.get("delete") or [] if os.path.isfile(path)]
        if deleted:
            process.remove(*deleted)
            say("deleted what they were extracted from: %s"
                % ", ".join(os.path.basename(path) for path in deleted))

    def describe(self, task):
        return "the particles of the %s reconstruction of %s" % (task["simulator"], task["name"])

    def label(self, task):
        return "%s %s/%s" % (task["simulator"], task["scenario"], task["name"])

    def job_name(self, task):
        return "extract-" + task["simulator"]

    def log_name(self, task):
        return [self.name, task["simulator"], task["scenario"], task["name"]]


def read_particles(path, collection):
    """({name: array} of the npz file, [the members the file didn't have])
    of a reconstruction's events."""
    import awkward as ak
    import numpy as np

    from ..measure import PDG_MEMBERS, Branches
    branches = Branches(path)
    try:
        start, stop = 0, branches.entries
        energy_name = collection + ".energy"
        if energy_name not in branches.keys:
            raise StageError("%s has no %s (does it have the collection %s?)"
                             % (path, energy_name, collection))
        energy = branches.jagged(energy_name, start, stop)
        counts = ak.to_numpy(ak.num(energy)).astype(np.int64)
        n_particles = int(counts.sum())
        missing = []

        def member(name, dtype, fill):
            full = "%s.%s" % (collection, name)
            if full not in branches.keys:
                missing.append(full)
                return np.full(n_particles, fill, dtype=dtype)
            return ak.to_numpy(ak.flatten(branches.jagged(full, start, stop))).astype(dtype)

        pdg_member = next((m for m in PDG_MEMBERS if "%s.%s" % (collection, m) in branches.keys),
                          PDG_MEMBERS[0])
        arrays = {
            "event_offsets": np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
            "pfo_energy": ak.to_numpy(ak.flatten(energy)).astype(np.float32),
            "pfo_px": member("momentum.x", np.float32, np.nan),
            "pfo_py": member("momentum.y", np.float32, np.nan),
            "pfo_pz": member("momentum.z", np.float32, np.nan),
            "pfo_mass": member("mass", np.float32, np.nan),
            "pfo_type": member(pdg_member, np.int32, 0),
            "pfo_charge": member("charge", np.float32, np.nan),
        }
        n_events = len(counts)
        if "EventHeader.eventNumber" in branches.keys:
            number = ak.firsts(branches.jagged("EventHeader.eventNumber", start, stop))
            arrays["event_number"] = ak.to_numpy(ak.fill_none(number, -1)).astype(np.int64)
        else:
            missing.append("EventHeader.eventNumber")
            arrays["event_number"] = np.arange(n_events, dtype=np.int64)

        # The truth: each event's first MC particle of generator status 1
        mc = next((name for name in MC_COLLECTIONS
                   if name + ".generatorStatus" in branches.keys), None)
        if mc is None:
            raise StageError("%s has no MC truth collection (%s with a generatorStatus)"
                             % (path, " or ".join(MC_COLLECTIONS)))
        primary = branches.jagged(mc + ".generatorStatus", start, stop) == 1

        def first(name, dtype, fill):
            if name not in branches.keys:
                missing.append(name)
                return np.full(n_events, fill, dtype=dtype)
            values = ak.firsts(branches.jagged(name, start, stop)[primary])
            return ak.to_numpy(ak.fill_none(values, fill)).astype(dtype)

        momentum = [first("%s.momentum.%s" % (mc, c), np.float64, np.nan) for c in "xyz"]
        mass = first(mc + ".mass", np.float64, np.nan)
        arrays.update(
            true_pdg=first(mc + ".PDG", np.int32, 0),
            true_px=momentum[0].astype(np.float32), true_py=momentum[1].astype(np.float32),
            true_pz=momentum[2].astype(np.float32),
            true_energy=np.sqrt(sum(p ** 2 for p in momentum)
                                + np.nan_to_num(mass) ** 2).astype(np.float32),
            true_vertex=np.stack([first("%s.vertex.%s" % (mc, c), np.float64, np.nan)
                                  for c in "xyz"], axis=1).astype(np.float32))
        return arrays, missing
    finally:
        branches.close()
