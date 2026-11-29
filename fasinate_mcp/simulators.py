"""What each simulator is, and how much of a request it covers.

Geant4 simulates everything. A model runs through DDML, which gives it only
the showers of its trigger: the particles it applies to, above an energy (10
GeV unless its description sets another, as DDML's presets do), entering the
calorimeter regions of its presets or configurations (barrel, endcap); Geant4
simulates the rest of the event, which therefore costs Geant4's time.
"""

import os

from ddml_bench import models as model_files

# DDML's presets trigger at this energy unless a configuration says otherwise
DEFAULT_TRIGGER_GEV = 10.0
# Geant4's names of particles, as DDML takes them, and their PDG codes
GEANT4_NAMES = {"gamma": 22, "e-": 11, "e+": -11, "mu-": 13, "mu+": -13, "pi+": 211,
                "pi-": -211, "kaon+": 321, "kaon-": -321, "kaon0L": 130, "neutron": 2112,
                "proton": 2212}


def _description(model):
    """The model's description, as read (None if it can't be)."""
    try:
        import yaml
        with open(os.path.join(model_files.MODELS_DIR, model["name"] + ".yaml")) as stream:
            data = yaml.safe_load(stream)
        return data if isinstance(data, dict) else None
    except Exception:  # unreadable: load_models() says why, where the plan is made
        return None


def trigger(model):
    """{pdg, min_energy_gev, regions, from}: what DDML gives the model, as
    far as its description says (its presets' own triggers aren't read)."""
    regions, energies = [], []
    configs = model.get("model_configs") or []
    names = list(model.get("presets") or []) + [c.get("preset") or "" for c in configs]
    for entry in configs:
        geometry = entry.get("geometry")
        if isinstance(geometry, str):
            names.append(geometry)
        triggers = entry.get("triggers")
        if isinstance(triggers, dict):
            energies += [float(v) for v in triggers.values()
                         if isinstance(v, (int, float)) and not isinstance(v, bool)]
    for name in names:
        upper = str(name).upper()
        for region in ("barrel", "endcap"):
            if region.upper() in upper and region not in regions:
                regions.append(region)
    pdg = sorted({GEANT4_NAMES[p] for p in model.get("particles") or [] if p in GEANT4_NAMES})
    return {"pdg": pdg, "min_energy_gev": min(energies) if energies else DEFAULT_TRIGGER_GEV,
            "regions": regions or ["barrel"],
            "from": "its configurations' triggers" if energies
            else "DDML's presets (%g GeV unless set)" % DEFAULT_TRIGGER_GEV}


def describe(plan, timing):
    """Geant4 and each model, for list_simulators(); timing is the timing
    table (estimate.TimingTable), for the energies each is timed at."""
    found = [{
        "name": "geant4",
        "kind": "geant4",
        "label": "Geant4",
        "detector": plan["reference"]["compact_file"],
        "covers": "every particle, everywhere: the full simulation, the reference",
        "timed_energies_gev": timing.energies("geant4"),
    }]
    for model in plan["models"]:
        data = _description(model) or {}
        info = trigger(model)
        found.append({
            "name": model["name"],
            "kind": "model",
            "label": model["label"],
            "representation": data.get("representation"),
            "fixed_at_training": data.get("fixed_at_training"),
            "context": data.get("context"),
            "trigger": info,
            "covers": "showers of PDG %s above %g GeV entering the ECAL %s; Geant4 simulates "
                      "the rest of each event (and, for most plugins, the ends of the barrel "
                      "and the joins between its staves)"
                      % (", ".join(str(p) for p in info["pdg"]) or "?", info["min_energy_gev"],
                         " and ".join(info["regions"])),
            "timed_energies_gev": timing.energies(model["name"]),
            "closure_of": (model.get("closure") or {}).get("of"),
        })
    return found


def coverage(request, model):
    """(fraction of the request's events whose particle the model is given,
    the mean energy of those, the mean energy of the rest), by the particle
    and the energy alone; the angles are noted apart (notes())."""
    from .request import energy_bounds
    info = trigger(model)
    low, high = energy_bounds(request)
    if request["pid"] not in info["pdg"]:
        return 0.0, None, (low + high) / 2
    threshold = info["min_energy_gev"]
    if low == high:
        return (1.0, low, None) if low >= threshold else (0.0, None, low)
    if threshold <= low:
        return 1.0, (low + high) / 2, None
    if threshold >= high:
        return 0.0, None, (low + high) / 2
    covered = (high - threshold) / (high - low)
    return covered, (threshold + high) / 2, (low + threshold) / 2


def notes(request, model):
    """What a model's description says about the request: outside its
    training ranges, or not what it was trained on."""
    from .request import energy_bounds
    found = []
    data = _description(model) or {}
    particle = ((data.get("fixed_at_training") or {}).get("particle") or {})
    if particle.get("pdg") is not None and particle.get("pdg") != request["pid"]:
        found.append("%s was trained on PDG %s, not %d: DDML gives it only the particles of its "
                     "trigger, so Geant4 simulates these" % (model["name"], particle.get("pdg"),
                                                               request["pid"]))
    context = data.get("context") or {}
    energy = (context.get("energy") or {}).get("training_range")
    low, high = energy_bounds(request)
    if isinstance(energy, list) and len(energy) == 2 and (low < energy[0] or high > energy[1]):
        found.append("energies of %g-%g GeV reach outside %s's training range, %g-%g GeV"
                     % (low, high, model["name"], energy[0], energy[1]))
    direction = (context.get("direction") or {}).get("training_range") or {}
    if direction.get("frame") == "global":
        for angle in ("theta", "phi"):
            trained = direction.get(angle)
            if not (isinstance(trained, list) and len(trained) == 2):
                continue
            asked = request.get(angle + "_range") or [request.get(angle)] * 2
            if None not in asked and (asked[0] < trained[0] or asked[1] > trained[1]):
                found.append("%s of %g-%g degrees reaches outside %s's training range, %g-%g "
                             "degrees (global frame)" % (angle, asked[0], asked[1],
                                                         model["name"], trained[0], trained[1]))
    return found
