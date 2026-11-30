"""What each simulator is, and how much of a request it covers.

Geant4 simulates everything. A model runs through DDML, which gives it only
the showers of its trigger: the particles it applies to, above an energy (10
GeV unless its description sets another, as DDML's presets do), entering the
calorimeter regions of its presets or configurations (barrel, endcap); Geant4
simulates the rest of the event, which therefore costs Geant4's time.
"""

import math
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


def describe(plan, timing, settings):
    """Geant4 and each model, for list_simulators(); timing is the timing
    table (estimate.TimingTable), for the energies each is timed at."""
    found = [{
        "name": "geant4",
        "kind": "geant4",
        "label": "Geant4",
        "detector": plan["reference"]["compact_file"],
        "covers": "every particle, everywhere: the full simulation, the reference",
        "timed_energies_gev": timing.energies("geant4"),
        "validity": validity(plan["reference"], settings),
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
            "validity": validity(model, settings),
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


def validity(simulator, settings):
    """The box a simulator is valid in, as data: for a model, the particle
    and the ranges of energy and direction it was trained on (its
    description's fixed_at_training and context), and its trigger; for
    Geant4, the gun's own limits."""
    if simulator["name"] == "geant4":
        return {"source": "the gun's limits (Geant4 is valid everywhere)",
                "pdg": list(settings.allowed_pdg), "energy_gev": [0.0, settings.max_energy_gev],
                "direction": {"frame": "global", "theta_deg": [0.0, 180.0],
                              "phi_deg": [0.0, 180.0], "phi_deg_without_gun_from_ip":
                              [-360.0, 360.0]}}
    data = _description(simulator) or {}
    particle = (data.get("fixed_at_training") or {}).get("particle") or {}
    context = data.get("context") or {}
    energy = (context.get("energy") or {}).get("training_range")
    direction = (context.get("direction") or {}).get("training_range") or {}
    box = {"source": "%s's description: fixed_at_training and context's training ranges"
                     % simulator["name"],
           "pdg": [particle["pdg"]] if particle.get("pdg") is not None else None,
           "energy_gev": _pair(energy),
           "trigger": trigger(simulator)}
    if direction:
        frame = direction.get("frame")
        box["direction"] = {"frame": frame, "theta_deg": _pair(direction.get("theta")),
                            "phi_deg": _pair(direction.get("phi"))}
        if frame == "local":
            box["direction"]["meaning"] = (
                "theta is the angle to the normal of the calorimeter's face it enters; for "
                "the gun's top barrel stave, the angle to +y (checked as that)")
    return dict((k, v) for k, v in box.items() if v is not None)


def _pair(value):
    if isinstance(value, list) and len(value) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        return [float(value[0]), float(value[1])]
    return None


def _angles(request, angle):
    """The request's range of an angle (degrees), the same for a fixed one."""
    found = request.get(angle + "_range") or [request.get(angle)] * 2
    return None if None in found else [float(found[0]), float(found[1])]


def _incidence(request):
    """[min, max] of the angle (degrees) between the gun's directions and +y,
    the normal of the top barrel stave it fires at: the local frame's theta."""
    theta, phi = _angles(request, "theta"), _angles(request, "phi")
    if theta is None or phi is None:
        return None
    steps = 60

    def points(low, high):
        found = [low + (high - low) * i / steps for i in range(steps + 1)]
        return found + [90.0] if low < 90.0 < high else found

    cosines = [math.sin(math.radians(t)) * math.sin(math.radians(p))
               for t in points(*theta) for p in points(*phi)]
    return [math.degrees(math.acos(max(min(max(cosines), 1.0), -1.0))),
            math.degrees(math.acos(max(min(min(cosines), 1.0), -1.0)))]


def outside(request, simulator, settings):
    """Where the request leaves the simulator's box (validity()): a list of
    {quantity, asked, valid}, empty if it doesn't (as for Geant4, whose box
    is the gun's own limits, which the request was checked against)."""
    from .request import energy_bounds
    if simulator["name"] == "geant4":
        return []
    box = validity(simulator, settings)
    found = []
    if box.get("pdg") is not None and request["pid"] not in box["pdg"]:
        found.append({"quantity": "pdg", "asked": request["pid"], "valid": box["pdg"],
                      "means": "DDML gives the model only the particles of its trigger, so "
                               "Geant4 simulates these"})
    energy = box.get("energy_gev")
    low, high = energy_bounds(request)
    if energy and (low < energy[0] or high > energy[1]):
        found.append({"quantity": "energy_gev", "asked": [low, high], "valid": energy})
    direction = box.get("direction") or {}
    if direction.get("frame") == "global":
        for angle in ("theta", "phi"):
            valid, asked = direction.get(angle + "_deg"), _angles(request, angle)
            if valid and asked and (asked[0] < valid[0] or asked[1] > valid[1]):
                found.append({"quantity": angle + "_deg", "frame": "global", "asked": asked,
                              "valid": valid})
    elif direction.get("frame") == "local" and direction.get("theta_deg"):
        valid, asked = direction["theta_deg"], _incidence(request)
        if asked and (asked[0] < valid[0] or asked[1] > valid[1]):
            found.append({"quantity": "theta_deg", "frame": "local (incidence on the top "
                          "barrel stave)", "asked": [round(a, 2) for a in asked],
                          "valid": valid})
    return found


def notes(request, model, settings):
    """What a model's description says about the request, in words: where it
    leaves its training ranges, or isn't what it was trained on."""
    found = []
    for item in outside(request, model, settings):
        if item["quantity"] == "pdg":
            found.append("%s was trained on PDG %s, not %d: %s" % (
                model["name"], ", ".join(str(p) for p in item["valid"]), item["asked"],
                item["means"]))
        else:
            unit = "GeV" if item["quantity"] == "energy_gev" else "degrees"
            found.append("%s of %g-%g %s reaches outside %s's training range, %g-%g %s%s" % (
                item["quantity"].rsplit("_", 1)[0], item["asked"][0], item["asked"][1], unit,
                model["name"], item["valid"][0], item["valid"][1], unit,
                " (%s frame)" % item["frame"] if "frame" in item else ""))
    return found
