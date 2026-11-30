"""A particle gun as the agent asks for it: checked, normalised, named by its
run_id, and written out as the run's configuration.

The options are those of ILD_Particle_Gun.py: pid; energy or energy_range
(GeV); theta or theta_range, phi or phi_range (degrees, in the global ILD
frame); distribution (spherical, angular or surface); gun_from_ip; n_events;
seed; and simulator, geant4 or a model of models/; and, of the pipeline,
events_per_job, the most events a job of the request may have (by default the
server splits the events so that each simulation takes about
agent.segment_hours, in at most agent.lanes jobs a stage). They reach the pipeline
only as typed values in the run's configuration (YAML), never in a shell
command.

The run_id is a hash of the normalised request and of what the simulator and
the software are (the model's sha256 sums, the pins of Key4hep, DDML and
ILDConfig), so the same request with the same software is the same run, and
finds what it made before.
"""

import hashlib
import json

# The gun's own defaults (ILD_Particle_Gun.py)
DEFAULTS = {"theta": 90.0, "phi": 90.0, "distribution": "spherical", "gun_from_ip": True,
            "seed": 0}
DISTRIBUTIONS = ("spherical", "angular", "surface")
FIELDS = ("pid", "energy", "energy_range", "theta", "theta_range", "phi", "phi_range",
          "distribution", "gun_from_ip", "n_events", "seed", "simulator", "events_per_job")
# The jobs of each segment of a request (generate, simulate, reconstruct, extract)
JOBS_PER_SEGMENT = 4
# Masses (GeV) of the particles the gun may fire, to check the energies
# against: the gun needs energies above them
MASSES = {22: 0.0, 11: 0.000511, 13: 0.10566, 211: 0.13957, 321: 0.49368, 130: 0.49761,
          2112: 0.93957, 2212: 0.93827, 111: 0.13498, 310: 0.49761, 3122: 1.11568}
# The scenario of the agent's guns (configs/default.yaml), and the others,
# which a run's configuration disables
SCENARIO = "agent_gun"
# The seeds: ddsim's is the gun's plus 1, below the second Geant4 sample's
# offset (ddml_bench/layout.py)
MAX_SEED = 999998
# The version of what a run makes, part of its run_id
FORMAT = 1


class RequestError(Exception):
    pass


def _number(raw, key, low=None, high=None, strict_low=False, strict_high=False):
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RequestError("%s should be a number, not %r" % (key, value))
    value = float(value)
    if value != value:  # NaN
        raise RequestError("%s is not a number" % key)
    if low is not None and (value < low or (strict_low and value == low)):
        raise RequestError("%s should be %s %g, not %g" % (
            key, "above" if strict_low else "at least", low, value))
    if high is not None and (value > high or (strict_high and value == high)):
        raise RequestError("%s should be %s %g, not %g" % (
            key, "below" if strict_high else "at most", high, value))
    return value


def _range(raw, key, low=None, high=None, strict=False):
    value = raw.get(key)
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise RequestError("%s should be [min, max], not %r" % (key, value))
    pair = {key + "[0]": value[0], key + "[1]": value[1]}
    first = _number(pair, key + "[0]", low, high, strict, strict)
    second = _number(pair, key + "[1]", low, high, strict, strict)
    if not first < second:
        raise RequestError("%s should be [min, max] with min below max, not %r" % (key, value))
    return [first, second]


def _whole(raw, key, low, high=None):
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int) and not (
            isinstance(value, float) and value.is_integer()):
        raise RequestError("%s should be a whole number, not %r" % (key, value))
    value = int(value)
    if value < low or (high is not None and value > high):
        raise RequestError("%s should be from %d to %s, not %d"
                           % (key, low, "any" if high is None else high, value))
    return value


def normalise(raw, settings, simulators):
    """The request checked, with the gun's defaults where it leaves an option
    out, as a dict of the FIELDS it has; simulators are the names that can
    simulate it. Raises RequestError."""
    if not isinstance(raw, dict):
        raise RequestError("a request is a set of the gun's options")
    raw = dict((key, value) for key, value in raw.items() if value is not None)
    unknown = sorted(set(raw) - set(FIELDS))
    if unknown:
        raise RequestError("there's no option %s; the gun's options are: %s"
                           % (", ".join(unknown), ", ".join(FIELDS)))
    found = {}
    simulator = raw.get("simulator", "geant4")
    if simulator not in simulators:
        raise RequestError("there's no simulator %r; list_simulators() has them: %s"
                           % (simulator, ", ".join(simulators)))
    found["simulator"] = simulator
    if "pid" not in raw:
        raise RequestError("pid, the PDG code of the particle, is needed (22 for a photon)")
    pid = _whole(raw, "pid", -10 ** 9)
    if pid not in settings.allowed_pdg:
        raise RequestError("the gun may fire the particles %s (agent.allowed_pdg), not %d"
                           % (", ".join(str(p) for p in settings.allowed_pdg), pid))
    found["pid"] = pid
    mass = MASSES.get(abs(pid), 0.0)

    # The energy: fixed, or a uniform range
    if ("energy" in raw) == ("energy_range" in raw):
        raise RequestError("give energy (GeV) or energy_range ([min, max] GeV), one of them")
    if "energy" in raw:
        found["energy"] = _number(raw, "energy", mass, settings.max_energy_gev, strict_low=True)
    else:
        found["energy_range"] = _range(raw, "energy_range", mass, settings.max_energy_gev,
                                       strict=True)

    # The direction
    gun_from_ip = raw.get("gun_from_ip", DEFAULTS["gun_from_ip"])
    if not isinstance(gun_from_ip, bool):
        raise RequestError("gun_from_ip should be true or false")
    found["gun_from_ip"] = gun_from_ip
    for angle in ("theta", "phi"):
        if angle in raw and angle + "_range" in raw:
            raise RequestError("give %s or %s_range, not both" % (angle, angle))
        # With gun_from_ip, the gun starts where the direction from the IP
        # crosses the plane of the top barrel stave, which needs an upward
        # direction: theta and phi strictly between 0 and 180
        low, high = (0.0, 180.0) if angle == "theta" or gun_from_ip else (-360.0, 360.0)
        strict = gun_from_ip
        if angle + "_range" in raw:
            found[angle + "_range"] = _range(raw, angle + "_range", low, high, strict)
        else:
            if angle in raw:
                found[angle] = _number(raw, angle, low, high, strict, strict)
            else:
                found[angle] = DEFAULTS[angle]
    distribution = raw.get("distribution", DEFAULTS["distribution"])
    if distribution not in DISTRIBUTIONS:
        raise RequestError("distribution should be one of %s, not %r"
                           % (", ".join(DISTRIBUTIONS), distribution))
    if distribution == "surface" and not gun_from_ip:
        raise RequestError("the surface distribution needs gun_from_ip")
    found["distribution"] = distribution

    if "n_events" not in raw:
        raise RequestError("n_events is needed (time_estimate_gun says what a number costs)")
    found["n_events"] = _whole(raw, "n_events", 1, settings.max_events or 10 ** 7)
    found["seed"] = _whole(raw, "seed", 0, MAX_SEED) if "seed" in raw else DEFAULTS["seed"]
    if "events_per_job" in raw:
        # (Part of the run, as the jobs' files are named after their segments)
        per_job = _whole(raw, "events_per_job", 1, 10 ** 7)
        most = max_segments(settings)
        if segments_of(found["n_events"], per_job) > most:
            raise RequestError(
                "events_per_job of %d splits %d events into %d jobs a stage, and the queue "
                "takes %d jobs of the agent's (%d a segment), so at most %d segments: give "
                "events_per_job of at least %d" % (
                    per_job, found["n_events"], segments_of(found["n_events"], per_job),
                    settings.max_queued_jobs, JOBS_PER_SEGMENT, most,
                    -(-found["n_events"] // most)))
        found["events_per_job"] = per_job
    return dict((key, found[key]) for key in FIELDS if key in found)


def segments_of(n_events, per_job):
    return -(-n_events // per_job)


def max_segments(settings):
    """The most segments a request may have: as many as the queue's cap takes."""
    return max(settings.max_queued_jobs // JOBS_PER_SEGMENT, 1)


def energy_bounds(request):
    """(min, max) of the request's energies, the same for a fixed one."""
    if "energy" in request:
        return request["energy"], request["energy"]
    return tuple(request["energy_range"])


def simulation_seed(request):
    return request["seed"] + 1


def software(settings, simulator):
    """What, beyond the request, decides what a run makes."""
    config = settings.config
    identity = dict((key, simulator.get(key)) for key in (
        "name", "compact_file", "presets", "model_configs", "weights_md5",
        "description_sha256") if key in simulator)
    identity["python"] = dict((module, code.get("sha256")) for module, code in
                              sorted((simulator.get("python") or {}).items()))
    ildconfig = config["detector_configs"]["ildconfig"]
    return {"format": FORMAT, "simulator": identity,
            "key4hep": config["key4hep"].get("release"), "ddml": config["ddml"].get("commit"),
            "ildconfig": ildconfig.get("commit"),
            "reconstruction": config["reconstruction"].get("extra_args"),
            "extract": config.get("extract", {}).get("particle_collection")}


def run_id(request, settings, simulator):
    text = json.dumps({"request": request, "software": software(settings, simulator)},
                      sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def is_run_id(text):
    return isinstance(text, str) and len(text) == 16 and all(c in "0123456789abcdef"
                                                             for c in text)


def configuration(request, data_dir, segments, scenarios):
    """The run's configuration, over the others (FASINATE_CONFIG): its data
    folder, its gun as the scenario agent_gun, every other scenario disabled,
    its particles extracted, and nothing fetched."""
    gun = {"pid": request["pid"], "n_events": request["n_events"], "seed": request["seed"],
           "gun_from_ip": request["gun_from_ip"], "distribution": request["distribution"],
           "segments": segments}
    for quantity in ("energy", "theta", "phi"):
        gun[quantity] = request.get(quantity)
        gun[quantity + "_min_max"] = request.get(quantity + "_range")
    others = dict((name, {"enabled": False}) for name in scenarios if name != SCENARIO)
    others[SCENARIO] = {"enabled": True, "input": gun,
                        "simulation_seeds": [simulation_seed(request)]}
    return {"paths": {"data_dir": data_dir}, "scenarios": others,
            "extract": {"scenarios": [SCENARIO], "delete_made_from": True},
            "published": {"enabled": False}}
