"""How long a request takes: CPU hours, wall-clock hours, and how sure that is.

Each job is one single-threaded process (ddsim, k4run, the gun, the
extraction), and takes a fixed time (agent.estimate.fixed_s: the environment
and the program's start) plus a time per event times its events:

  simulate     the timing table (timing/summary.csv of paths.data_dir): each
               simulator's mean wall-clock time per event of each
               single-photon energy on the CPU nodes, which the slurm settings
               constrain the jobs to as well, fitted with a + b E and taken at
               the request's energy (the middle of a range, where a straight
               line's mean is). A model is given only its trigger's part of
               the request (simulators.coverage()), the rest costs Geant4's
               time. A model the table hasn't timed stands in for by
               low_cost.estimate's model; Geant4 untimed by
               agent.estimate.geant4_fallback.
  reconstruct  the reconstructions' logs of the single photons in
               paths.data_dir, each one's time (less the fixed time) over its
               events, fitted the same way; else low_cost.estimate's
               reconstruction_s (measured on single photons of 10-100 GeV).
  generate,    agent.estimate.per_event_s
  extract

The agent's own finished jobs are recorded (actuals.jsonl), and where some of
the same stage, simulator and particle were near the request's energy, the
median of their times per event is taken instead (calibrated): a short run of
a few events calibrates a request the table can't cost.

The confidence is the least sure of simulate's and reconstruct's: measured
(a photon at an energy timed), calibrated, interpolated (between the energies
timed), extrapolated (outside them, or directions unlike the timed ones), or
unknown (a particle never timed, which is costed as a photon of the same
energy, or no table at all). The band (low, high) widens with it.
"""

import csv
import json
import math
import os
import re

from .request import energy_bounds

CONFIDENCES = ("measured", "calibrated", "interpolated", "extrapolated", "unknown")
# The band of each confidence, as factors of the estimate (the measured and
# interpolated ones from the fit's spread instead)
BANDS = {"extrapolated": (1 / 1.5, 2.0), "unknown": (0.25, 4.0)}
# The stages of the pipeline, as the estimate names their times
STAGE_KIND = {"generate": "generate", "geant4": "simulate", "models": "simulate",
              "reconstruct": "reconstruct", "extract": "extract"}
_ENERGY = re.compile(r"(?:^|_)en(\d+(?:\.\d+)?)(?=_|$)")
_FINISHED = re.compile(r"^# finished .*, after (\d+) s")
_SAMPLE_EVENTS = re.compile(r"_n(\d+)(?=_|$)")


def worst(*confidences):
    return max((c for c in confidences if c), key=CONFIDENCES.index, default="measured")


def energy_of(name):
    found = _ENERGY.search(name)
    return float(found.group(1)) if found else None


class Fit(object):
    """Seconds per event, a + b E, of what was timed at some energies."""

    def __init__(self, points, source):
        # points: [(energy, seconds per event, its standard error)]
        self.source = source
        self.energies = sorted({e for e, _, _ in points})
        if len(self.energies) < 2:
            mean = sum(t for _, t, _ in points) / len(points)
            self.a, self.b = mean, 0.0
        else:
            weights = [1.0 / max(s, 0.02 * t, 1e-6) ** 2 for _, t, s in points]
            total = sum(weights)
            mean_e = sum(w * e for w, (e, _, _) in zip(weights, points)) / total
            mean_t = sum(w * t for w, (_, t, _) in zip(weights, points)) / total
            spread = sum(w * (e - mean_e) ** 2 for w, (e, _, _) in zip(weights, points))
            self.b = (sum(w * (e - mean_e) * (t - mean_t)
                          for w, (e, t, _) in zip(weights, points)) / spread) if spread else 0.0
            self.a = mean_t - self.b * mean_e
        self.floor = 0.2 * min(t for _, t, _ in points)
        residuals = [(t - self.at(e)) / self.at(e) for e, t, _ in points]
        errors = [s / t for _, t, s in points if t > 0]
        self.relative = max(math.sqrt(sum(r * r for r in residuals) / len(residuals)),
                            sum(errors) / len(errors) if errors else 0.0, 0.05)

    def at(self, energy):
        return max(self.a + self.b * energy, self.floor)

    def confidence(self, low, high):
        """measured, interpolated or extrapolated, for energies low to high."""
        if low == high and any(abs(e - low) <= 0.01 * max(e, 1e-9) for e in self.energies):
            return "measured"
        if self.energies[0] <= low and high <= self.energies[-1]:
            return "interpolated"
        return "extrapolated"

    def describe(self):
        return {"a_s": round(self.a, 6), "b_s_per_gev": round(self.b, 6),
                "energies_gev": self.energies, "from": self.source}


class TimingTable(object):
    """The single-photon rows of the timing table on the CPU nodes, read again
    when it changes."""

    def __init__(self, path, device="cpu", scenario="single_photon"):
        self.path, self.device, self.scenario = path, device, scenario
        self._stamp, self._fits, self._energies = None, {}, {}

    def _load(self):
        try:
            stamp = os.path.getmtime(self.path)
        except OSError:
            stamp = None
        if stamp == self._stamp:
            return
        self._stamp, self._fits, self._energies = stamp, {}, {}
        if stamp is None:
            return
        points = {}
        try:
            with open(self.path) as stream:
                for row in csv.DictReader(stream):
                    if row.get("device") != self.device or row.get("scenario") != self.scenario \
                            or (row.get("input") or "").startswith("all"):
                        continue
                    energy = energy_of(row.get("input") or "")
                    try:
                        mean = float(row.get("mean_s") or "nan")
                        sem = float(row.get("sem_s") or 0.0)
                    except ValueError:
                        continue
                    if energy is None or not mean > 0:
                        continue
                    points.setdefault(row.get("simulator"), []).append((energy, mean, sem))
        except (OSError, csv.Error):
            return
        for simulator, found in points.items():
            self._fits[simulator] = Fit(found, "the timing table, %s" % self.path)
            self._energies[simulator] = sorted({e for e, _, _ in found})

    def fit(self, simulator):
        self._load()
        return self._fits.get(simulator)

    def energies(self, simulator):
        self._load()
        return self._energies.get(simulator, [])

    @property
    def exists(self):
        return os.path.isfile(self.path)


class ReconstructionTimes(object):
    """Seconds per event of reconstructing single photons, from the logs of
    the benchmark's reconstructions (rec_output/single_photon/<simulator>/)."""

    def __init__(self, data_dir, events_per_input, fixed_s, scenario="single_photon"):
        self.folder = os.path.join(data_dir, "rec_output", scenario)
        self.events_per_input = events_per_input
        self.fixed_s = fixed_s
        self._stamp, self._fits = None, {}

    def _load(self):
        """Read the logs again when a simulator's folder changes."""
        try:
            simulators = sorted(os.listdir(self.folder))
            stamp = tuple((name, os.path.getmtime(os.path.join(self.folder, name)))
                          for name in simulators)
        except OSError:
            simulators, stamp = [], ()
        if stamp == self._stamp:
            return
        self._stamp, self._fits = stamp, {}
        for simulator in simulators:
            folder = os.path.join(self.folder, simulator)
            points = []
            for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
                if not name.endswith(".log") or name.startswith("."):
                    continue
                energy = energy_of(name)
                sample = _SAMPLE_EVENTS.search(name)
                events = int(sample.group(1)) if sample else self.events_per_input
                elapsed = _finished_after(os.path.join(folder, name))
                if energy is None or not events or elapsed is None:
                    continue
                points.append((energy, max(elapsed - self.fixed_s, 0.1 * elapsed) / events,
                               0.0))
            if points:
                self._fits[simulator] = Fit(points, "the reconstructions' logs in %s" % folder)

    def fit(self, simulator):
        self._load()
        return self._fits.get(simulator) or self._fits.get("geant4")


def _finished_after(path):
    """The seconds a task's log says it took ("# finished ..., after N s")."""
    try:
        with open(path, errors="replace") as stream:
            for line in stream:
                found = _FINISHED.match(line)
                if found:
                    return int(found.group(1))
    except OSError:
        pass
    return None


class Actuals(object):
    """The agent's finished jobs: what each took, against its estimate."""

    def __init__(self, path):
        self.path = path

    def record(self, entries):
        if not entries:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a") as stream:
            for entry in entries:
                stream.write(json.dumps(entry, sort_keys=True) + "\n")

    def entries(self):
        try:
            with open(self.path) as stream:
                lines = stream.read().splitlines()
        except OSError:
            return []
        found = []
        for line in lines:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict):
                found.append(entry)
        return found

    def per_event(self, kind, simulator, pid, energy):
        """(median seconds per event, relative spread, how many) of the jobs of
        this kind, simulator and particle within 20% of the energy, or None."""
        values = []
        for entry in self.entries():
            if entry.get("kind") != kind or entry.get("simulator") != simulator \
                    or entry.get("pid") != pid or not entry.get("events"):
                continue
            mean = entry.get("energy")
            if not isinstance(mean, (int, float)) or abs(mean - energy) > 0.2 * max(energy, 1e-9):
                continue
            seconds = entry.get("elapsed_s", 0) - entry.get("fixed_s", 0)
            values.append(max(seconds, 0.1 * entry.get("elapsed_s", 0)) / entry["events"])
        if not values:
            return None
        values.sort()
        middle = values[len(values) // 2] if len(values) % 2 else \
            (values[len(values) // 2 - 1] + values[len(values) // 2]) / 2
        spread = (values[-1] - values[0]) / (2 * middle) if middle > 0 else 0.0
        return middle, max(spread, 0.15), len(values)


class Rate(object):
    """Seconds per event of one stage of a request, with its band."""

    def __init__(self, seconds, confidence, source, relative=None, notes=()):
        self.seconds = seconds
        self.confidence = confidence
        self.source = source
        self.notes = list(notes)
        if confidence in BANDS:
            self.low, self.high = (seconds * f for f in BANDS[confidence])
        else:
            spread = 2 * (relative if relative is not None else 0.1)
            self.low, self.high = seconds * max(1 - spread, 0.2), seconds * (1 + spread)

    @staticmethod
    def mix(parts):
        """A rate of parts [(fraction, Rate)] of the events."""
        parts = [(f, r) for f, r in parts if f > 0]
        rate = Rate(sum(f * r.seconds for f, r in parts),
                    worst(*[r.confidence for _, r in parts]),
                    "; ".join("%.0f%%: %s" % (100 * f, r.source) for f, r in parts))
        rate.low = sum(f * r.low for f, r in parts)
        rate.high = sum(f * r.high for f, r in parts)
        rate.notes = [n for _, r in parts for n in r.notes]
        return rate


class Estimator(object):
    """The estimate of a request, from the timing table, the reconstructions'
    logs, the agent's finished jobs and the settings."""

    def __init__(self, settings):
        self.settings = settings
        self.timing = TimingTable(settings.timing_summary)
        single = ((settings.config.get("scenarios") or {}).get("single_photon") or {}).get(
            "input") or {}
        events = single.get("n_events")
        segments = single.get("segments") or 1
        self.reconstruction = ReconstructionTimes(
            settings.bench_data_dir, int(events // segments) if isinstance(events, int) else None,
            settings.fixed_s["reconstruct"])
        self.actuals = Actuals(settings.actuals_path)
        # The directions the timing benchmark's single photons have
        self.timed_theta = single.get("theta_min_max") or [43, 137]
        self.timed_phi = single.get("phi_min_max") or [79, 109]

    # Seconds per event of each stage

    def _directions_note(self, request):
        theta = request.get("theta_range") or [request.get("theta")] * 2
        phi = request.get("phi_range") or [request.get("phi")] * 2
        inside = (request["gun_from_ip"] and self.timed_theta[0] <= theta[0]
                  and theta[1] <= self.timed_theta[1] and self.timed_phi[0] <= phi[0]
                  and phi[1] <= self.timed_phi[1])
        if inside:
            return None
        return ("directions unlike the timed photons' (from the IP into the top barrel stave, "
                "theta %g-%g, phi %g-%g degrees)" % (tuple(self.timed_theta)
                                                     + tuple(self.timed_phi)))

    def _calibrated(self, kind, simulator, pid, energy):
        found = self.actuals.per_event(kind, simulator, pid, energy)
        if found is None:
            return None
        seconds, spread, count = found
        return Rate(seconds, "calibrated", "the median of %d earlier job(s) of the agent's "
                    "near %g GeV" % (count, energy), relative=spread)

    def _geant4(self, request, low, high):
        middle = (low + high) / 2
        pid = request["pid"]
        calibrated = self._calibrated("simulate", "geant4", pid, middle)
        if calibrated:
            return calibrated
        fit = self.timing.fit("geant4")
        if fit is None:
            a, b = self.settings.geant4_fallback
            return Rate(max(a + b * middle, 0.01), "unknown",
                        "agent.estimate.geant4_fallback (no Geant4 rows in %s)"
                        % self.settings.timing_summary)
        if pid != 22:
            return Rate(fit.at(middle), "unknown",
                        "Geant4's time for a photon of the same energy (%s); PDG %d was never "
                        "timed" % (fit.source, pid))
        confidence = fit.confidence(low, high)
        notes = []
        direction = self._directions_note(request)
        if direction:
            confidence = worst(confidence, "extrapolated")
            notes.append(direction)
        return Rate(fit.at(middle), confidence, fit.source, fit.relative, notes)

    def _model(self, model, request, low, high):
        middle = (low + high) / 2
        calibrated = self._calibrated("simulate", model["name"], request["pid"], middle)
        if calibrated:
            return calibrated
        fit = self.timing.fit(model["name"])
        notes = []
        if fit is None and self.settings.stand_in_model:
            fit = self.timing.fit(self.settings.stand_in_model)
            if fit is not None:
                notes.append("%s isn't in the timing table; %s's times stand in for it"
                             % (model["name"], self.settings.stand_in_model))
        if fit is None:
            seconds = self.settings.stand_in_simulation_s or 0.1
            return Rate(seconds, "extrapolated", "low_cost.estimate.simulation_s.single_photon "
                        "(%s untimed)" % model["name"], notes=notes)
        confidence = fit.confidence(low, high)
        if notes:
            confidence = worst(confidence, "extrapolated")
        direction = self._directions_note(request)
        if direction:
            confidence = worst(confidence, "extrapolated")
            notes.append(direction)
        return Rate(fit.at(middle), confidence, fit.source, fit.relative, notes)

    def simulation_rate(self, request, simulator):
        """(Rate, model coverage or None)."""
        low, high = energy_bounds(request)
        if simulator["name"] == "geant4":
            return self._geant4(request, low, high), None
        from .simulators import coverage
        covered, covered_energy, other_energy = coverage(request, simulator)
        parts = []
        if covered > 0:
            if low == high:
                range_low = range_high = covered_energy
            else:
                range_low, range_high = max(low, 2 * covered_energy - high), high
            parts.append((covered, self._model(simulator, request, range_low, range_high)))
        if covered < 1:
            if low == high:
                range_low = range_high = other_energy
            else:
                range_low, range_high = low, min(high, 2 * other_energy - low)
            parts.append((1 - covered, self._geant4(request, range_low, range_high)))
        rate = Rate.mix(parts)
        return rate, {"fraction_to_model": round(covered, 4),
                      "rest_to_geant4": round(1 - covered, 4)}

    def reconstruction_rate(self, request, simulator):
        low, high = energy_bounds(request)
        middle = (low + high) / 2
        calibrated = self._calibrated("reconstruct", simulator["name"], request["pid"], middle)
        if calibrated:
            return calibrated
        fit = self.reconstruction.fit(simulator["name"])
        if fit is None:
            # (Measured on single photons of 10-100 GeV, on the same nodes)
            seconds = self.settings.reconstruction_s or 0.3
            return Rate(seconds, "unknown" if request["pid"] != 22 else "interpolated",
                        "low_cost.estimate.reconstruction_s.single_photon (no reconstruction "
                        "logs in %s)" % self.reconstruction.folder, relative=0.25)
        if request["pid"] != 22:
            return Rate(fit.at(middle), "unknown", "%s, for photons; PDG %d was never "
                        "reconstructed here" % (fit.source, request["pid"]))
        return Rate(fit.at(middle), fit.confidence(low, high), fit.source, fit.relative)

    def rates(self, request, simulator):
        """{kind: Rate} of the request's stages, and the model's coverage."""
        simulation, coverage = self.simulation_rate(request, simulator)
        settings = self.settings
        return {"generate": Rate(settings.per_event_s["generate"], "measured",
                                 "agent.estimate.per_event_s"),
                "simulate": simulation,
                "reconstruct": self.reconstruction_rate(request, simulator),
                "extract": Rate(settings.per_event_s["extract"], "measured",
                                "agent.estimate.per_event_s")}, coverage

    # A request's segments, and the cost of its jobs

    def segments(self, request, rates):
        """How many segments the request's events go in: as many as its
        events_per_job makes, or else each simulation of about
        agent.segment_hours, in at most agent.lanes of them."""
        from .request import segments_of
        if request.get("events_per_job"):
            return max(1, min(segments_of(request["n_events"], request["events_per_job"]),
                              request["n_events"]))
        hours = request["n_events"] * rates["simulate"].seconds / 3600.0
        wanted = int(math.ceil(hours / self.settings.segment_hours)) if hours > 0 else 1
        return max(1, min(wanted, self.settings.lanes, request["n_events"]))

    def recommended_events_per_job(self, rates):
        """The events of a simulation of about agent.segment_hours."""
        seconds = self.settings.segment_hours * 3600.0
        return max(int(seconds // max(rates["simulate"].seconds, 1e-6)), 1)

    def job_seconds(self, kind, rates, events, which="seconds"):
        rate = rates[kind]
        return self.settings.fixed_s[kind] + events * getattr(rate, which)

    def fresh_cost(self, request, rates, n_events):
        """(CPU seconds, jobs) of the request with n_events, none of it made."""
        changed = dict(request, n_events=n_events)
        segments = self.segments(changed, rates)
        seconds = sum(segments * self.settings.fixed_s[kind] + n_events * rate.seconds
                      for kind, rate in rates.items())
        return seconds, 4 * segments

    def max_events(self, request, rates, cpu_seconds, jobs):
        """The most events of the request (made afresh) within cpu_seconds and
        jobs, or 0."""
        def fits(n):
            seconds, count = self.fresh_cost(request, rates, n)
            return seconds <= cpu_seconds and count <= jobs
        top = self.settings.max_events or 10 ** 7
        if not fits(1):
            return 0
        low, high = 1, top
        if fits(high):
            return high
        while high - low > 1:
            middle = (low + high) // 2
            if fits(middle):
                low = middle
            else:
                high = middle
        return low


def time_limit(seconds, settings, stage_limit=None):
    """A job's --time: its estimate times the margin, at least
    min_time_minutes, at most the stage's own limit; as slurm writes it."""
    limit = max(seconds * settings.margin, settings.min_time_minutes * 60)
    if stage_limit:
        limit = min(limit, stage_limit)
    minutes = int(math.ceil(limit / 60.0))
    days, minutes = divmod(minutes, 24 * 60)
    hours, minutes = divmod(minutes, 60)
    text = "%02d:%02d:00" % (hours, minutes)
    return ("%d-%s" % (days, text) if days else text), minutes * 60 + hours * 3600 + days * 86400


def slurm_seconds(text):
    """Seconds of a slurm duration: [D-]HH:MM:SS, MM:SS, or minutes."""
    if text in (None, "", "UNLIMITED", "INVALID", "NOT_SET"):
        return None
    text = str(text).strip()
    try:
        if "-" in text:
            # days-hours[:minutes[:seconds]]
            first, rest = text.split("-", 1)
            hours, minutes, seconds = ([int(p) for p in rest.split(":")] + [0, 0])[:3]
            return ((int(first) * 24 + hours) * 60 + minutes) * 60 + seconds
        parts = [int(p) for p in text.split(":")]
    except ValueError:
        return None
    if len(parts) == 1:  # minutes
        return parts[0] * 60
    if len(parts) == 2:  # minutes:seconds
        return parts[0] * 60 + parts[1]
    hours, minutes, seconds = parts[:3]
    return (hours * 60 + minutes) * 60 + seconds
