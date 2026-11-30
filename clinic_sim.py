"""
SEEM3410 Team Project
Discrete-event simulation of a university health-centre walk-in clinic.

Model summary
-------------
Patients arrive as walk-ins (time-varying Poisson), advance bookings, or
same-day bookings.  They check in, queue for triage, queue for a physician
consultation, optionally go to diagnostics and return for a second
consultation, then leave.  Patients may abandon a queue (LWBS).

Resources: triage nurse(s), physicians, examination rooms, laboratory technician.
Decision levers: A same-day booking quota, B peak triage staffing,
C physician shift schedule.  Follow-up lever D: consultation queue discipline.

All times are minutes after midnight.  The clinic opens at 08:30 and stops
accepting walk-ins at 18:00.
"""

from __future__ import annotations

import heapq
import math
import random
from bisect import bisect_right

# --------------------------------------------------------------------------
# Calendar
# --------------------------------------------------------------------------
OPEN = 510          # 08:30
DOOR_CLOSE = 1080   # 18:00, no new walk-ins after this time
HARD_STOP = 1170    # 19:30, any patient still waiting is closed out

# --------------------------------------------------------------------------
# Staffing and cost parameters (HKD)
# --------------------------------------------------------------------------
PHYS_RATE_MIN = 1050.0 / 60.0      # regular physician cost per minute
NURSE_RATE_MIN = 420.0 / 60.0
LAB_RATE_MIN = 360.0 / 60.0
CLERK_RATE_MIN = 260.0 / 60.0
OT_MULTIPLIER = 1.5

PHYS_SHIFT_MIN = 480               # 8 h paid shift
OT_START_WINDOW = 60               # may start a patient up to 60 min after shift end
BREAK_LEN = 30

N_ROOMS = 5

# --------------------------------------------------------------------------
# Demand and service parameters
# --------------------------------------------------------------------------
BASE_DEMAND = 116                  # patients requesting care on a normal day
DOW_MULT = {0: 1.15, 1: 1.06, 2: 1.00, 3: 0.98, 4: 0.90}   # Mon..Fri

ADVANCE_SHARE = 0.45               # share of demand that books days ahead
SAME_DAY_ELIGIBLE = 0.30           # share that would take a same-day slot if offered
BOOKABLE_SLOTS = 87                # bookable consultation slots per day (0.75 x demand)

# walk-in arrival profile, 30-minute bins 08:30-18:00
WALK_PROFILE = [6, 14, 16, 15, 13, 11, 9, 7, 5, 6, 7, 8, 8, 7, 8, 9, 8, 6, 4]
# advance-appointment profile, 30-minute bins 08:30-17:30
ADV_PROFILE = [10, 16, 18, 16, 14, 12, 10, 8, 6, 7, 8, 8, 7, 6, 5, 4, 3, 2]
# same-day appointment profile, 30-minute bins 08:30-17:30 (flatter than advance)
SD_PROFILE = [1, 3, 5, 6, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 5, 4, 3, 2]

ACUITY_P = (0.15, 0.45, 0.40)      # urgent, semi-urgent, routine
ACUITY_NAME = ("urgent", "semi-urgent", "routine")

# gamma service times: (mean, sd) by acuity
TRIAGE_MS = ((2.8, 1.0), (3.8, 1.2), (4.5, 1.5))
CONSULT_MS = ((16.0, 5.0), (14.0, 5.0), (11.0, 4.0))
DIAG_P = (0.45, 0.25, 0.15)
LAB_MS = (12.0, 4.0)
TURN_MS = (20.0, 6.0)
SECOND_MS = (6.0, 2.0)
CLEAN_MS = (3.0, 1.0)
CHECKIN_MS = (3.0, 1.2)

# patience mixture: (prob. impatient, mean impatient, mean patient)
PATIENCE = ((0.04, 60.0, 300.0), (0.10, 35.0, 300.0), (0.18, 25.0, 300.0))

NOSHOW_ADV = 0.12
NOSHOW_SD = 0.05
LATE_MEAN, LATE_SD = -3.0, 8.0
LATE_LO, LATE_HI = -30.0, 40.0

# physician shift plans: list of (start offset from OPEN, number of physicians)
SHIFT_PLANS = {
    "standard": [(30, 4)],                       # 09:00-17:00
    "early":    [(0, 4)],                        # 08:30-16:30
    "split30":  [(0, 2), (30, 2)],               # 2 x 08:30, 2 x 09:00
    "split45":  [(0, 2), (45, 2)],               # 2 x 08:30, 2 x 09:15
    "split":    [(0, 2), (60, 2)],               # 2 x 08:30, 2 x 09:30
    "stagger":  [(0, 2), (90, 2)],               # 2 x 08:30, 2 x 10:00  (lever C)
    "late":     [(90, 4)],                       # 10:00-18:00
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def gamma_params(mean: float, sd: float) -> tuple[float, float]:
    """Return (shape, scale) for a gamma with the requested mean and sd."""
    shape = (mean / sd) ** 2
    return shape, mean / shape


def gamma_draw(rng: random.Random, mean: float, sd: float) -> float:
    k, theta = gamma_params(mean, sd)
    return rng.gammavariate(k, theta)


def lognormal_draw(rng: random.Random, mean: float, cv: float) -> float:
    sigma2 = math.log(1.0 + cv * cv)
    mu = math.log(mean) - 0.5 * sigma2
    return rng.lognormvariate(mu, math.sqrt(sigma2))


def truncated_normal(rng: random.Random, mu: float, sigma: float,
                     lo: float, hi: float) -> float:
    for _ in range(20):
        x = rng.gauss(mu, sigma)
        if lo <= x <= hi:
            return x
    return min(max(mu, lo), hi)


class PiecewiseDensity:
    """Piecewise-constant density on 30-minute bins, sampled by inverse CDF."""

    def __init__(self, weights, start=OPEN, bin_width=30.0):
        self.start = start
        self.bin_width = bin_width
        self.grid = []
        cdf = []
        total = 0.0
        for i, w in enumerate(weights):
            for m in range(int(bin_width)):
                total += w
                self.grid.append(start + i * bin_width + m)
                cdf.append(total)
        self.total = total
        self.cdf = [c / total for c in cdf]

    def sample(self, u: float) -> float:
        idx = bisect_right(self.cdf, u)
        if idx >= len(self.grid):
            idx = len(self.grid) - 1
        return self.grid[idx] + 0.5


WALK_DENS = PiecewiseDensity(WALK_PROFILE)
ADV_DENS = PiecewiseDensity(ADV_PROFILE)
SD_DENS = PiecewiseDensity(SD_PROFILE)


# --------------------------------------------------------------------------
# Patient
# --------------------------------------------------------------------------
class Patient:
    __slots__ = (
        "pid", "acuity", "channel", "slot", "arrival", "noshow", "lateness",
        "reg", "triage", "consult", "diag", "lab", "turn", "second", "clean",
        "pat1", "pat2", "state", "qtime", "wait_dd", "wait_consult", "wait_triage",
        "visit_time", "diag_done", "served", "phys", "room", "u_arr",
        "urgent_luck", "depart", "qtoken",
    )

    def __init__(self):
        self.state = "new"
        self.served = False
        self.diag_done = False
        self.wait_dd = None
        self.wait_triage = None
        self.wait_consult = None
        self.visit_time = None
        self.qtime = None
        self.depart = None


def build_roster(seed: int, dow: int, cfg: dict) -> list[Patient]:
    """Generate the day's demand with scenario-independent random draws.

    The same seed and day produce identical patient attributes in every
    scenario, so scenarios are compared on common random numbers.
    """
    rng = random.Random(seed)
    if cfg.get("stationary"):
        n = int(round(cfg["stationary_lambda"] * cfg.get("horizon_min", 600.0) / 60.0))
        pats = []
        for i in range(n):
            p = Patient()
            p.pid = i
            p.acuity = 1
            p.channel = "walkin"
            p.slot = None
            p.noshow = False
            p.lateness = 0.0
            p.reg = 0.0
            p.triage = 0.0
            p.consult = rng.expovariate(1.0 / cfg["stationary_mean_service"])
            p.diag = False
            p.lab = p.turn = p.second = 0.0
            p.clean = 0.0
            p.pat1 = p.pat2 = 1e9
            p.urgent_luck = False
            p.arrival = OPEN + rng.random() * cfg.get("horizon_min", 600.0)
            p.u_arr = 0.0
            pats.append(p)
        return pats

    sigma2 = math.log(1.0 + 0.12 ** 2)
    mult = rng.lognormvariate(-0.5 * sigma2, math.sqrt(sigma2))
    mult = min(max(mult, 0.70), 1.35)
    n = int(round(BASE_DEMAND * DOW_MULT[dow] * mult * cfg.get("demand_scale", 1.0)))

    # The same-day quota caps how many same-day-capable patients can be
    # converted into booked slots.  Everyone who cannot get a slot walks in, so
    # raising the quota flattens the walk-in peak without changing total demand.
    sd_capacity = cfg["same_day_share"] * BOOKABLE_SLOTS
    pats = []
    capable = []
    for i in range(n):
        p = Patient()
        p.pid = i
        u = rng.random()
        p.acuity = 0 if u < ACUITY_P[0] else (1 if u < ACUITY_P[0] + ACUITY_P[1] else 2)

        u_ch = rng.random()
        u_slot = rng.random()
        u_arr = rng.random()
        p.slot = ADV_DENS.sample(u_slot) if u_ch < ADVANCE_SHARE else SD_DENS.sample(u_slot)

        if u_ch < ADVANCE_SHARE:
            p.channel = "advance"
        elif u_ch < ADVANCE_SHARE + SAME_DAY_ELIGIBLE:
            p.channel = "sameday_capable"
            capable.append(p)
        else:
            p.channel = "walkin"

        p.noshow = rng.random() < (NOSHOW_ADV if p.channel == "advance" else NOSHOW_SD)
        if cfg.get("noshow_boost") and p.channel in ("advance", "sameday_capable"):
            p.noshow = p.noshow or rng.random() < 0.13
        p.lateness = truncated_normal(rng, LATE_MEAN, LATE_SD, LATE_LO, LATE_HI)
        p.reg = lognormal_draw(rng, CHECKIN_MS[0], CHECKIN_MS[1] / CHECKIN_MS[0])
        p.triage = gamma_draw(rng, *TRIAGE_MS[p.acuity])
        p.consult = gamma_draw(rng, *CONSULT_MS[p.acuity]) * cfg.get("consult_scale", 1.0)
        p.diag = rng.random() < DIAG_P[p.acuity] * cfg.get("diag_scale", 1.0)
        p.lab = gamma_draw(rng, *LAB_MS)
        p.turn = gamma_draw(rng, *TURN_MS)
        p.second = gamma_draw(rng, *SECOND_MS) * cfg.get("consult_scale", 1.0)
        p.clean = gamma_draw(rng, *CLEAN_MS)

        imp_p, imp_mean, pat_mean = PATIENCE[p.acuity]
        u1, u2 = rng.random(), rng.random()
        p.pat1 = rng.expovariate(1.0 / (imp_mean if u1 < imp_p else pat_mean))
        p.pat1 *= cfg.get("patience_scale", 1.0)
        u3, u4 = rng.random(), rng.random()
        p.pat2 = rng.expovariate(1.0 / (imp_mean if u3 < imp_p else pat_mean))
        p.pat2 *= cfg.get("patience_scale", 1.0)

        # Baseline policy: urgent cases get *informal* priority.  Modelled as a
        # 50% chance that an urgent patient is moved ahead of the routine queue.
        p.urgent_luck = (p.acuity == 0) and (rng.random() < 0.5)

        p.u_arr = u_arr
        pats.append(p)

    # allocate scarce same-day slots by draw order, then fix arrival times
    for j, p in enumerate(capable):
        p.channel = "sameday" if j < sd_capacity else "walkin"

    for p in pats:
        if p.channel == "walkin":
            p.arrival = WALK_DENS.sample(p.u_arr)
        else:
            p.arrival = min(max(p.slot + p.lateness, OPEN + 2.0), DOOR_CLOSE - 1.0)
    return pats


# --------------------------------------------------------------------------
# Simulation engine
# --------------------------------------------------------------------------
class Clinic:
    def __init__(self, cfg: dict, day_seed: int):
        self.cfg = cfg
        self.now = OPEN
        self.events = []
        self.seq = 0
        self.triage_q = []
        self.consult_q = []
        self.lab_q = []

        plan = SHIFT_PLANS[cfg.get("shift_plan", "standard")]
        self.physicians = []
        for start_off, count in plan:
            for _ in range(count):
                start = OPEN + start_off
                self.physicians.append({
                    "id": len(self.physicians), "start": start,
                    "end": start + PHYS_SHIFT_MIN, "busy": False,
                    "busy_min": 0.0, "ot_min": 0.0,
                    "break": (750 + 30 * len(self.physicians),
                              750 + 30 * len(self.physicians) + BREAK_LEN),
                })
        if cfg.get("extra_physician"):
            start = OPEN + 30
            self.physicians.append({
                "id": len(self.physicians), "start": start,
                "end": start + PHYS_SHIFT_MIN, "busy": False,
                "busy_min": 0.0, "ot_min": 0.0, "break": (930, 960),
            })

        self.nurses = [{"id": 0, "start": OPEN, "end": DOOR_CLOSE,
                        "break": (750, 780), "busy": False, "busy_min": 0.0}]
        if cfg.get("stationary"):
            self.nurses[0]["break"] = None
            self.nurses[0]["end"] = OPEN + cfg.get("horizon_min", 600.0) + 240
            self.lab_tech = {"start": OPEN, "end": OPEN + 10, "break": None,
                             "busy": False, "busy_min": 0.0}
            for ph in self.physicians:
                ph["break"] = (-1e9, -1e9)
                ph["start"] = OPEN
                ph["end"] = OPEN + cfg.get("horizon_min", 600.0) + 240
        if cfg["triage2"]:
            self.nurses.append({"id": 1, "start": 540, "end": 780,
                                "break": None, "busy": False, "busy_min": 0.0})

        self.lab_tech = {"start": 540, "end": 1050, "break": (750, 780),
                         "busy": False, "busy_min": 0.0}

        self.rooms = [OPEN] * N_ROOMS
        self.rng = random.Random(day_seed * 7919 + 13)
        for ph in self.physicians:
            ph["mult"] = lognormal_draw(self.rng, 1.0, 0.08)

        self.counts = {"arrive": 0, "served": 0, "lwbs": 0, "noshow": 0,
                       "closed": 0, "diag": 0, "in_service_at_close": 0}
        self.censored_waits = []
        self.served_waits = []
        self.urgent_waits = []
        self.consult_waits = []
        self.triage_waits = []
        self.visit_times = []
        self.all_time_in_system = []
        self.all_consult_q_waits = []
        self.n_consult_entries = 0
        self.qtoken = 0
        self.by_hour = {}
        self.arrivals_by_hour = {}

        # time-average state for Little's law validation
        self.area_system = 0.0
        self.area_consultq = 0.0
        self.last_t = OPEN
        self.n_in_system = 0
        self.n_in_consultq = 0

    # ---- event queue -----------------------------------------------------
    def _advance(self, t):
        self.n_in_consultq = sum(1 for p in self.consult_q if p.state == "waiting")
        dt = max(0.0, t - self.last_t)
        self.area_system += self.n_in_system * dt
        self.area_consultq += self.n_in_consultq * dt
        self.last_t = t

    def push(self, t, kind, payload=None):
        self.seq += 1
        heapq.heappush(self.events, (max(t, self.now), self.seq, kind, payload))

    # ---- availability ----------------------------------------------------
    def nurse_available(self, n):
        if n["busy"] or self.now < n["start"] or self.now >= n["end"]:
            return False
        if n["break"] and n["break"][0] <= self.now < n["break"][1]:
            return False
        return True

    def phys_available(self, ph):
        if ph["busy"]:
            return False
        if ph["break"][0] <= self.now < ph["break"][1]:
            return False
        if self.now < ph["start"]:
            return False
        if self.now >= ph["end"]:
            if self.now >= ph["end"] + OT_START_WINDOW:
                return False
            if not self.consult_q:
                return False
        return True

    def free_room(self):
        for i, t in enumerate(self.rooms):
            if t <= self.now:
                return i
        return None

    # ---- queue handling --------------------------------------------------
    @staticmethod
    def triage_key(p):
        return (p.acuity, p.arrival)

    def consult_key(self, p):
        disc = self.cfg["discipline"]
        if disc == "acuity":
            return (p.acuity, p.arrival)
        if disc == "appt":
            if p.acuity == 0:
                return (0, p.arrival)
            if p.channel in ("advance", "sameday") and self.now >= p.slot:
                return (1, p.arrival)
            return (2, p.arrival)
        # baseline: FCFS with informal priority for urgent cases
        if p.acuity == 0 and p.urgent_luck:
            return (0, p.arrival)
        return (1, p.arrival)

    def take_best(self, q, key):
        while q:
            best_i = min(range(len(q)), key=lambda i: key(q[i]))
            p = q.pop(best_i)
            if p.state == "waiting":
                return p
        return None

    def enqueue(self, p, where):
        p.state = "waiting"
        p.qtime = self.now
        self.qtoken += 1
        p.qtoken = self.qtoken
        if where == "triage":
            self.triage_q.append(p)
            patience = p.pat1
        elif where == "consult":
            self.consult_q.append(p)
            self.n_consult_entries += 1
            patience = p.pat2 if p.diag_done else p.pat1
        else:
            self.lab_q.append(p)
            patience = 1e9
        if patience < 1e8:
            self.push(self.now + patience, "abandon", (p, where, p.qtoken))

    # ---- service starts --------------------------------------------------
    def start_triage(self, n, p):
        n["busy"] = True
        p.state = "triage"
        if p.wait_triage is None:
            p.wait_triage = self.now - p.qtime
        self.push(self.now + p.triage, "triage_end", (n, p))

    def start_consult(self, ph, room, p):
        ph["busy"] = True
        p.state = "consult"
        p.phys = ph
        self.rooms[room] = 1e9
        p.room = room
        if p.wait_dd is None:
            p.wait_dd = self.now - p.arrival
        p.wait_consult = self.now - p.qtime
        self.all_consult_q_waits.append(p.wait_consult)
        if p.acuity == 0:
            self.urgent_waits.append(p.wait_dd)
        dur = p.consult if not p.diag_done else p.second
        self.push(self.now + dur, "consult_end", (ph, p))

    def start_lab(self, p):
        self.lab_tech["busy"] = True
        p.state = "lab"
        self.push(self.now + p.lab, "lab_end", p)

    # ---- dispatch --------------------------------------------------------
    def dispatch(self):
        changed = True
        while changed:
            changed = False

            for n in self.nurses:
                if not self.nurse_available(n):
                    continue
                p = self.take_best(self.triage_q, self.triage_key)
                if p is None:
                    break
                self.start_triage(n, p)
                changed = True

            lt = self.lab_tech
            if not lt["busy"] and lt["start"] <= self.now < lt["end"] \
                    and not (lt["break"][0] <= self.now < lt["break"][1]):
                p = self.take_best(self.lab_q, lambda x: x.arrival)
                if p is not None:
                    self.start_lab(p)
                    changed = True

            for ph in self.physicians:
                if not self.phys_available(ph):
                    continue
                room = self.free_room()
                if room is None:
                    continue
                p = self.take_best(self.consult_q, self.consult_key)
                if p is None:
                    break
                self.start_consult(ph, room, p)
                changed = True

    # ---- main loop -------------------------------------------------------
    def run(self, roster):
        for p in roster:
            if p.noshow:
                self.counts["noshow"] += 1
                continue
            self.counts["arrive"] += 1
            self.push(p.arrival, "arrive", p)

        for ph in self.physicians:
            self.push(ph["break"][1], "wake")
            self.push(ph["end"] + OT_START_WINDOW, "wake")
        for n in self.nurses:
            if n["break"]:
                self.push(n["break"][1], "wake")
            self.push(n["end"], "wake")
        self.push(self.lab_tech["break"][1], "wake")
        if self.cfg.get("stationary"):
            stop = OPEN + self.cfg.get("horizon_min", 600.0) + 240
            self.push(stop, "hard_stop")
            if self.cfg.get("warmup_min"):
                self.push(OPEN + self.cfg["warmup_min"], "warmup")
        else:
            self.push(DOOR_CLOSE, "wake")
            self.push(HARD_STOP, "hard_stop")

        while self.events:
            t, _, kind, payload = heapq.heappop(self.events)
            self._advance(t)
            self.now = t

            if kind == "arrive":
                p = payload
                self.n_in_system += 1
                hour = int((self.now - OPEN) // 60)
                self.arrivals_by_hour[hour] = self.arrivals_by_hour.get(hour, 0) + 1
                self.push(self.now + p.reg, "ready_triage", p)
            elif kind == "ready_triage":
                if self.cfg.get("single_stage"):
                    self.enqueue(payload, "consult")
                else:
                    self.enqueue(payload, "triage")
                self.dispatch()
            elif kind == "triage_end":
                n, p = payload
                n["busy"] = False
                n["busy_min"] += p.triage
                self.enqueue(p, "consult")
                self.dispatch()
            elif kind == "consult_end":
                ph, p = payload
                ph["busy"] = False
                ph["busy_min"] += p.consult if not p.diag_done else p.second
                ot = max(0.0, self.now - ph["end"])
                if ot > 0:
                    ph["ot_min"] += ot
                self.rooms[p.room] = self.now + p.clean
                self.push(self.now + p.clean, "room_ready")

                if not p.diag_done and p.diag:
                    p.diag_done = True
                    self.counts["diag"] += 1
                    self.enqueue(p, "lab")
                else:
                    self.finish(p)
                self.dispatch()
            elif kind == "lab_end":
                p = payload
                self.lab_tech["busy"] = False
                self.lab_tech["busy_min"] += p.lab
                p.state = "result"
                self.push(self.now + p.turn, "result_ready", p)
                self.dispatch()
            elif kind == "result_ready":
                self.enqueue(payload, "consult")
                self.dispatch()
            elif kind == "abandon":
                p, where, token = payload
                if p.state == "waiting" and token == p.qtoken:
                    p.state = "lwbs"
                    self.counts["lwbs"] += 1
                    p.depart = self.now
                    self.all_time_in_system.append(self.now - p.arrival)
                    if where == "consult":
                                self.all_consult_q_waits.append(self.now - p.qtime)
                    if where != "lab":
                        self.n_in_system = max(0, self.n_in_system - 1)
                    if p.wait_dd is None:
                        self.censored_waits.append(self.now - p.arrival)
            elif kind == "room_ready":
                self.dispatch()
            elif kind == "warmup":
                self.area_system = 0.0
                self.area_consultq = 0.0
                self.last_t = self.now
                self.served_waits.clear()
                self.censored_waits.clear()
                self.urgent_waits.clear()
                self.consult_waits.clear()
                self.triage_waits.clear()
                self.visit_times.clear()
                self.all_time_in_system.clear()
                self.all_consult_q_waits.clear()
                self.counts["arrive"] = self.counts["served"] = 0
                self.counts["lwbs"] = self.counts["closed"] = 0
                self.counts["in_service_at_close"] = 0
                for ph in self.physicians:
                    ph["busy_min"] = 0.0
                    ph["ot_min"] = 0.0
                for n in self.nurses:
                    n["busy_min"] = 0.0
                self.by_hour.clear()
                self.arrivals_by_hour.clear()
                self.dispatch()
            elif kind == "hard_stop":
                for q in (self.triage_q, self.consult_q, self.lab_q):
                    for p in q:
                        if p.state == "waiting":
                            p.state = "closed"
                            self.counts["closed"] += 1
                            p.depart = self.now
                            self.all_time_in_system.append(self.now - p.arrival)
                            self.n_in_system = max(0, self.n_in_system - 1)
                # patients still with a nurse, physician or the lab at the stop
                self.counts["in_service_at_close"] = self.n_in_system
                break

    def finish(self, p):
        p.state = "done"
        p.served = True
        p.depart = self.now
        self.n_in_system = max(0, self.n_in_system - 1)
        self.counts["served"] += 1
        p.visit_time = self.now - p.arrival
        self.all_time_in_system.append(p.visit_time)
        if p.wait_dd is not None:
            self.served_waits.append(p.wait_dd)
            self.consult_waits.append(p.wait_consult)
            if p.wait_triage is not None:
                self.triage_waits.append(p.wait_triage)
            self.visit_times.append(p.visit_time)
            hour = int((p.arrival - OPEN) // 60)
            self.by_hour.setdefault(hour, []).append(p.wait_dd)

    # ---- metrics ---------------------------------------------------------
    def metrics(self):
        sched_min = PHYS_SHIFT_MIN * len(self.physicians)
        busy = sum(ph["busy_min"] for ph in self.physicians)
        ot = sum(ph["ot_min"] for ph in self.physicians)
        nurse_min = sum(n["end"] - n["start"] for n in self.nurses)
        lab_min = self.lab_tech["end"] - self.lab_tech["start"]

        cost = (sched_min * PHYS_RATE_MIN
                + ot * PHYS_RATE_MIN * OT_MULTIPLIER
                + nurse_min * NURSE_RATE_MIN
                + lab_min * LAB_RATE_MIN
                + (DOOR_CLOSE - OPEN) * CLERK_RATE_MIN)

        horizon = max(1.0, self.last_t - OPEN)
        served = self.served_waits
        n_arr = max(1, self.counts["arrive"])
        all_waits = served + self.censored_waits
        p95u = percentile(self.urgent_waits, 0.95)
        return {
            "arrive": self.counts["arrive"],
            "served": self.counts["served"],
            "lwbs": self.counts["lwbs"],
            "closed": self.counts["closed"],
            "lwbs_rate": self.counts["lwbs"] / n_arr,
            "closed_rate": self.counts["closed"] / n_arr,
            "in_service_at_close": self.counts["in_service_at_close"],
            "noshow": self.counts["noshow"],
            "mean_wait": sum(served) / len(served) if served else 0.0,
            "p90_wait": percentile(served, 0.90),
            "p95_wait": percentile(served, 0.95),
            "p90_all": percentile(all_waits, 0.90),
            "p95_urgent": p95u,
            "urgent_n": len(self.urgent_waits),
            "urgent_p95_day": p95u,
            "urgent_p90": percentile(self.urgent_waits, 0.90),
            "urgent_mean": (sum(self.urgent_waits) / len(self.urgent_waits)
                            if self.urgent_waits else 0.0),
            "mean_triage_wait": (sum(self.triage_waits) / len(self.triage_waits)
                                 if self.triage_waits else 0.0),
            "mean_consult_wait": (sum(self.consult_waits) / len(self.consult_waits)
                                  if self.consult_waits else 0.0),
            "mean_visit": (sum(self.visit_times) / len(self.visit_times)
                           if self.visit_times else 0.0),
            "mean_time_system": (sum(self.all_time_in_system) / len(self.all_time_in_system)
                                 if self.all_time_in_system else 0.0),
            "util": busy / sched_min,
            "nurse_util": sum(n["busy_min"] for n in self.nurses) / nurse_min,
            "lab_util": self.lab_tech["busy_min"] / lab_min,
            "ot_min": ot / len(self.physicians),
            "cost": cost,
            "L_system": self.area_system / horizon,
            "L_consultq": self.area_consultq / horizon,
            "throughput_per_min": self.counts["served"] / horizon,
            "mean_consult_q_all": (sum(self.all_consult_q_waits) / len(self.all_consult_q_waits)
                                   if self.all_consult_q_waits else 0.0),
            "n_consult_entries": self.n_consult_entries,
            "urgent_meet": 1.0 if p95u <= 15.0 else 0.0,
            "p90_meet": 1.0 if percentile(all_waits, 0.90) <= 30.0 else 0.0,
            "by_hour": self.by_hour,
            "arrivals_by_hour": self.arrivals_by_hour,
        }


def percentile(values, q):
    if not values:
        return 0.0
    xs = sorted(values)
    k = (len(xs) - 1) * q
    lo = int(math.floor(k))
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)
