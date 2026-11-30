"""Run the full experiment programme and save tidy CSV output."""
from __future__ import annotations

import csv
import itertools
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clinic_sim import Clinic, build_roster  # noqa: E402

REPS = 120
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(OUT, exist_ok=True)

BASE = dict(same_day_share=0.10, triage2=False, staggered=False, discipline="fcfs")

METRICS = ["arrive", "served", "lwbs_rate", "closed_rate", "mean_wait", "p90_wait",
           "p95_wait", "p90_all", "p95_urgent", "urgent_mean", "mean_triage_wait",
           "mean_consult_wait", "mean_visit", "util", "ot_min", "cost"]


def run(cfg, reps=REPS, seed0=1000, keep_days=False):
    rows = []
    days = []
    for r in range(reps):
        seed = seed0 + r
        roster = build_roster(seed, r % 5, cfg)
        sim = Clinic(cfg, seed)
        sim.run(roster)
        m = sim.metrics()
        rows.append(m)
        if keep_days:
            m["day"] = r
            days.append(m)
    out = {k: statistics.fmean(r[k] for r in rows) for k in METRICS}
    out["_rows"] = rows
    out["_days"] = days
    return out


def summarize(name, cfg, res):
    print(f"{name:28s} "
          f"p90={res['p90_wait']:6.1f} lwbs={100*res['lwbs_rate']:5.1f}% "
          f"p95u={res['p95_urgent']:5.1f} util={100*res['util']:5.1f}% "
          f"cost={res['cost']:8.0f} ot={res['ot_min']:5.1f}")
    return res


def main():
    # ---------------- 2^3 factorial ----------------
    scen = []
    for a, b, c in itertools.product([0, 1], repeat=3):
        cfg = dict(BASE)
        cfg["same_day_share"] = 0.35 if a else 0.10
        cfg["triage2"] = bool(b)
        cfg["staggered"] = bool(c)
        name = f"A{a}B{b}C{c}"
        res = run(cfg)
        summarize(name, cfg, res)
        scen.append((name, a, b, c, cfg, res))

    with open(os.path.join(OUT, "factorial_days.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "A", "B", "C", "day"] + METRICS)
        for name, a, b, c, cfg, res in scen:
            for day, row in enumerate(res["_rows"]):
                w.writerow([name, a, b, c, day] + [row[k] for k in METRICS])

    with open(os.path.join(OUT, "factorial_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "A", "B", "C"] + METRICS)
        for name, a, b, c, cfg, res in scen:
            w.writerow([name, a, b, c] + [round(res[k], 4) for k in METRICS])

    # ---------------- queue discipline follow-up ----------------
    disc_rows = []
    targets = [("baseline", dict(BASE)),
               ("best", dict(BASE, same_day_share=0.35, triage2=True, staggered=True))]
    for tname, base in targets:
        for d in ["fcfs", "acuity", "appt"]:
            cfg = dict(base, discipline=d)
            res = run(cfg)
            summarize(f"{tname}/{d}", cfg, res)
            disc_rows.append((tname, d, res))

    with open(os.path.join(OUT, "discipline_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "discipline"] + METRICS)
        for tname, d, res in disc_rows:
            w.writerow([tname, d] + [round(res[k], 4) for k in METRICS])

    # ---------------- sensitivity ----------------
    sens_rows = []
    variants = [
        ("demand -20%", dict(demand_scale=0.80)),
        ("demand +20%", dict(demand_scale=1.20)),
        ("consult +10%", dict(consult_scale=1.10)),
        ("patience -30%", dict(patience_scale=0.70)),
        ("no-show 12%->25%", dict(noshow_boost=True)),
    ]
    for label, over in variants:
        for sname, sbase in [("baseline", dict(BASE)),
                             ("best", dict(BASE, same_day_share=0.35, triage2=True, staggered=True))]:
            cfg = dict(sbase, **over)
            res = run(cfg)
            summarize(f"{sname}/{label}", cfg, res)
            sens_rows.append((sname, label, res))

    with open(os.path.join(OUT, "sensitivity_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "variant"] + METRICS)
        for sname, label, res in sens_rows:
            w.writerow([sname, label] + [round(res[k], 4) for k in METRICS])

    # ---------------- hourly wait profile, baseline vs best ----------------
    prof = {}
    for label, cfg in [("baseline", dict(BASE)),
                       ("best", dict(BASE, same_day_share=0.35, triage2=True, staggered=True))]:
        acc = {}
        for r in range(REPS):
            seed = 1000 + r
            sim = Clinic(cfg, seed)
            sim.run(build_roster(seed, r % 5, cfg))
            m = sim.metrics()
            for h, vals in m["by_hour"].items():
                acc.setdefault(h, []).extend(vals)
        prof[label] = {h: (statistics.fmean(v) if v else 0.0) for h, v in sorted(acc.items())}

    with open(os.path.join(OUT, "hourly_profile.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["hour_index", "clock", "baseline", "best"])
        for h in range(19):
            clock = f"{8 + (30 + h * 60) // 60:02d}:{(30 + h * 60) % 60:02d}"
            w.writerow([h, clock, round(prof["baseline"].get(h, 0), 2),
                        round(prof["best"].get(h, 0), 2)])
    print("hourly profile written")


if __name__ == "__main__":
    main()
