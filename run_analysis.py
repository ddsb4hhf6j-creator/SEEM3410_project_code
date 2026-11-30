"""Full experiment programme, statistical analysis and validation checks.

Design
------
* Common random numbers: replication r uses the same seed in every scenario,
  so day r is the same demand day throughout.
* Tail measures (p90, p95) are pooled over all patients in all replications;
  confidence intervals come from a day-level bootstrap that preserves the
  day structure.
* Factorial effects are computed day by day, then averaged, so the paired
  structure is respected.

Outputs
-------
results/results.json   every number quoted in the report
results/*.csv          tidy tables
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import os
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clinic_sim import Clinic, build_roster  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))
os.makedirs(RES, exist_ok=True)

REPS = 200
SEED0 = 1000
NBOOT = 2000

BASE = dict(same_day_share=0.10, triage2=False, shift_plan="standard",
            discipline="fcfs")
REC = dict(same_day_share=0.35, triage2=True, shift_plan="split45",
           discipline="appt")

SCALARS = ["arrive", "served", "lwbs_rate", "closed_rate", "mean_wait", "mean_visit",
           "mean_time_system", "mean_triage_wait", "mean_consult_wait", "util",
           "nurse_util", "lab_util", "ot_min", "cost", "cost_per_served",
           "urgent_mean", "urgent_n", "L_system", "L_consultq",
           "throughput_per_min", "urgent_meet", "p90_meet"]


def run_day(cfg, r):
    seed = SEED0 + r
    sim = Clinic(cfg, seed)
    sim.run(build_roster(seed, r % 5, cfg))
    m = sim.metrics()
    m["cost_per_served"] = m["cost"] / max(1, m["served"])
    m["_waits"] = np.asarray(sim.served_waits + sim.censored_waits, dtype=float)
    m["_urgent"] = np.asarray(sim.urgent_waits, dtype=float)
    m["_horizon"] = sim.last_t - 510.0
    m["_residual"] = sim.n_in_system
    return m


def run(cfg, reps=REPS):
    return [run_day(cfg, r) for r in range(reps)]


def pct(values, q):
    return float(np.percentile(values, q)) if len(values) else float("nan")


def boot_ci(days, field, q, rng, nb=NBOOT):
    n = len(days)
    vals = np.empty(nb)
    for b in range(nb):
        idx = rng.integers(0, n, n)
        vals[b] = np.percentile(np.concatenate([days[i][field] for i in idx]), q)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def mean_ci(days, key, rng, nb=NBOOT):
    y = np.array([d[key] for d in days], dtype=float)
    n = len(y)
    vals = np.array([y[rng.integers(0, n, n)].mean() for _ in range(nb)])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def paired_diff(base_days, scen_days, key, rng, nb=NBOOT):
    d = np.array([s[key] - b[key] for b, s in zip(base_days, scen_days)], dtype=float)
    n = len(d)
    means = d[rng.integers(0, n, (nb, n))].mean(axis=1)
    return {"mean": float(d.mean()),
            "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)),
            "pct": 100.0 * float(d.mean()) / float(np.mean([b[key] for b in base_days]))}


def paired_tail_diff(base_days, scen_days, field, q, rng, nb=1000):
    n = len(base_days)
    out = np.empty(nb)
    for b in range(nb):
        idx = rng.integers(0, n, n)
        vb = np.concatenate([base_days[i][field] for i in idx])
        vs = np.concatenate([scen_days[i][field] for i in idx])
        out[b] = np.percentile(vs, q) - np.percentile(vb, q)
    est = pct(np.concatenate([d[field] for d in scen_days]), q) - \
        pct(np.concatenate([d[field] for d in base_days]), q)
    return {"mean": est, "lo": float(np.percentile(out, 2.5)),
            "hi": float(np.percentile(out, 97.5))}


def effects(days_by_scen, key):
    names = ["A", "B", "C", "AB", "AC", "BC", "ABC"]
    per_day = {nm: [] for nm in names}
    for r in range(len(days_by_scen["A0B0C0"])):
        c = {k: days_by_scen[f"A{a}B{b}C{cc}"][r][key]
             for a, b, cc in itertools.product([0, 1], repeat=3)
             for k in [(a, b, cc)]}
        g = lambda a, b, cc: c[(a, b, cc)]
        per_day["A"].append((g(1, 0, 0) + g(1, 0, 1) + g(1, 1, 0) + g(1, 1, 1)
                             - g(0, 0, 0) - g(0, 0, 1) - g(0, 1, 0) - g(0, 1, 1)) / 4)
        per_day["B"].append((g(0, 1, 0) + g(0, 1, 1) + g(1, 1, 0) + g(1, 1, 1)
                             - g(0, 0, 0) - g(0, 0, 1) - g(1, 0, 0) - g(1, 0, 1)) / 4)
        per_day["C"].append((g(0, 0, 1) + g(0, 1, 1) + g(1, 0, 1) + g(1, 1, 1)
                             - g(0, 0, 0) - g(0, 1, 0) - g(1, 0, 0) - g(1, 1, 0)) / 4)
        per_day["AB"].append((g(1, 1, 0) + g(1, 1, 1) - g(1, 0, 0) - g(1, 0, 1)
                              - g(0, 1, 0) - g(0, 1, 1) + g(0, 0, 0) + g(0, 0, 1)) / 4)
        per_day["AC"].append((g(1, 0, 1) + g(1, 1, 1) - g(1, 0, 0) - g(1, 1, 0)
                              - g(0, 0, 1) - g(0, 1, 1) + g(0, 0, 0) + g(0, 1, 0)) / 4)
        per_day["BC"].append((g(0, 1, 1) + g(1, 1, 1) - g(0, 1, 0) - g(1, 1, 0)
                              - g(0, 0, 1) - g(1, 0, 1) + g(0, 0, 0) + g(1, 0, 0)) / 4)
        per_day["ABC"].append((g(1, 1, 1) - g(1, 1, 0) - g(1, 0, 1) - g(0, 1, 1)
                               + g(1, 0, 0) + g(0, 1, 0) + g(0, 0, 1) - g(0, 0, 0)) / 4)
    out = {}
    for nm in names:
        y = np.array(per_day[nm])
        se = float(y.std(ddof=1) / math.sqrt(len(y)))
        t = 1.972
        out[nm] = {"est": float(y.mean()), "se": se,
                   "lo": float(y.mean() - t * se), "hi": float(y.mean() + t * se),
                   "sig": bool(abs(y.mean()) > t * se)}
    out["cell_mean"] = float(np.mean([days_by_scen[k][0][key] for k in days_by_scen]))
    return out


def summarize(days):
    return {k: statistics.fmean(d[k] for d in days) for k in SCALARS}


def full_summary(days, rng):
    s = summarize(days)
    s["p90_all"] = pct(np.concatenate([d["_waits"] for d in days]), 90)
    s["p95_all"] = pct(np.concatenate([d["_waits"] for d in days]), 95)
    s["p95_urgent"] = pct(np.concatenate([d["_urgent"] for d in days]), 95)
    s["p90_urgent"] = pct(np.concatenate([d["_urgent"] for d in days]), 90)
    s["p90_all_ci"] = boot_ci(days, "_waits", 90, rng)
    s["p95_urgent_ci"] = boot_ci(days, "_urgent", 95, rng)
    s["lwbs_ci"] = mean_ci(days, "lwbs_rate", rng)
    s["cost_ci"] = mean_ci(days, "cost", rng)
    s["p90_daily_sd"] = float(np.std([np.percentile(d["_waits"], 90) for d in days], ddof=1))
    s["p90_se_pooled"] = s["p90_daily_sd"] / math.sqrt(len(days))
    return s


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)


def main():
    rng = np.random.default_rng(20261128)
    R = {"meta": {"reps": REPS, "seed0": SEED0, "n_boot": NBOOT,
                  "base": BASE, "rec": REC}}

    # ------------------------------------------------------ 2^3 factorial
    print("factorial ...")
    days_by_scen, cfg_by_scen = {}, {}
    for a, b, c in itertools.product([0, 1], repeat=3):
        cfg = dict(BASE, same_day_share=0.35 if a else 0.10,
                   triage2=bool(b), shift_plan="stagger" if c else "standard")
        name = f"A{a}B{b}C{c}"
        cfg_by_scen[name] = cfg
        days_by_scen[name] = run(cfg)
        s = full_summary(days_by_scen[name], rng)
        print(f"  {name} p90={s['p90_all']:5.1f} lwbs={100*s['lwbs_rate']:4.1f}% "
              f"p95u={s['p95_urgent']:5.1f} util={100*s['util']:4.1f}% cost={s['cost']:6.0f}")

    R["factorial"] = {}
    base_days = days_by_scen["A0B0C0"]
    for name, days in days_by_scen.items():
        s = full_summary(days, rng)
        if name != "A0B0C0":
            s["diff_p90"] = paired_tail_diff(base_days, days, "_waits", 90, rng)
            s["diff_p95u"] = paired_tail_diff(base_days, days, "_urgent", 95, rng)
            s["diff_lwbs"] = paired_diff(base_days, days, "lwbs_rate", rng)
            s["diff_cost"] = paired_diff(base_days, days, "cost", rng)
        R["factorial"][name] = s

    R["effects"] = {k: effects(days_by_scen, k)
                    for k in ["p90_all", "p95_urgent", "lwbs_rate", "util", "cost", "mean_wait"]}
    print("  p90 effects:", {k: round(v["est"], 2) for k, v in R["effects"]["p90_all"].items()
                             if k != "cell_mean"})

    # --------------------------------------------------- queue discipline
    print("discipline ...")
    R["discipline"], disc_days = {}, {}
    for tag, base_cfg in [("base", dict(BASE)), ("rec", dict(REC))]:
        for disc in ["fcfs", "acuity", "appt"]:
            days = run(dict(base_cfg, discipline=disc))
            disc_days[(tag, disc)] = days
            R["discipline"][f"{tag}|{disc}"] = full_summary(days, rng)
            s = R["discipline"][f"{tag}|{disc}"]
            print(f"  {tag}/{disc} p90={s['p90_all']:5.1f} lwbs={100*s['lwbs_rate']:4.1f}% "
                  f"p95u={s['p95_urgent']:5.1f}")
    R["discipline_diff"] = {}
    for tag in ["base", "rec"]:
        for disc in ["acuity", "appt"]:
            R["discipline_diff"][f"{tag}|{disc}"] = {
                "p90": paired_tail_diff(disc_days[(tag, "fcfs")], disc_days[(tag, disc)],
                                        "_waits", 90, rng),
                "p95u": paired_tail_diff(disc_days[(tag, "fcfs")], disc_days[(tag, disc)],
                                         "_urgent", 95, rng),
                "lwbs": paired_diff(disc_days[(tag, "fcfs")], disc_days[(tag, disc)],
                                    "lwbs_rate", rng),
            }

    # ------------------------------------------------ shift-plan extension
    print("shift plans ...")
    R["shiftplan"] = {}
    for plan in ["standard", "split30", "split45", "split", "early", "stagger", "late"]:
        days = run(dict(REC, shift_plan=plan))
        R["shiftplan"][plan] = full_summary(days, rng)
        s = R["shiftplan"][plan]
        print(f"  {plan:9s} p90={s['p90_all']:5.1f} p95u={s['p95_urgent']:5.1f} "
              f"lwbs={100*s['lwbs_rate']:4.1f}% util={100*s['util']:4.1f}% cost={s['cost']:6.0f}")

    # ---------------------------------------------------- recommendation
    print("recommendation ...")
    rec_days = run(dict(REC))
    rec = full_summary(rec_days, rng)
    rec["diff_p90"] = paired_tail_diff(base_days, rec_days, "_waits", 90, rng)
    rec["diff_p95u"] = paired_tail_diff(base_days, rec_days, "_urgent", 95, rng)
    rec["diff_lwbs"] = paired_diff(base_days, rec_days, "lwbs_rate", rng)
    rec["diff_cost"] = paired_diff(base_days, rec_days, "cost", rng)
    rec["diff_mean"] = paired_diff(base_days, rec_days, "mean_wait", rng)
    rec["constraints"] = {
        "cost_ok": bool(rec["diff_cost"]["pct"] <= 10.0),
        "util_ok": bool(rec["util"] <= 0.85),
        "urgent_ok": bool(rec["p95_urgent"] <= 15.0),
        "cost_pct": rec["diff_cost"]["pct"],
        "util": rec["util"],
        "p95_urgent": rec["p95_urgent"],
    }
    R["recommendation"] = rec
    print(f"  p90={rec['p90_all']:5.1f} lwbs={100*rec['lwbs_rate']:4.1f}% "
          f"p95u={rec['p95_urgent']:5.1f} util={100*rec['util']:4.1f}% "
          f"cost+{rec['diff_cost']['pct']:4.1f}% "
          f"constraints={rec['constraints']}")

    # ------------------------------------------------------- sensitivity
    print("sensitivity ...")
    variants = [
        ("Demand -20%", dict(demand_scale=0.80)),
        ("Demand +20%", dict(demand_scale=1.20)),
        ("Consultation +10%", dict(consult_scale=1.10)),
        ("Patience -30%", dict(patience_scale=0.70)),
        ("No-show 25%", dict(noshow_boost=True)),
    ]
    R["sensitivity"] = {}
    for label, over in variants:
        for tag, base_cfg in [("base", dict(BASE)), ("rec", dict(REC))]:
            days = run(dict(base_cfg, **over))
            s = full_summary(days, rng)
            R["sensitivity"][f"{tag}|{label}"] = s
            print(f"  {tag}/{label} p90={s['p90_all']:5.1f} lwbs={100*s['lwbs_rate']:4.1f}% "
                  f"p95u={s['p95_urgent']:5.1f} cost={s['cost']:6.0f}")

    # ---------------------------------------------------------- threshold
    print("threshold ...")
    R["threshold"] = []
    for scale in [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]:
        row = {"scale": scale}
        for tag, base_cfg in [("base", dict(BASE)), ("rec", dict(REC))]:
            days = run(dict(base_cfg, demand_scale=scale), reps=150)
            row[tag] = {"p90_all": pct(np.concatenate([d["_waits"] for d in days]), 90),
                        "lwbs_rate": statistics.fmean(d["lwbs_rate"] for d in days),
                        "p95_urgent": pct(np.concatenate([d["_urgent"] for d in days]), 95),
                        "util": statistics.fmean(d["util"] for d in days),
                        "cost": statistics.fmean(d["cost"] for d in days)}
        R["threshold"].append(row)
        print(f"  x{scale} base={row['base']['p90_all']:5.1f} rec={row['rec']['p90_all']:5.1f} "
              f"util={100*row['rec']['util']:4.1f}%")

    # ------------------------------------------------------------ hourly
    print("hourly ...")
    R["hourly"] = {}
    for tag, cfg in [("base", dict(BASE)), ("rec", dict(REC))]:
        acc, arr = {}, {}
        for r in range(REPS):
            seed = SEED0 + r
            sim = Clinic(cfg, seed)
            sim.run(build_roster(seed, r % 5, cfg))
            m = sim.metrics()
            for h, v in m["by_hour"].items():
                acc.setdefault(h, []).extend(v)
            for h, v in m["arrivals_by_hour"].items():
                arr[h] = arr.get(h, 0) + v / REPS
        R["hourly"][tag] = {"wait": {int(h): float(np.mean(v)) for h, v in sorted(acc.items())},
                            "arrivals": {int(h): float(v) for h, v in sorted(arr.items())}}

    # -------------------------------------------------- wait distribution
    print("distribution ...")
    R["dist"] = {}
    for tag, days in [("base", base_days), ("rec", run(dict(REC)))]:
        w = np.concatenate([d["_waits"] for d in days])
        R["dist"][tag] = {"q": [float(np.percentile(w, q)) for q in range(0, 101, 5)],
                          "n": int(len(w)), "mean": float(w.mean())}

    # --------------------------------------------------------- validation
    print("validation ...")
    v = run(dict(BASE))
    cons = {
        "arrivals": statistics.fmean(d["arrive"] for d in v),
        "served": statistics.fmean(d["served"] for d in v),
        "lwbs": statistics.fmean(d["lwbs_rate"] for d in v) * statistics.fmean(d["arrive"] for d in v),
        "closed": statistics.fmean(d["closed"] for d in v),
        "residual": statistics.fmean(d["_residual"] for d in v),
    }
    cons["gap"] = cons["arrivals"] - cons["served"] - cons["lwbs"] - cons["closed"] - cons["residual"]
    littles = []
    for d in v:
        lam = d["arrive"] / d["_horizon"]
        littles.append((d["L_system"], lam * d["mean_time_system"]))
    cons["in_service_at_close"] = statistics.fmean(d["in_service_at_close"] for d in v)
    cons["gap"] = (cons["arrivals"] - cons["served"] - cons["lwbs"] - cons["closed"]
                   - cons["in_service_at_close"])
    lq_L = statistics.fmean(d["L_consultq"] for d in v)
    lq_lw = statistics.fmean(d["n_consult_entries"] / d["_horizon"] * d["mean_consult_q_all"]
                             for d in v)
    R["validation"] = {
        "conservation": cons,
        "little_L": statistics.fmean(x[0] for x in littles),
        "little_lambdaW": statistics.fmean(x[1] for x in littles),
        "little_ratio": statistics.fmean(x[0] for x in littles) / statistics.fmean(x[1] for x in littles),
        "lq_L": lq_L,
        "lq_lambdaW": lq_lw,
        "lq_ratio": lq_L / lq_lw,
        "arrival_rate_per_hour": statistics.fmean(d["arrive"] for d in v) / (570.0 / 60.0),
        "effective_arrival_rate": statistics.fmean(d["arrive"] for d in v) / (570.0 / 60.0),
        "throughput_per_hour": statistics.fmean(d["served"] for d in v) / (570.0 / 60.0),
        "mean_util": statistics.fmean(d["util"] for d in v),
        "replications": REPS,
    }
    print("  ", {k: round(x, 4) if isinstance(x, float) else x
                 for k, x in R["validation"].items() if k != "conservation"})
    print("   conservation", {k: round(x, 3) for k, x in cons.items()})

    with open(os.path.join(RES, "results.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)

    write_csv(os.path.join(RES, "table_factorial.csv"),
              ["scenario", "p90", "p90_lo", "p90_hi", "lwbs", "p95u", "p95u_lo", "p95u_hi",
               "util", "cost"],
              [[n, round(v["p90_all"], 2), round(v["p90_all_ci"][0], 2), round(v["p90_all_ci"][1], 2),
                round(100 * v["lwbs_rate"], 2), round(v["p95_urgent"], 2),
                round(v["p95_urgent_ci"][0], 2), round(v["p95_urgent_ci"][1], 2),
                round(100 * v["util"], 2), round(v["cost"], 1)]
               for n, v in R["factorial"].items()])
    write_csv(os.path.join(RES, "table_discipline.csv"),
              ["config", "disc", "p90", "lwbs", "p95u", "util", "cost"],
              [[k.split("|")[0], k.split("|")[1], round(v["p90_all"], 2),
                round(100 * v["lwbs_rate"], 2), round(v["p95_urgent"], 2),
                round(100 * v["util"], 2), round(v["cost"], 1)]
               for k, v in R["discipline"].items()])
    write_csv(os.path.join(RES, "table_sensitivity.csv"),
              ["config", "variant", "p90", "lwbs", "p95u", "util", "cost"],
              [[k.split("|")[0], k.split("|")[1], round(v["p90_all"], 2),
                round(100 * v["lwbs_rate"], 2), round(v["p95_urgent"], 2),
                round(100 * v["util"], 2), round(v["cost"], 1)]
               for k, v in R["sensitivity"].items()])
    write_csv(os.path.join(RES, "table_shiftplan.csv"),
              ["plan", "p90", "lwbs", "p95u", "util", "cost"],
              [[p, round(v["p90_all"], 2), round(100 * v["lwbs_rate"], 2),
                round(v["p95_urgent"], 2), round(100 * v["util"], 2), round(v["cost"], 1)]
               for p, v in R["shiftplan"].items()])
    print("done")


if __name__ == "__main__":
    main()
