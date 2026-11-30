import os, sys, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clinic_sim import Clinic, build_roster

BASE = dict(same_day_share=0.10, triage2=False, staggered=False, discipline="fcfs")
BEST = dict(BASE, same_day_share=0.35, triage2=True)


def run(cfg, reps=120):
    rows = []
    for r in range(reps):
        seed = 1000 + r
        s = Clinic(cfg, seed)
        s.run(build_roster(seed, r % 5, cfg))
        rows.append(s.metrics())
    return {k: statistics.fmean(x[k] for x in rows)
            for k in ["p90_wait", "lwbs_rate", "p95_urgent", "urgent_p90", "util", "cost", "ot_min", "mean_wait"]}


for name, cfg in [
    ("base fcfs", BASE),
    ("base acuity", dict(BASE, discipline="acuity")),
    ("base fasttrack", dict(BASE, discipline="fasttrack")),
    ("base appt", dict(BASE, discipline="appt")),
    ("A+B fcfs", BEST),
    ("A+B acuity", dict(BEST, discipline="acuity")),
    ("A+B fasttrack", dict(BEST, discipline="fasttrack")),
    ("A+B appt", dict(BEST, discipline="appt")),
    ("A+B+5th", dict(BEST, extra_physician=True)),
    ("A+B+5th acuity", dict(BEST, extra_physician=True, discipline="acuity")),
    ("A+B+5th fasttrack", dict(BEST, extra_physician=True, discipline="fasttrack")),
]:
    m = run(cfg)
    print(f"{name:22s} p90={m['p90_wait']:6.1f} mean={m['mean_wait']:5.1f} lwbs={100*m['lwbs_rate']:5.1f}% "
          f"p95u={m['p95_urgent']:5.1f} up90={m['urgent_p90']:5.1f} util={100*m['util']:5.1f}% "
          f"cost={m['cost']:7.0f} ot={m['ot_min']:5.1f}")
