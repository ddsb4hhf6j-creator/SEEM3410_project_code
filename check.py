import sys, time
sys.path.insert(0, "/Users/qqkiuuu/Downloads/seem3410/project/sim")
from clinic_sim import Clinic, build_roster

BASE = dict(same_day_share=0.10, triage2=False, staggered=False, discipline="fcfs")

t0 = time.time()
res = []
for d in range(40):
    cfg = dict(BASE)
    roster = build_roster(1000 + d, d % 5, cfg)
    c = Clinic(cfg, 1000 + d)
    c.run(roster)
    m = c.metrics()
    res.append(m)
    if d < 5:
        print(d, {k: round(v, 2) if isinstance(v, float) else v for k, v in m.items() if k != "by_hour"})

def mean(k):
    return sum(r[k] for r in res) / len(res)

for k in ["arrive", "served", "lwbs_rate", "mean_wait", "p90_wait", "p95_wait", "p95_urgent",
          "mean_triage_wait", "mean_consult_wait", "mean_visit", "util", "ot_min", "cost"]:
    print(f"{k:20s} {mean(k):9.2f}")
print("elapsed", round(time.time() - t0, 2), "s for", len(res), "days")
