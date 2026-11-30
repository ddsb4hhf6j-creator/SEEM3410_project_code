import os, sys, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import clinic_sim as cs
from clinic_sim import Clinic, build_roster

BASE = dict(same_day_share=0.10, triage2=False, staggered=False, discipline="fcfs")
BEST = dict(BASE, same_day_share=0.35, triage2=True)

# instrument urgent waits
orig_finish = Clinic.finish
def finish(self, p):
    if p.acuity == 0 and p.wait_dd is not None:
        self.ut = getattr(self, "ut", [])
        self.ut.append((p.wait_triage or 0, p.wait_consult or 0, p.wait_dd))
    orig_finish(self, p)
Clinic.finish = finish

for name, cfg in [("A+B fcfs", BEST), ("A+B acuity", dict(BEST, discipline="acuity")),
                  ("A+B fasttrack", dict(BEST, discipline="fasttrack"))]:
    tr, co, dd = [], [], []
    per_day_p95 = []
    for r in range(120):
        seed = 1000 + r
        s = Clinic(cfg, seed)
        s.run(build_roster(seed, r % 5, cfg))
        for a, b, c in getattr(s, "ut", []):
            tr.append(a); co.append(b); dd.append(c)
        per_day_p95.append(cs.percentile([c for _, _, c in getattr(s, "ut", [])], 0.95))
    print(f"{name:16s} urgent n={len(dd)} mean={statistics.fmean(dd):5.1f} "
          f"pooled p90={cs.percentile(dd,0.9):5.1f} p95={cs.percentile(dd,0.95):5.1f} "
          f"| triage mean={statistics.fmean(tr):5.1f} p95={cs.percentile(tr,0.95):5.1f} "
          f"| consult mean={statistics.fmean(co):5.1f} p95={cs.percentile(co,0.95):5.1f} "
          f"| avg per-day p95={statistics.fmean(per_day_p95):5.1f}")
