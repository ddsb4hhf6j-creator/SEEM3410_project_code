"""Verification: compare the engine with the exact M/M/c result.

Arrivals are made stationary (constant Poisson rate), abandonment, diagnostics,
breaks and triage are switched off, and one stage remains: a c-server queue.
The simulated Lq, Wq and utilisation are compared with the Erlang-C formulas.
"""
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clinic_sim import Clinic, build_roster

TRIALS = [
    # lambda/hour, c, mean service (min)
    (10.0, 4, 14.0),
    (14.0, 4, 14.0),
    (18.0, 5, 12.0),
]


def erlang_c(lam_per_min, c, mean_service):
    a = lam_per_min * mean_service
    rho = a / c
    s = sum(a ** k / math.factorial(k) for k in range(c))
    top = a ** c / math.factorial(c)
    p0 = 1.0 / (s + top / (1.0 - rho))
    cdf = 1.0 - top / (1.0 - rho) * p0
    pw = 1.0 - cdf
    lq = pw * rho / (1.0 - rho)
    return lq, lq / lam_per_min, pw, rho


def run_case(lam_hour, c, mean_service, reps=60):
    cfg = dict(same_day_share=0.10, triage2=False, shift_plan="standard",
               discipline="fcfs", stationary=True, stationary_lambda=lam_hour,
               stationary_mean_service=mean_service, single_stage=True,
               horizon_min=20000.0, warmup_min=2000.0)
    cfg_phys = dict(cfg)
    # build a clinic with exactly c physicians by trimming the roster
    Lq, Wq, util, rho_obs = [], [], [], []
    for r in range(reps):
        sim = Clinic(cfg_phys, 5000 + r)
        # rebuild exactly c physicians so utilisation is measured on the right base
        base_ph = sim.physicians[0]
        sim.physicians = [dict(base_ph, id=i, busy=False, busy_min=0.0, ot_min=0.0)
                          for i in range(c)]
        sim.rooms = [510.0] * max(5, c)
        sim.run(build_roster(5000 + r, 0, cfg_phys))
        m = sim.metrics()
        horizon = 18000.0
        Lq.append(sim.area_consultq / horizon)
        Wq.append(sum(sim.all_consult_q_waits) / len(sim.all_consult_q_waits))
        util.append(sum(p["busy_min"] for p in sim.physicians) / (c * horizon))
        rho_obs.append(m["util"])
    return {
        "Lq": statistics.fmean(Lq), "Lq_sd": statistics.stdev(Lq),
        "Wq": statistics.fmean(Wq), "util": statistics.fmean(util),
    }


def main():
    print(f"{'lambda/h':>9} {'c':>2} {'E[S]':>6} | {'rho':>6} {'Lq_theory':>9} {'Lq_sim':>8} "
          f"{'Wq_th':>7} {'Wq_sim':>7} {'util_th':>8} {'util_sim':>8}")
    rows = []
    for lam, c, ms in TRIALS:
        lq_t, wq_t, pw, rho = erlang_c(lam / 60.0, c, ms)
        sim = run_case(lam, c, ms)
        print(f"{lam:9.1f} {c:2d} {ms:6.1f} | {rho:6.3f} {lq_t:9.4f} {sim['Lq']:8.4f} "
              f"{wq_t:7.3f} {sim['Wq']:7.3f} {rho:8.3f} {sim['util']:8.3f}")
        rows.append(dict(lam=lam, c=c, mean_service=ms, rho=rho, lq_theory=lq_t,
                         lq_sim=sim["Lq"], wq_theory=wq_t, wq_sim=sim["Wq"],
                         util_theory=rho, util_sim=sim["util"],
                         lq_rel_err=100 * (sim["Lq"] - lq_t) / lq_t))
    import json
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "mmc_validation.json")
    json.dump(rows, open(out, "w"), indent=1)
    print("\nrelative Lq error (%):", [round(r["lq_rel_err"], 1) for r in rows])


if __name__ == "__main__":
    main()
