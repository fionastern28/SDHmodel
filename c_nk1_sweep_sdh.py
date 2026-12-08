#!/usr/bin/env python3
"""
C-fiber input rate -> NK1 firing rate sweep (SDH / multi-comp model).

SDH companion to c_nk1_sweep.py (1-comp). Same seeds, same CSV columns,
so both models can be overlaid with:  python3 c_nk1_sweep.py --plot DIR1 DIR2

Loads cfg_mechanical.py / netParams_mechanical.py the way init_mechanical.py
does (files are not modified), keeps only the C-fiber pop and NK1 and the
C -> NK1 connections, drives the C fibers with Poisson input, and measures
NK1 firing rate. Trial k uses the same connectivity at every rate.

Each run writes one CSV:  <out>/<model>_rate<R>_trial<T>.csv
(default out = data/cfiber_sweep)

Run from the SDHmodel folder (with spkt_gen.py and the compiled mods).

RUN
  Test one run:
      python3 c_nk1_sweep_sdh.py --rate 10 --trial 0
  Full sweep (one core):
      python3 c_nk1_sweep_sdh.py
  Other pop names / files:
      python3 c_nk1_sweep_sdh.py --cpop C_PEP --target NK1 \
          --cfg cfg_mechanical.py --netparams netParams_mechanical.py

  Parallel (20 at a time):
      mkdir -p logs
      for r in 0 1 2 5 7 10 12 15 17 20 25; do for t in 0 1 2 3; do echo "$r $t"; done; done | \
        xargs -P 20 -n 2 sh -c 'python3 c_nk1_sweep_sdh.py --rate $0 --trial $1 > logs/log_sdh_r$0_t$1.txt 2>&1'

PLOT  (from the 1-comp folder)
      python3 c_nk1_sweep.py --plot data/cfiber_sweep /Users/fstern/Desktop/SDHmodel/data/cfiber_sweep
"""
import argparse
import csv
import os
import sys

DEFAULT_RATES = [0, 1, 2, 5, 7, 10, 12, 15, 17, 20, 25]   # Hz

# make the model folder (cwd) importable
sys.path.insert(0, os.getcwd())


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="SDH", help="label stored in the CSV (plot legend)")
    ap.add_argument("--cfg", default="cfg_mechanical.py")
    ap.add_argument("--netparams", default="netParams_mechanical.py")
    ap.add_argument("--cpop", default="C_PEP", help="C-fiber input population label")
    ap.add_argument("--target", default="NK1", help="population whose firing rate is measured")
    ap.add_argument("--rates", type=float, nargs="+", default=DEFAULT_RATES,
                    help="C-fiber Poisson rates (Hz) for the full sweep")
    ap.add_argument("--trials", type=int, default=4, help="trials per rate")
    ap.add_argument("--rate", type=float, help="run only this rate (use with --trial)")
    ap.add_argument("--trial", type=int, help="run only this trial index (0-based)")
    ap.add_argument("--duration", type=float, default=5000.0, help="sim length (ms)")
    ap.add_argument("--win", type=float, nargs=2, default=[0.0, 5000.0],
                    metavar=("START", "END"),
                    help="window (ms) for measuring target firing rate")
    ap.add_argument("--out", default="data/cfiber_sweep", help="folder for the per-run CSVs")
    ap.add_argument("--save-json", action="store_true",
                    help="also save the full NetPyNE JSON for every run (large)")
    a, _ = ap.parse_known_args()
    if (a.rate is None) != (a.trial is None):
        ap.error("--rate and --trial must be given together")
    if a.win[1] > a.duration:
        ap.error("--win END cannot be later than --duration")
    return a


def poisson_trains(rate, n_cells, t_stop, seed_base):
    """One independent Poisson train per cell (seed = seed_base + i).
    rate 0 -> one spike parked past the end of the sim (VecStim needs a
    non-empty vector), so the fiber is silent."""
    from spkt_gen import poisson_generator
    if rate <= 0:   # poisson_generator divides by rate
        return [[t_stop * 10.0] for _ in range(n_cells)]
    return [poisson_generator(rate=rate, t_start=0, t_stop=t_stop,
                              seed=seed_base + i).tolist()
            for i in range(n_cells)]


def pop_of(conds):
    return conds.get("popLabel", conds.get("pop"))


def run_one(a, rate, trial):
    from netpyne import sim

    # Load cfg + netParams as init_mechanical.py does
    # (netParams picks up cfg via `from __main__ import cfg`).
    simConfig, netParams = sim.readCmdLineArgs(simConfigDefault=a.cfg,
                                               netParamsDefault=a.netparams)

    # ---- keep only the C-fiber pop and the target pop ----
    all_pops = list(netParams.popParams.keys())
    missing = [p for p in (a.cpop, a.target) if p not in all_pops]
    if missing:
        sys.exit(f"Populations {missing} not found in {a.netparams}.\n"
                 f"Available populations: {all_pops}\n"
                 f"Pass the right names with --cpop / --target.")
    for p in all_pops:
        if p not in (a.cpop, a.target):
            del netParams.popParams[p]

    # ---- keep only  cpop -> target  connections ----
    kept = []
    for c in list(netParams.connParams.keys()):
        cp = netParams.connParams[c]
        if pop_of(cp["preConds"]) == a.cpop and pop_of(cp["postConds"]) == a.target:
            kept.append(c)
        else:
            del netParams.connParams[c]
    for k in list(netParams.stimSourceParams.keys()):
        del netParams.stimSourceParams[k]
    for k in list(netParams.stimTargetParams.keys()):
        del netParams.stimTargetParams[k]
    if not kept:
        sys.exit(f"No {a.cpop} -> {a.target} connections found in {a.netparams}")
    print(f"Connections kept: {kept}")

    # ---- C-fiber input at the requested rate (same seeds as c_nk1_sweep.py) ----
    n_c = netParams.popParams[a.cpop]["numCells"]
    seed_base = 1_000_000 * (trial + 1) + int(round(rate * 1000)) * 100
    netParams.popParams[a.cpop]["spkTimes"] = poisson_trains(rate, n_c, a.duration, seed_base)

    # ---- sim settings for a lean sweep ----
    simConfig.duration = a.duration
    simConfig.simLabel = f"{a.model}_rate{rate:g}_trial{trial}"
    simConfig.saveFolder = a.out
    simConfig.seeds = {"conn": 4311 + trial, "stim": 1214 + trial, "loc": 4121 + trial}
    simConfig.analysis = {}          # no plots popping up
    simConfig.recordTraces = {}      # no voltage traces (saves memory)
    simConfig.saveJson = bool(a.save_json)
    simConfig.savePickle = False
    simConfig.printPopAvgRates = list(a.win)
    simConfig.verbose = False

    sim.createSimulateAnalyze(netParams=netParams, simConfig=simConfig)

    # ---- target firing rate in the analysis window ----
    gids = set(sim.net.allPops[a.target]["cellGids"])
    spkt = list(sim.allSimData["spkt"])
    spkid = list(sim.allSimData["spkid"])
    t0, t1 = a.win
    n_spk = sum(1 for i, t in zip(spkid, spkt) if int(i) in gids and t0 <= t < t1)
    target_rate = n_spk / len(gids) / ((t1 - t0) / 1000.0)

    # same columns as c_nk1_sweep.py so its --plot can read these
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.model}_rate{rate:g}_trial{trial}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "cfiber_rate_hz", "trial", "target_pop", "target_rate_hz",
                    "n_target_cells", "n_target_spikes", "win_start_ms", "win_end_ms",
                    "duration_ms"])
        w.writerow([a.model, rate, trial, a.target, target_rate, len(gids), n_spk,
                    t0, t1, a.duration])
    print(f"[{a.model}] C={rate:g} Hz ({n_c} fibers) trial {trial}: "
          f"{a.target} = {target_rate:.3f} Hz -> {path}")

    sim.clearAll()
    return target_rate


def main():
    a = parse_args()
    sys.argv = [sys.argv[0]]   # stop netpyne seeing this script's own args
    if a.rate is not None:
        run_one(a, a.rate, a.trial)
        return
    for rate in a.rates:
        for trial in range(a.trials):
            print(f"\n=== {a.model}: C-fiber {rate:g} Hz, trial {trial + 1}/{a.trials} ===")
            run_one(a, rate, trial)


if __name__ == "__main__":
    main()