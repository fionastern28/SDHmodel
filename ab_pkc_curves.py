#!/usr/bin/env python3
"""
Ab-fiber input rate  ->  PKC neuron firing rate.   [SDH / multi-comp model]

Companion to the 1-comp ab_pkc_sweep.py, so the two curves can be overlaid.

Builds the network from your existing cfg_mechanical.py / netParams_mechanical.py
(loaded the same way init_mechanical.py does), then, WITHOUT editing those files,
strips the network down to:
    populations : Ab_SAI + Ab_SAII (both driven at the sweep rate) + PKC
    connections : only  Ab_SAI -> PKC  and  Ab_SAII -> PKC  (AMPA + NMDA)
Every other population, connection and stim source is removed for these runs,
so this is the DIRECT Ab -> PKC input/output curve.

For each Ab rate, runs N trials (default 4). Each trial uses its own seed for
connectivity and for the Poisson Ab spike trains. Trial k uses the same
connectivity seed at every rate, so the curves are paired across rates.

Seeds match the 1-comp script: fiber i (counted across Ab_SAI then Ab_SAII)
gets seed  seed_base + i,  with the same seed_base formula. Same cfg.seeds too.

Each single run writes one small CSV row file:
    <out>/<model>_<target>_rate<R>_trial<T>.csv
with the same columns as the 1-comp script, plus n_input_fibers:
    model, input_pop, ab_rate_hz, trial, target_pop, target_rate_hz,
    n_target_cells, n_target_spikes, win_start_ms, win_end_ms, duration_ms,
    n_input_fibers
plot_ab_pkc_curves.py reads these (from one or more models) and overlays them.

Run from inside the SDHmodel folder (with spkt/ and the compiled mods):

  # whole sweep, one core
  python3 ab_pkc_sweep_sdh.py

  # custom rates / trials
  python3 ab_pkc_sweep_sdh.py --rates 0 1 2 5 10 20 40 --trials 4

  # one run (for running in parallel, see below)
  python3 ab_pkc_sweep_sdh.py --rate 10 --trial 2

  # only one fiber type, or other files / pop names
  python3 ab_pkc_sweep_sdh.py --inpops Ab_SAI --model SDH_SAI
  python3 ab_pkc_sweep_sdh.py --cfg cfg_mechanical.py --netparams netParams_mechanical.py \
      --inpops Ab_SAI Ab_SAII --target PKC

  PARALLEL (20 cores), default rates x 4 trials:
  mkdir -p logs
  for r in $(python3 -c "import ab_pkc_sweep as s; print(*s.DEFAULT_RATES)"); do for t in 0 1 2 3; do echo "$r $t"; done; done | \\
  xargs -P 20 -n 2 sh -c 'python3 ab_pkc_sweep.py --rate $0 --trial $1 --duration 6000 --win 2000 6000 > logs/log_sdh_pkc_r$0_t$1.txt 2>&1'
"""
import argparse
import csv
import os
import sys

DEFAULT_RATES = [0, 1, 2, 5, 7, 10, 12, 15, 17, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90]   # Hz

# make the model folder (cwd) importable
sys.path.insert(0, os.getcwd())


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="SDH", help="label stored in the CSV (used for overlaying)")
    ap.add_argument("--cfg", default="cfg_mechanical.py")
    ap.add_argument("--netparams", default="netParams_mechanical.py")
    ap.add_argument("--inpops", nargs="+", default=["Ab_SAI", "Ab_SAII"],
                    help="Ab-fiber input population labels (all driven at the same rate)")
    ap.add_argument("--target", default="PKC", help="population whose firing rate is measured")
    ap.add_argument("--rates", type=float, nargs="+", default=DEFAULT_RATES,
                    help="Ab Poisson rates (Hz) for the full sweep")
    ap.add_argument("--trials", type=int, default=4, help="trials per rate")
    ap.add_argument("--rate", type=float, help="run only this rate (use with --trial)")
    ap.add_argument("--trial", type=int, help="run only this trial index (0-based)")
    ap.add_argument("--duration", type=float, default=10000.0, help="sim length (ms)")
    ap.add_argument("--win", type=float, nargs=2, default=[2000.0, 10000.0],
                    metavar=("START", "END"),
                    help="window (ms) for measuring target firing rate; skips the start-up transient")
    ap.add_argument("--out", default="data/ab_pkc_sweep", help="folder for the per-run CSVs")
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
    rate 0 -> one spike parked past the end of the sim (VecStim wants a
    non-empty vector), so the fiber is silent. Same as the 1-comp script."""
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

    # Load cfg + netParams exactly as init_mechanical.py does
    # (netParams picks up cfg via `from __main__ import cfg`).
    simConfig, netParams = sim.readCmdLineArgs(simConfigDefault=a.cfg,
                                               netParamsDefault=a.netparams)

    # ---- keep only the Ab pops and the target pop ----
    keep_pops = set(a.inpops) | {a.target}
    for p in list(netParams.popParams.keys()):
        if p not in keep_pops:
            del netParams.popParams[p]
    missing = [p for p in keep_pops if p not in netParams.popParams]
    if missing:
        sys.exit(f"Populations {missing} not found in {a.netparams}")

    # ---- keep only  Ab pops -> target  connections ----
    kept = []
    for c in list(netParams.connParams.keys()):
        cp = netParams.connParams[c]
        if pop_of(cp["preConds"]) in a.inpops and pop_of(cp["postConds"]) == a.target:
            kept.append(c)
        else:
            del netParams.connParams[c]
    for k in list(netParams.stimSourceParams.keys()):
        del netParams.stimSourceParams[k]
    for k in list(netParams.stimTargetParams.keys()):
        del netParams.stimTargetParams[k]
    if not kept:
        sys.exit(f"No {a.inpops} -> {a.target} connections found in {a.netparams}")
    print(f"Connections kept: {kept}")

    # ---- Ab input at the requested rate (replaces the 500 Hz base + pulse trains) ----
    seed_base = 1_000_000 * (trial + 1) + int(round(rate * 1000)) * 100
    offset = 0
    n_fibers = 0
    for p in a.inpops:
        n = netParams.popParams[p]["numCells"]
        netParams.popParams[p]["spkTimes"] = poisson_trains(rate, n, a.duration, seed_base + offset)
        offset += n
        n_fibers += n

    # ---- sim settings for a lean sweep ----
    simConfig.duration = a.duration
    simConfig.simLabel = f"{a.model}_{a.target}_rate{rate:g}_trial{trial}"
    simConfig.saveFolder = a.out
    simConfig.seeds = {"conn": 4311 + trial, "stim": 1214 + trial, "loc": 4121 + trial}
    simConfig.analysis = {}          # no raster/conn/trace plots popping up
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

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.model}_{a.target}_rate{rate:g}_trial{trial}.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "input_pop", "ab_rate_hz", "trial", "target_pop", "target_rate_hz",
                    "n_target_cells", "n_target_spikes", "win_start_ms", "win_end_ms",
                    "duration_ms", "n_input_fibers"])
        w.writerow([a.model, "+".join(a.inpops), rate, trial, a.target, target_rate, len(gids),
                    n_spk, t0, t1, a.duration, n_fibers])
    print(f"[{a.model}] Ab={rate:g} Hz ({n_fibers} fibers) trial {trial}: "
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
            print(f"\n=== {a.model}: Ab {rate:g} Hz -> {a.target}, trial {trial + 1}/{a.trials} ===")
            run_one(a, rate, trial)


if __name__ == "__main__":
    main()