"""Benchmark: symprog FX tensorization vs KLay vs levelized FX (ported from lmprog).

All approaches evaluate the same SDD for random 3-CNFs, with the same weights, batch
size and hardware, and are checked against `Solver.query()` before timing.

Columns (``tc`` = ``torch.compile`` with ``--backend``, inductor by default):

    fx        `Solver.tensorize()`: one tensor op per arithmetic op, eager
    fx_tc     the same, compiled; input `[B, D]` (as the module is called)
    fx_tcT    `SymbolicFxModule.compile()`: compiled with batch-last graph inputs
              `[D, B]` (see below); timing includes the transposing copy of `[B, D]`
    klay      `Solver.tensorize(backend="klay")`, segment reductions per layer
    klay_tc   the same, compiled
    lv        levelized FX (benchmarks/levelized_fx.py), one op per (depth, op type)
    lv_tc     the same, compiled

With a CUDA GPU, the tables add the ``*_gpu`` columns (MPS is not benchmarked).

Why ``fx_tcT``: inductor turns a tensorized circuit into straight-line C++ loops over
the batch. With the packed `[B, D]` input each variable is a strided load, so inductor
does not vectorize the loops and relies on the C++ compiler auto-vectorizing them,
which fails for large circuits (a ~3x slow-down beyond ~1-2k ops). With a `[D, B]`
input the loads are contiguous and inductor emits explicit SIMD code.

Usage::

    PYTHONHASHSEED=0 python benchmarks/compare_klay.py
    PYTHONHASHSEED=0 python benchmarks/compare_klay.py --ratio 0.5 --ns 20 40 60 80 --batch 1024

Fix PYTHONHASHSEED to compare runs: the SDD compilation order follows string set
iteration, and the circuit size varies up to ~2.5x with the seed for the same formula.

macOS: if inductor fails at the link step with "tapi error: malformed file ... unknown
architecture", the Command Line Tools linker is older than the default SDK; point it at
an older one, e.g. ``SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk``.
"""
import argparse
import os
import random
import statistics
import sys
import time
import warnings

## benchmark the symprog of this checkout, not an installed copy
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)

import torch

from symprog.solvers import Solver
from levelized_fx import compile_levelized

try:
    import klay  # noqa: F401
    HAS_KLAY = True
except ImportError:
    HAS_KLAY = False

warnings.filterwarnings("ignore")
## each (module, shape, device) is a separate dynamo compilation; the default limit of 8
## is reached quickly, after which dynamo silently falls back to eager
torch._dynamo.config.cache_size_limit = 256


## ── setup ────────────────────────────────────────────────────────────────────

def random_cnf(n: int, ratio: float, seed: int):
    rng = random.Random(seed)
    names = [f"x{i}" for i in range(n)]
    clauses = []
    for _ in range(round(n * ratio)):
        lits = [f"Not({v})" if rng.random() < 0.5 else v for v in rng.sample(names, 3)]
        clauses.append(f"Or({lits[0]}, Or({lits[1]}, {lits[2]}))")
    weights = {v: random.Random(seed * 1000 + i).uniform(0.1, 0.9) for i, v in enumerate(names)}
    sol = Solver()
    sol.add(clauses)
    sol.add_weights(weights)
    return sol, weights


def gpu_device() -> str | None:
    ## CUDA only: on MPS, inductor's Metal kernels exceed Metal's 31 buffer arguments for
    ## mid-sized circuits, and eager per-op dispatch is slow, so MPS numbers mean little
    return "cuda" if torch.cuda.is_available() else None


def check_backend(backend: str) -> str:
    """Compiles a tiny function, so a broken toolchain fails once, with a hint."""
    try:
        torch.compile(lambda t: t * 2 + 1, backend=backend)(torch.ones(8))
        return backend
    except Exception as e:
        print(f"!! torch.compile(backend={backend!r}) failed: {type(e).__name__}")
        if sys.platform == "darwin":
            print("!! on macOS, try SDKROOT=<older SDK> (see this file's docstring)")
        print("!! falling back to backend='eager': compiled columns will show no speed-up")
        torch._dynamo.reset()
        return "eager"


def make_compiled(fn, backend: str, device: str):
    ## no CUDA graphs, so repeated calls pay the real kernel costs (KLay cannot use them)
    opts = {"triton.cudagraphs": False} if device == "cuda" and backend == "inductor" else None
    return torch.compile(fn, backend=backend, options=opts)


def batch_last(fx_mod, backend: str, device: str):
    """`fx_mod` compiled with `SymbolicFxModule.compile` (batch-last graph inputs)."""
    opts = {"triton.cudagraphs": False} if device == "cuda" and backend == "inductor" else None
    return fx_mod.compile(batch_last=True, backend=backend, options=opts)


def fx_ops(fx_mod) -> int:
    return sum(
        1 for nd in fx_mod.gm.graph.nodes
        if nd.op == "call_function" and nd.target is not torch.select
    )


## ── timing ───────────────────────────────────────────────────────────────────

def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def bench(fn, x, device: str = "cpu", warmup: int = 10, reps: int = 100) -> float:
    """Milliseconds per call (CUDA: measured with events, excluding Python overhead)."""
    for _ in range(warmup):
        fn(x)
    sync(device)
    if device == "cuda":
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            fn(x)
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / reps
    t0 = time.perf_counter()
    for _ in range(reps):
        fn(x)
    sync(device)
    return (time.perf_counter() - t0) * 1e3 / reps


## ── one instance ─────────────────────────────────────────────────────────────

def build_modules(sol, backend: str, device: str) -> dict:
    """All approaches on `device`, as name -> (callable, takes_batch_first_input)."""
    fx_mod = sol.tensorize().to(device)
    mods = {
        "fx": fx_mod,
        "fx_tc": make_compiled(sol.tensorize().to(device), backend, device),
        "fx_tcT": batch_last(sol.tensorize().to(device), backend, device),
    }
    if HAS_KLAY:
        mods["klay"] = sol.tensorize(backend="klay").to(device)
        mods["klay_tc"] = make_compiled(sol.tensorize(backend="klay").to(device), backend, device)
    try:
        mods["lv"] = compile_levelized(fx_mod).to(device)
        mods["lv_tc"] = make_compiled(compile_levelized(fx_mod).to(device), backend, device)
    except ValueError as e:
        print(f"   (levelized FX skipped: {e})")
    return mods


def run_instance(n, ratio, seed, batch, backend, devices, reps):
    sol, weights = random_cnf(n, ratio, seed)
    ref = float(sol.query().inference)
    fx_mod = sol.tensorize()
    names = fx_mod.input_symbols
    x = torch.tensor([weights[s] for s in names]).expand(batch, -1).contiguous()

    info = {"sdd": sol._formula_obj.size(), "ops": fx_ops(fx_mod)}
    times = {}
    for device in devices:
        xd = x.to(device)
        suffix = "" if device == "cpu" else "_gpu"
        mods = build_modules(sol, backend, device)
        for name, mod in mods.items():
            t0 = time.perf_counter()
            try:
                out = mod(xd)  ## also triggers compilation
            except Exception as e:
                ## report the column as nan instead of losing the row
                print(f"   n={n} seed={seed} {name}{suffix} failed: {type(e).__name__}: "
                      f"{str(e).strip().splitlines()[-1][:120]}")
                times[name + suffix] = float("nan")
                continue
            if name.endswith(("_tc", "_tcT")):
                info[f"compile_s:{name}{suffix}"] = time.perf_counter() - t0
            got = out.reshape(-1)[0].item()
            if abs(got - ref) > 1e-4 * max(1.0, abs(ref)):
                raise AssertionError(f"{name}{suffix}: {got} != reference {ref}")
            times[name + suffix] = bench(mod, xd, device=device, reps=reps)
    return info, times


## ── main ─────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ns", type=int, nargs="+", default=[10, 15, 20, 25, 30])
    p.add_argument("--ratio", type=float, default=3.5,
                   help="clauses per variable (3.5: dense, near the phase transition; "
                        "0.5: sparse, as in KLay's SDD benchmark)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--batch", type=int, nargs="+", default=[1, 256, 1024])
    p.add_argument("--backend", default=os.environ.get("COMPILE_BACKEND", "inductor"))
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--reps", type=int, default=100)
    args = p.parse_args()

    if os.environ.get("PYTHONHASHSEED") is None:
        print("!! PYTHONHASHSEED is not set: circuit sizes (and timings) vary between runs")
    if not HAS_KLAY:
        print("!! klay is not installed (pip install 'symprog[klay]'): KLay columns skipped")
    backend = check_backend(args.backend)
    gpu = None if args.no_gpu else gpu_device()
    devices = ["cpu"] + ([gpu] if gpu else [])
    print(f"torch {torch.__version__}  backend={backend}  devices={devices}  "
          f"ratio={args.ratio}  seeds={args.seeds}  (median over seeds, ms per call)")

    for batch in args.batch:
        print(f"\n=== B={batch} ===")
        header = None
        for n in args.ns:
            infos, rows = [], []
            for seed in args.seeds:
                torch._dynamo.reset()
                try:
                    info, times = run_instance(n, args.ratio, seed, batch, backend, devices, args.reps)
                except Exception as e:
                    print(f"  n={n} seed={seed}: ERROR {type(e).__name__}: {e}")
                    continue
                infos.append(info)
                rows.append(times)
            if not rows:
                continue
            cols = list(rows[0])
            if header is None:
                header = cols
                print(f"  {'n':>3} {'sdd':>6} {'ops':>6} " + " ".join(f"{c:>10}" for c in cols)
                      + f" {'compile_s':>10}")
            def med(key, src):
                vals = [r[key] for r in src if key in r and r[key] == r[key]]  ## skip nan
                return statistics.median(vals) if vals else float("nan")
            compile_s = med("compile_s:fx_tc", infos)
            print(f"  {n:>3} {med('sdd', infos):>6.0f} {med('ops', infos):>6.0f} "
                  + " ".join(f"{med(c, rows):>10.3f}" for c in cols)
                  + f" {compile_s:>10.1f}", flush=True)


if __name__ == "__main__":
    main()
