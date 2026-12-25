"""Benchmark every model on every dataset with a rolling-origin backtest.

    python -m fclab.run --horizon 12 --origins 24
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import data
from .backtest import interval_coverage, rolling_origin
from .models import default_models


def plot(series, model, horizon, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = series.to_numpy()
    train, test = y[:-horizon], y[-horizon:]
    fc = model.fit(train).predict(horizon)
    x = np.arange(len(y))
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(x[:-horizon], train, color="#444", label="history")
    ax.plot(x[-horizon:], test, color="#1f77b4", label="actual")
    ax.plot(x[-horizon:], fc, color="#d62728", linestyle="--", label=model.name)
    ax.set_title(f"{series.name}: last {horizon} months held out")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--origins", type=int, default=24)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    md = ["# Rolling-origin backtest", "",
          f"Horizon {args.horizon} months, {args.origins} forecast origins per series, one step apart. "
          "Each model is refitted at every origin using only data before it. Lower is better; "
          "MASE below 1 beats the seasonal naive forecast made in-sample.", ""]
    all_results = {}
    for name, (_, _, _, desc) in data.DATASETS.items():
        series, period = data.load(name)
        y = series.to_numpy()
        md += [f"## {name}: {desc} ({len(y)} months)", "",
               "| Model | MASE | MAPE % | MAE | RMSE | Fit time (s) |", "|---|---|---|---|---|---|"]
        res = {}
        for m in default_models(period):
            t0 = time.time()
            summary, _, errors = rolling_origin(m, y, args.horizon, args.origins, period)
            summary["seconds"] = round(time.time() - t0, 1)
            res[m.name] = (summary, errors, m)
        for mname, (s, _, _) in sorted(res.items(), key=lambda kv: kv[1][0]["mase"]):
            md.append(f"| {mname} | {s['mase']:.3f} | {s['mape']:.2f} | {s['mae']:.1f} | {s['rmse']:.1f} | {s['seconds']} |")
        best = min(res, key=lambda k: res[k][0]["mase"])
        errs = res[best][1]
        half = len(errs) // 2
        cov = interval_coverage(errs[:half], errs[half:], 0.8)
        md += ["", f"Best: **{best}**. Empirical 80% interval (from the first {half} origins' errors) "
               f"covered **{cov:.0%}** of actual values in the last {len(errs) - half} origins.", ""]
        png = out / f"{name}_forecast.png"
        plot(series, res[best][2], args.horizon, png)
        md += [f"![{name} forecast]({png.name})", ""]
        all_results[name] = {k: v[0] for k, v in res.items()} | {"best": best, "interval_80_coverage": cov}
        print(f"{name}: best={best} MASE={res[best][0]['mase']:.3f}")
    (out / "backtest.md").write_text("\n".join(md) + "\n")
    (out / "backtest.json").write_text(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
