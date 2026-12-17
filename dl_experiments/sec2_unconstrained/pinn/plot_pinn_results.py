#!/usr/bin/env python3
"""Post-processing for PINN numerical experiments.

Generates the semilinear alpha-sweep PDF figures and LaTeX tables.

Usage::

    python dl_experiments/sec2_unconstrained/pinn/plot_pinn_results.py
"""

from __future__ import annotations

import argparse, json, math, os, sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_EXPERIMENTS_DIR = Path(__file__).resolve().parent
_RESULTS_DIR = _EXPERIMENTS_DIR / "results"
_SURVEY_DIR = _PROJECT_ROOT / "Numeric_OC_Survey"
_FIGURES_DIR = _SURVEY_DIR / "images" / "numexp-sec-2"
_TABLES_DIR = _SURVEY_DIR / "tables"

_METHOD_LABEL = {"kkt": "All-at-Once PINN", "direct": "Direct PINN", "alm": "ALM-hPINN"}


def _fmt(value: Any, kind: str = "g") -> str:
    if value is None or value == "":
        return "--"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(f):
        return "--"
    if math.isinf(f):
        return r"$\infty$" if f > 0 else r"$-\infty$"
    if kind == "int":
        return f"{int(round(f))}"
    if kind == "sci":
        mant, exp = f"{f:.2e}".split("e")
        return f"${mant}\\times 10^{{{int(exp)}}}$"
    if kind == "2f":
        return f"{f:.2f}"
    return f"{f:g}"


def _write_tabular(path: Path, header: list[str], rows: list[list[str]],
                   col_spec: str | None = None) -> Path:
    col_spec = col_spec or ("l" + "r" * (len(header) - 1))
    lines = [f"\\begin{{tabular}}{{{col_spec}}}", "\\toprule",
             " & ".join(header) + r" \\", "\\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def _load_results(results_dir: Path) -> list[dict]:
    all_results: list[dict] = []
    if not results_dir.exists():
        print(f"[warn] results dir not found: {results_dir}")
        return all_results
    for jf in sorted(results_dir.glob("*.json")):
        with open(jf) as f:
            data = json.load(f)
        if isinstance(data, list):
            all_results.extend(data)
        else:
            all_results.append(data)
    return all_results


def _make_alpha_sweep_figures(results: list[dict], out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib not available, skipping figures")
        return

    sweep = [r for r in results if r.get("problem") == "semilinear"]
    if not sweep:
        print("[warn] no semilinear sweep results")
        return

    colors = {"kkt": "C0", "direct": "C1", "alm": "C2"}
    markers = {"kkt": "o", "direct": "s", "alm": "^"}
    metrics = [
        ("err_u", "rel_err_u", r"Relative $L^2$ error of $u$"),
        ("err_y", "rel_err_y", r"Relative $L^2$ error of $y$"),
    ]
    out_dir.mkdir(parents=True, exist_ok=True)

    for key, fname_stem, ylabel in metrics:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for method in ["kkt", "direct", "alm"]:
            pts = sorted(
                [r for r in sweep if r.get("method") == method],
                key=lambda r: r.get("alpha", 1),
            )
            if not pts:
                continue
            alphas = [r["alpha"] for r in pts]
            vals = [r.get(key, float("nan")) for r in pts]
            ax.semilogx(alphas, vals,
                        marker=markers[method], color=colors[method],
                        label=_METHOD_LABEL.get(method, method),
                        markersize=6, linewidth=1.5)
        ax.set_xlabel(r"$\alpha$", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        out_path = out_dir / f"e7_pinn_alpha_{fname_stem}.pdf"
        fig.savefig(str(out_path), dpi=150)
        plt.close(fig)
        print(f"[fig] {out_path}")


def _make_alpha_sweep_tables(results: list[dict], out_dir: Path):
    sweep = [r for r in results if r.get("problem") == "semilinear"]
    if not sweep:
        return

    alphas = sorted({r["alpha"] for r in sweep})
    methods = ["kkt", "direct", "alm"]
    by = {(r.get("method"), r.get("alpha")): r for r in sweep}

    # Accuracy table: methods as rows, α as columns.
    acc_header = ["Method", "Metric"] + [_fmt(a, "sci") for a in sorted(alphas, reverse=True)]
    acc_body = []
    for m in methods:
        for metric, key in [("$\\|y_h-y^*\\|/\\|y^*\\|$", "err_y"),
                            ("$\\|u_h-u^*\\|/\\|u^*\\|$", "err_u")]:
            row = [_METHOD_LABEL[m] if key == "err_y" else "", metric]
            for a in sorted(alphas, reverse=True):
                r = by.get((m, a))
                row.append(_fmt(r.get(key) if r else None, "sci"))
            acc_body.append(row)
        if m != methods[-1]:
            acc_body.append(["\\addlinespace[2pt]"] + [""] * (len(acc_header) - 1))
    _write_tabular(out_dir / "e7_pinn_alpha_accuracy.tex", acc_header, acc_body)
    print(f"[tbl] {out_dir / 'e7_pinn_alpha_accuracy.tex'}")

    cost_header = [r"$\alpha$"] + [_METHOD_LABEL[m] for m in methods]
    cost_body = []
    for a in sorted(alphas, reverse=True):
        row = [_fmt(a, "sci")]
        for m in methods:
            r = by.get((m, a))
            row.append(_fmt(r.get("training_time_s") if r else None, "2f"))
        cost_body.append(row)
    _write_tabular(out_dir / "e7_pinn_alpha_cost.tex", cost_header, cost_body)
    print(f"[tbl] {out_dir / 'e7_pinn_alpha_cost.tex'}")




def main():
    parser = argparse.ArgumentParser(
        description="Generate PINN experiment figures and LaTeX tables")
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--figures-dir", type=str, default=None)
    parser.add_argument("--tables-dir", type=str, default=None)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    results_dir = Path(args.results_dir or _RESULTS_DIR)
    figures_dir = Path(args.figures_dir or _FIGURES_DIR)
    tables_dir = Path(args.tables_dir or _TABLES_DIR)

    results = _load_results(results_dir)
    if not results:
        print("[warn] no results found")
        return
    print(f"[load] {len(results)} result(s) from {results_dir}")

    if not args.no_figures:
        _make_alpha_sweep_figures(results, figures_dir)
    _make_alpha_sweep_tables(results, tables_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
