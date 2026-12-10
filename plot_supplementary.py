#!/usr/bin/env python3
"""Generate Supplementary Figures S1-S9 for Subthreshold_NC_v2-29.

This is the SINGLE public entry point for all supplementary figures. It invokes
research analysis scripts under supplementary/source, then creates the exact
figure PDF filenames referenced by the submitted Supplementary Information.
Raw E-OBS and CMIP6 climate datasets are not included.

USAGE (from repository root):
    python plot_supplementary.py --list
    python plot_supplementary.py --dry-run --all
    python run.py observations                  # first prepare E-OBS products
    python run.py cmip6                         # first prepare CMIP6 products
    python run.py figures 4                     # prepares Fig4 common-grid file
    python plot_supplementary.py --all
    python plot_supplementary.py --figures S3 S8 S9
    python plot_supplementary.py --check

--all runs real scientific calculations (S4/S5/S6/S7 can be expensive). It does
NOT fabricate values or fall back to pre-rendered figures. --skip-existing will
only reuse already generated output PDF files.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "supplementary" / "source"
INVENTORY = ROOT / "cmip6_inventory" / "cmip6_tas_historical_ssp245_inventory.csv"
FIGDIR = ROOT / "figures" / "supplementary"
SUMMARY = ROOT / "diagnostics" / "ensemble" / "Fig7_validation_summary.json"

@dataclass(frozen=True)
class Figure:
    title: str
    source_output: Path
    manuscript_pdf: str
    dependencies: tuple[str, ...]

FIGURES = {
    "S1": Figure("Fixed absolute thresholds, matching and partial ranks",
        ROOT / "outputs/supplement/figureS6_absolute_threshold_geographic_control.pdf",
        "figureS1_nc_absolute_threshold_exceedance_expansion.pdf",
        ("observations", "S1 absolute-threshold calculation")),
    "S2": Figure("P90/P95/P97.5 historical percentile thresholds",
        ROOT / "outputs/threshold_sensitivity/figure_threshold_sensitivity.pdf",
        "figureS2_percentile_threshold_exceedance_expansion.pdf",
        ("observations", "Natural Earth country boundaries")),
    "S3": Figure("Crossed attribution: leave-one-model-out and institution sensitivity",
        FIGDIR / "FigS_Fig5_ensemble_robustness.pdf",
        "FigS_Fig5_ensemble_robustness.pdf", ("cmip6", "crossed response curves")),
    "S4": Figure("Nineteen initial-condition realisations from five models",
        FIGDIR / "FigS_multimember_internal_variability.pdf",
        "FigS_multimember_internal_variability.pdf", ("cmip6", "multimember CMIP6 cloud access")),
    "S5": Figure("Common +2 degree preindustrial global-warming-level sensitivity",
        FIGDIR / "FigS_common_GWL_sensitivity.pdf",
        "FigS_common_GWL_sensitivity.pdf", ("cmip6", "preindustrial piControl/historical/ssp245 data")),
    "S6": Figure("Prescribed warming: alternative metrics and crossed P95 frequency",
        FIGDIR / "FigS_metric_robustness_equalwarming_crossed.pdf",
        "FigS_metric_robustness_equalwarming_crossed.pdf", ("cmip6", "alternative metric diagnostics")),
    "S7": Figure("Future changes: P95 frequency, persistent days and P99 burden",
        FIGDIR / "FigS_metric_robustness_future.pdf",
        "FigS_metric_robustness_future.pdf", ("cmip6", "alternative metric diagnostics")),
    "S8": Figure("Variance diagnostics of crossed responses and original pairings",
        FIGDIR / "Supp_variance_diagnostics_revised.pdf",
        "Supp_variance_diagnostics_revised.pdf", ("cmip6", "Fig4 common grid and crossed response curves")),
    "S9": Figure("LOOCV and institution-exclusion response-error validation",
        FIGDIR / "FigS9_clean.pdf",
        "FigS9_clean.pdf", ("Figure 7", "unrounded cross-validation summary JSON")),
}


def command(path: str, *args: str, dry_run: bool = False) -> None:
    program = SOURCE / path
    if not program.is_file():
        raise FileNotFoundError(f"Missing original analysis script: {program}")
    cmd = [sys.executable, str(program), *map(str, args)]
    print("+", " ".join(cmd), flush=True)
    if dry_run:
        return
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def plot_s9(summary_file: Path, output_pdf: Path) -> None:
    """Plot UNROUNDED RMSEs from actual figure-7 model-level validations.

    Never use hard-coded published/rounded RMSE values to recompute the
    reported improvements. The result is produced by
    workflows/cmip6/source/07_model_evaluation_daily5deg.py.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    if not summary_file.is_file():
        raise FileNotFoundError(
            f"Required unrounded Figure 7 summary not found: {summary_file}\n"
            "Run 'python run.py cmip6' first (1985-2014 JJA, daily 5-degree aggregation before P95).")
    values = json.loads(summary_file.read_text())
    for key in ("LOOCV_rmse", "institution_heldout_model_weighted_rmse",
                "institution_heldout_institution_weighted_rmse", "n_models", "n_institutions"):
        if key not in values:
            raise ValueError(f"Figure 7 summary missing {key!r}: {summary_file}")
    if values["n_models"] != 22 or values["n_institutions"] != 14:
        raise ValueError("Supplementary Fig. S9 must use 22 models grouped into 14 institutions")
    if values.get("period") != "1985–2014 JJA":
        raise ValueError("Figure 7 summary does not confirm the manuscript's 1985-2014 JJA period")
    rows = np.asarray([
        values["LOOCV_rmse"],
        values["institution_heldout_model_weighted_rmse"],
        values["institution_heldout_institution_weighted_rmse"],
    ], dtype=float)
    if rows.shape != (3, 2) or not np.isfinite(rows).all() or np.any(rows <= 0):
        raise ValueError("Expected 3x2 finite, positive RMSE array: EHD-only, EHD+R1")
    improvements = 100.0 * (rows[:, 0] - rows[:, 1]) / rows[:, 0]
    labels = ["Leave-one-\nmodel-out",
              "Leave-one-\ninstitution-out\n(equal model weights)",
              "Leave-one-\ninstitution-out\n(equal institution weights)"]
    fig, ax = plt.subplots(figsize=(7.1, 4.1))
    x = np.arange(3)
    width = 0.33
    for k, (name, color) in enumerate([
        ("Historical EHD error only", "#4C78A8"),
        (r"Historical EHD + $R_1$ errors", "#D55E00"),
    ]):
        bars = ax.bar(x + (k - .5) * width, rows[:, k], width,
                      color=color, label=name)
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2, b.get_height() + .008,
                    f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    for k in range(3):
        top = rows[k].max() + .044
        ax.text(x[k], top, f"{improvements[k]:.1f}% lower RMSE",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel(r"Cross-validated RMSE ($^\circ$C d)")
    ax.set_ylim(0, max(rows.max() * 1.22, .65))
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_pdf, bbox_inches="tight")
    fig.savefig(output_pdf.with_suffix(".png"), dpi=500, bbox_inches="tight")
    plt.close(fig)
    print("S9 RMSE reductions from unrounded validation output:",
          ", ".join(f"{v:.2f}%" for v in improvements))


def compile_figure(number: str, *, summary: Path, dry_run: bool, resume: bool) -> None:
    if number == "S1":
        command("16_absolute_threshold_recruitment_robustness.py", dry_run=dry_run)
        command("22_supplement_S6_absolute_threshold_controls.py", dry_run=dry_run)
    elif number == "S2":
        command("11_threshold_sensitivity.py", dry_run=dry_run)
    elif number == "S3":
        command("09_fig5_ensemble_robustness.py", "--inventory", INVENTORY,
                dry_run=dry_run)
    elif number == "S4":
        options = ["--inventory", str(INVENTORY)]
        if resume: options += ["--resume"]
        command("10_multimember_internal_variability.py", *options, dry_run=dry_run)
    elif number == "S5":
        options = ["--inventory", str(INVENTORY)]
        if resume: options += ["--resume"]
        command("11_common_gwl_sensitivity.py", *options, dry_run=dry_run)
    elif number in ("S6", "S7"):
        options = ["--inventory", str(INVENTORY)]
        if resume: options += ["--resume"]
        command("12_metric_robustness_compute.py", *options, dry_run=dry_run)
        command("12b_metric_robustness_plot.py", dry_run=dry_run)
    elif number == "S8":
        command("new_fig6_sup2.py", "--cos-latitude-weights", dry_run=dry_run)
    elif number == "S9":
        print(f"+ generate S9 from {summary}")
        if not dry_run: plot_s9(summary, FIGURES["S9"].source_output)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="Generate all nine SI figures (default)")
    group.add_argument("--figures", nargs="+", choices=list(FIGURES), metavar="S#",
        help="Selected figures (S1 through S9)")
    parser.add_argument("--list", action="store_true", help="List mapping to manuscript PDF filenames")
    parser.add_argument("--dry-run", action="store_true", help="Show commands without accessing data")
    parser.add_argument("--check", action="store_true", help="Report available/missing final PDFs, no computations")
    parser.add_argument("--skip-existing", action="store_true", help="Skip scientific calculation when target PDF already exists")
    parser.add_argument("--resume", action="store_true", help="Use existing per-member checkpoints for expensive cloud scripts")
    parser.add_argument("--figure7-summary", type=Path, default=SUMMARY,
        help="Unrounded Figure 7 cross-validation summary JSON for S9")
    args = parser.parse_args()
    selected = args.figures or list(FIGURES)
    if args.list:
        for number in selected:
            item = FIGURES[number]
            print(f"{number} | {item.manuscript_pdf} | {item.title}")
        return
    FIGDIR.mkdir(parents=True, exist_ok=True)
    if args.check:
        missing = 0
        for number in selected:
            item = FIGURES[number]
            final = FIGDIR / item.manuscript_pdf
            exists = final.is_file() and final.stat().st_size > 500
            print(f"{'READY' if exists else 'MISSING'} {number}: {final}")
            missing += not exists
        if missing:
            raise SystemExit(f"{missing} supplementary figures are not yet generated")
        return
    # S6 and S7 are generated together by the same scientific source program.
    completed_metric_package = False
    for number in selected:
        item = FIGURES[number]
        final = FIGDIR / item.manuscript_pdf
        if args.skip_existing and final.is_file() and final.stat().st_size > 500:
            print(f"SKIP {number}: {final}")
            continue
        if number in ("S6", "S7") and completed_metric_package:
            # Both targets are generated in one execution.
            print(f"REUSE S6/S7 metric package for {number}")
        else:
            print(f"\n=== {number}: {item.title} ===", flush=True)
            compile_figure(number, summary=args.figure7_summary,
                           dry_run=args.dry_run, resume=args.resume)
            if number in ("S6", "S7"):
                completed_metric_package = True
        if args.dry_run:
            print(f"-> {final}")
            continue
        source = item.source_output
        if not source.is_file() or source.stat().st_size < 500:
            raise FileNotFoundError(f"{number}: source analysis did not generate expected PDF: {source}")
        if source.resolve() != final.resolve():
            shutil.copyfile(source, final)
        print(f"WROTE {number}: {final}")
    if not args.dry_run:
        print("\nAll requested Supplementary Figure PDFs were generated from computed analysis results.")


if __name__ == "__main__":
    main()
