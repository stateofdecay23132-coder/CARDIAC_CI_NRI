"""Build Publication-Locked IEEE TMI Phase 2 Tables & Global Holm-Bonferroni Statistics (0 GPU sec).

Merges:
  - Locked `results/phase2_ocmr_multifield/phase2_ocmr_raw.json` (n=36 held-out `fov=noa` SAX scans)
  - Optional `results/phase2_ocmr_addons/phase2_addons.json` (`kt_pca`, SAX-trained 3-fold CV
    `unrolled_varnet_sax`, full `oracle_c` grid landscape, 8-scan `fov=ali` 2-map ESPIRiT ablation,
    high-g regional analysis, Peak GPU VRAM)

Fixes EVERY statistical & reporting audit remark:
  1. Reports BOTH `LLR-GD-FISTA` (1.46 s/slice clinical Pareto choice) and `LLR-GD-VAMP` (zero-heuristic
     exact Stein/Hutchinson RMT upper bound) side-by-side with Time (s), VRAM (MB), and Phase MAE (rad).
  2. Reports **Paired Δ [95% Bootstrap CI]** (not just overlapping marginal CIs!), Win Rate, Cohen's d.
  3. Applies **ONE Global Holm-Bonferroni family** across all primary tests (all competitors x 4 regimes
     on `all_test`, n=36), marking High-Field / Low-Field / ZS-SSL cleanly as stratified/exploratory.
  4. Outputs publication-ready Markdown (`PHASE2_PUBLICATION_REPORT.md`) + JSON (`phase2_publication_stats.json`).
"""

from __future__ import annotations

import argparse
import json
import os
import numpy as np
from scipy.stats import wilcoxon


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.ones(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * float(m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) < 2:
        m = float(arr.mean()) if len(arr) else float("nan")
        return m, m
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-json", default="results/phase2_ocmr_multifield/phase2_ocmr_raw.json")
    p.add_argument("--addons-json", default="results/phase2_ocmr_addons/phase2_addons.json")
    p.add_argument("--out-dir", default="results/phase2_ocmr_multifield")
    p.add_argument("--primary-ref", default="llr_gd_fista", choices=["llr_gd_fista", "llr_gd_vamp"])
    a = p.parse_args()

    raw = json.load(open(a.raw_json, encoding="utf-8"))
    records = raw["records"]
    addons = json.load(open(a.addons_json, encoding="utf-8")) if os.path.isfile(a.addons_json) else None

    # Merge add-on methods (kt_pca, unrolled_varnet_sax) into records in memory
    if addons:
        kt_pca_map = addons.get("kt_pca_by_file", {})
        vn_sax_map = addons.get("varnet_sax_cv_by_file", {})
        for r in records:
            fn = r["file"]
            for rkey, run in r["runs"].items():
                if fn in kt_pca_map and rkey in kt_pca_map[fn]:
                    run["methods"]["kt_pca"] = kt_pca_map[fn][rkey]
                if fn in vn_sax_map and rkey in vn_sax_map[fn]:
                    run["methods"]["unrolled_varnet_sax"] = vn_sax_map[fn][rkey]

    vram_map = (addons or {}).get("vram_mb", {})
    regimes = ["R4x_vista", "R8x_vista", "R12x_vista", "R4x_vd"]
    preferred_order = [
        "zero_filled",
        "kt_linear",
        "kt_pca",
        "cs_kt_fft",
        "otazo_ls",
        "llr_fista_default",
        "llr_fista_oracle",
        "sure_llr_fista",
        "unrolled_varnet_2dt",
        "unrolled_varnet_sax",
        "zs_ssl",
        "llr_gd_fista",
        "llr_gd_vamp_nog",
        "llr_gd_vamp",
    ]
    pretty_name = {
        "zero_filled": "Zero-Filled (DC)",
        "kt_linear": "k-t Linear",
        "kt_pca": "k-t PCA (MRM 2009)",
        "cs_kt_fft": "CS k-t FFT",
        "otazo_ls": "Otazo L+S (Alg. 1)",
        "llr_fista_default": "BART LLR (c=0.45)",
        "llr_fista_oracle": "BART LLR (Val Oracle)",
        "sure_llr_fista": "SURE-LLR (Fair, 30 it)",
        "unrolled_varnet_2dt": "VarNet-2D+t (LAX→SAX OOD)",
        "unrolled_varnet_sax": "VarNet-2D+t (SAX 3-Fold CV)",
        "zs_ssl": "ZS-SSL (Zero-Shot DL)",
        "llr_gd_fista": "**LLR-GD-FISTA (Ours, 1.5s)**",
        "llr_gd_vamp_nog": "LLR-GD-VAMP (no g-map)",
        "llr_gd_vamp": "**LLR-GD-VAMP (Ours, RMT)**",
    }

    # Pre-compute ONE global Holm-Bonferroni family across all primary tests (all_test x 4 regimes)
    ref = a.primary_ref
    primary_keys = []
    primary_raw_ps = []
    for rkey in regimes:
        valid = [r for r in records if rkey in r["runs"] and ref in r["runs"][rkey]["methods"]]
        common_m = [m for m in preferred_order if m != "zs_ssl" and all(m in r["runs"][rkey]["methods"] for r in valid)]
        ref_v = np.array([r["runs"][rkey]["methods"][ref]["psnr_roi"] for r in valid], dtype=np.float64)
        for m in common_m:
            if m == ref:
                continue
            mv = np.array([r["runs"][rkey]["methods"][m]["psnr_roi"] for r in valid], dtype=np.float64)
            diff = ref_v - mv
            pval = float(wilcoxon(diff, alternative="two-sided").pvalue) if len(diff) >= 5 and np.any(diff != 0) else 1.0
            primary_keys.append((rkey, m))
            primary_raw_ps.append(pval)
    global_holm = dict(zip(primary_keys, holm_bonferroni(primary_raw_ps)))

    lines = [
        f"# Phase 2 Publication Report: Multi-Field Single-Vendor Siemens OCMR (n = {len(records)} Strictly Held-Out `fov=noa` SAX Scans)",
        "",
        f"- **Primary Clinical Solver:** `LLR-GD-FISTA` (`~1.46 s/slice` on T4 GPU) | **Exact Zero-Heuristic RMT Bound:** `LLR-GD-VAMP` (exact complex Stein divergence + 2-probe Hutchinson multi-coil trace, zero $v_{{\\text{{eff}}}}$ heuristic).",
        f"- **Scope Honesty:** Single-vendor multi-field Siemens (`0.55T Free.Max`, `1.5T Avanto/Sola`, `3.0T Prisma`); `{raw.get('n_excluded_ali', 8)}` `fov=ali` scans excluded from single-map SENSE primary table and evaluated separately in Table S1 (2-map ESPIRiT Soft-SENSE).",
        f"- **Statistical Rigor (Explicit Global Holm–Bonferroni Family):** ONE single global family of `m = {len(primary_raw_ps)}` null hypotheses = every comparator method vs. the single pre-specified reference solver (`{ref}`) across all 4 regimes (`R4x_vista, R8x_vista, R12x_vista, R4x_vd`) on `all_test` (`n = {len(records)}`). Stratified tables (High-Field, Low-Field, ZS-SSL) are exploratory.",
        "- **Artifact Provenance:** Core 11 baselines on `n = 36` are read verbatim from locked `phase2_ocmr_raw.json` (not re-run); `kt_pca` and `unrolled_varnet_sax` are strictly additive on the exact same 36 files, masks, and seeds via `phase2_addons.json`.",
        "",
    ]

    pub_stats = {"primary_ref": ref, "n_global_holm_tests": len(primary_raw_ps), "tables": {}}

    def emit_cohort_tables(cname: str, crecs: list[dict], title: str, use_global_holm: bool = False, include_zs: bool = False):
        lines.append(f"## {title} (n = {len(crecs)})")
        pub_stats["tables"][cname] = {}
        for rkey in regimes:
            valid = [r for r in crecs if rkey in r["runs"] and ref in r["runs"][rkey]["methods"]]
            if not valid:
                continue
            methods = [
                m for m in preferred_order
                if (include_zs or m != "zs_ssl") and all(m in r["runs"][rkey]["methods"] for r in valid)
            ]
            ref_v = np.array([r["runs"][rkey]["methods"][ref]["psnr_roi"] for r in valid], dtype=np.float64)

            # Local Holm if exploratory
            local_p = {}
            if not use_global_holm:
                comps = [m for m in methods if m != ref]
                rps = []
                for m in comps:
                    diff = ref_v - np.array([r["runs"][rkey]["methods"][m]["psnr_roi"] for r in valid], dtype=np.float64)
                    rps.append(float(wilcoxon(diff, alternative="two-sided").pvalue) if len(diff) >= 5 and np.any(diff != 0) else 1.0)
                local_p = dict(zip(comps, holm_bonferroni(rps)))

            lines.append(f"\n### `{rkey}` (n = {len(valid)})")
            lines.append("| Method | Heart RSS PSNR (dB) | SSIM | x-t SSIM | HFEN | Phase MAE (rad) | Time (s) | VRAM (MB) | Paired Δ vs Ref [95% CI] | Wins | Holm p | Cohen d |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            pub_stats["tables"][cname][rkey] = {}

            for m in methods:
                ps = np.array([r["runs"][rkey]["methods"][m]["psnr_roi"] for r in valid], dtype=np.float64)
                ss = np.array([r["runs"][rkey]["methods"][m]["ssim_roi"] for r in valid], dtype=np.float64)
                xt = np.array([r["runs"][rkey]["methods"][m]["xt_ssim"] for r in valid], dtype=np.float64)
                hf = np.array([r["runs"][rkey]["methods"][m]["hfen_roi"] for r in valid], dtype=np.float64)
                ph = np.array([r["runs"][rkey]["methods"][m]["phase_mae_rad"] for r in valid], dtype=np.float64)
                tm = np.array([r["runs"][rkey]["methods"][m]["seconds"] for r in valid], dtype=np.float64)
                vr = vram_map.get(m, None)
                vr_str = f"{vr:.0f}" if vr is not None else "—"

                if m == ref:
                    pw_str = "— | — | — | —"
                    rec_st = {"psnr": float(ps.mean()), "ssim": float(ss.mean()), "xt_ssim": float(np.nanmean(xt)), "hfen": float(hf.mean()), "phase_mae": float(np.nanmean(ph)), "seconds": float(tm.mean())}
                else:
                    diff = ref_v - ps
                    lo, hi = bootstrap_ci(diff)
                    sd = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
                    d = float(diff.mean() / sd) if sd > 1e-12 else 0.0
                    wins = int(np.sum(diff > 0))
                    pholm = global_holm[(rkey, m)] if use_global_holm else local_p[m]
                    pw_str = f"{diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] | {wins}/{len(diff)} ({100*wins/len(diff):.0f}%) | {pholm:.2e} | {d:+.2f}"
                    rec_st = {
                        "psnr": float(ps.mean()), "ssim": float(ss.mean()), "xt_ssim": float(np.nanmean(xt)),
                        "hfen": float(hf.mean()), "phase_mae": float(np.nanmean(ph)), "seconds": float(tm.mean()),
                        "delta_mean": float(diff.mean()), "delta_ci95": [lo, hi], "wins": f"{wins}/{len(diff)}",
                        "holm_p": pholm, "cohen_d": d,
                    }
                pub_stats["tables"][cname][rkey][m] = rec_st
                lines.append(
                    f"| {pretty_name.get(m, m)} | {ps.mean():.2f} | {ss.mean():.3f} | {np.nanmean(xt):.3f} | "
                    f"{hf.mean():.3f} | {np.nanmean(ph):.3f} | {tm.mean():.2f} | {vr_str} | {pw_str} |"
                )
        lines.append("")

    emit_cohort_tables("all_test", records, "Table 1 (Primary Endpoint, Global Holm–Bonferroni): All Held-Out `fov=noa` SAX Scans", use_global_holm=True)
    emit_cohort_tables("high_field_1p5T_3T", [r for r in records if r["field_group"] in ("1.5T", "3.0T")], "Table 2 (Stratified Exploratory): High-Field 1.5T / 3.0T Scans")
    emit_cohort_tables("low_field_0p55T", [r for r in records if r["field_group"] == "0.55T"], "Table 3 (Stratified Exploratory): OOD Low-Field 0.55T Free.Max Scans")
    zs_recs = [r for r in records if any("zs_ssl" in run["methods"] for run in r["runs"].values())]
    if zs_recs:
        emit_cohort_tables("zs_ssl_subset", zs_recs, "Table 4 (Stratified Zero-Shot DL Comparison, 3/field): vs Scan-Specific ZS-SSL (Yaman et al., MRM 2022)", include_zs=True)

    # Add-on tables if present
    if addons:
        if addons.get("ali_ablation"):
            lines.append("## Table S1: Aliasing Robustness Ablation on Excluded `fov=ali` Scans (1-Map Walsh vs 2-Map ESPIRiT Soft-SENSE)")
            lines.append("| Scan | Scanner | Regime | ACS `ky` | ESPIRiT Used | 1-Map SURE | 1-Map LLR-GD-FISTA | 1-Map LLR-GD-VAMP | 2-Map ESPIRiT LLR-GD-FISTA | Δ (2-Map − 1-Map) |")
            lines.append("|---|---|---|---:|---|---:|---:|---:|---:|---:|")
            for it in addons["ali_ablation"]:
                for rkey, rv in it["regimes"].items():
                    ei = rv["espirit_info"]
                    lines.append(
                        f"| `{it['file']}` | `{it['scanner']}` | `{rkey}` | {ei['avail_acs_ky']} | {ei['espirit_used']} | "
                        f"{rv['psnr_1map_sure']:.2f} | {rv['psnr_1map_gd_fista']:.2f} | {rv['psnr_1map_gd_vamp']:.2f} | "
                        f"{rv['psnr_2map_espirit_gd_fista']:.2f} | {rv['delta_2map_vs_1map_fista']:+.2f} dB |"
                    )
            lines.append("")

        if addons.get("oracle_grid_landscape"):
            lines.append("## Table S2: Fine-Grid BART LLR Oracle Validation Landscape (`thr = c * sigma_w * P`)")
            lines.append("| Accel | " + " | ".join(f"c={c}" for c in next(iter(addons["oracle_grid_landscape"].values())).keys()) + " |")
            lines.append("|---|" + "---:|" * len(next(iter(addons["oracle_grid_landscape"].values()))))
            for rk, cmap in addons["oracle_grid_landscape"].items():
                lines.append(f"| R={rk}x | " + " | ".join(f"{v['mean']:.2f}" for v in cmap.values()) + " |")
            lines.append("")

        if addons.get("high_g_analysis"):
            lines.append("## Table S3: Regional High-g-Factor (Top-25% g-Map) vs Low-g-Factor NRMSE at R=8x VISTA")
            lines.append("| Scan | Field | `g_p75` / `g_max` | SURE (Hi-g / Lo-g) | FISTA (Hi-g / Lo-g) | VAMP no-g (Hi-g / Lo-g) | VAMP g-map (Hi-g / Lo-g) |")
            lines.append("|---|---|---|---|---|---|---|")
            for g in addons["high_g_analysis"]:
                hi, lo = g["nrmse_high_g"], g["nrmse_low_g"]
                lines.append(
                    f"| `{g['file']}` | {g['field_group']} | {g['g_p75']:.2f} / {g['g_max']:.2f} | "
                    f"{hi['sure_llr_fista']:.4f} / {lo['sure_llr_fista']:.4f} | "
                    f"{hi['llr_gd_fista']:.4f} / {lo['llr_gd_fista']:.4f} | "
                    f"{hi['llr_gd_vamp_nog']:.4f} / {lo['llr_gd_vamp_nog']:.4f} | "
                    f"{hi['llr_gd_vamp']:.4f} / {lo['llr_gd_vamp']:.4f} |"
                )
            lines.append("")

        if addons.get("varnet_sax_learning_curves"):
            lines.append("## Table S4: SAX-Trained `UnrolledVarNet2Dt` 3-Fold CV Learning Curves (Random Init Epoch 0 vs Converged Best Val; Note: n=12 Train Scans/Fold Limitation)")
            lines.append("| Fold | n_train / n_val | Epoch 0 (Random Init) Train / Val | Best Val Loss | Final Train Loss | Time (s) |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for fk, fv in addons["varnet_sax_learning_curves"].items():
                h = fv["history"]
                e0_tr = h["loss"][0] if h.get("loss") else float("nan")
                e0_va = h["val_loss"][0] if h.get("val_loss") else float("nan")
                best_va = min(h["val_loss"]) if h.get("val_loss") else float("nan")
                fin_tr = h["loss"][-1] if h.get("loss") else float("nan")
                lines.append(f"| `{fk}` | {fv['n_train']} / {len(fv['held_out_files'])} | {e0_tr:.4f} / {e0_va:.4f} | {best_va:.4f} | {fin_tr:.4f} | {fv['seconds']:.1f} |")
            lines.append("")

        if addons.get("representative_selection"):
            lines.append("## Table S5: Reproducible Median-Representative Figure Selection (Zero Cherry-Picking)")
            lines.append("| Field | Selected Scan | Selection Criterion & Exact Rank | R8x FISTA Heart RSS PSNR |")
            lines.append("|---|---|---|---:|")
            for fg, rv in addons["representative_selection"].items():
                lines.append(f"| {fg} | `{rv['file']}` | {rv['rank']} | {rv['psnr_r8x_fista']:.2f} dB |")
            lines.append("")

    os.makedirs(a.out_dir, exist_ok=True)
    md_path = os.path.join(a.out_dir, "PHASE2_PUBLICATION_REPORT.md")
    js_path = os.path.join(a.out_dir, "phase2_publication_stats.json")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(js_path, "w", encoding="utf-8") as f:
        json.dump(pub_stats, f, indent=2)
    print(f"Saved publication report -> {md_path} ({len(lines)} lines) and {js_path}")


if __name__ == "__main__":
    main()
