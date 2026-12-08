"""
compare_bjork_vs_node.py - Head-to-head quantitative & visual comparison between
BJORK (Discrete Unrolled MoDL) and Neural ODE (Continuous-Depth Physics-Informed ODE).

Evaluates both trained checkpoints on identical validation/test slices and generates:
1. comparison_summary.json
2. comparison_per_slice.csv
3. comparison_report.md
4. bjork_vs_node_convergence.png (if training_log.csv files exist)
5. bjork_vs_node_metrics_bar.png
6. bjork_vs_node_reconstructions.png
7. bjork_vs_node_trajectories.png
"""

import os
import csv
import json
import time
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import get_knee_dataloader
from models import BjorkMoDL
from neural_ode import NeuralODEMRI
from train import compute_metrics
from visualize_results import (
    COLOR_BG_DARK,
    COLOR_CARD_DARK,
    COLOR_BORDER,
    COLOR_TEXT_LIGHT,
    COLOR_TEXT_MUTED,
    COLOR_GRID,
    COLOR_PRIMARY,
    COLOR_LIGHT_BLUE,
    CMAP_ERROR,
    apply_theme,
)

if hasattr(torch.backends, "cudnn"):
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False

COLOR_NODE = "#10B981"  # Distinct emerald accent for Neural ODE vs BJORK royal blue


def load_model_from_checkpoint(ckpt_path, device, expected_model=None):
    """Instantiates BjorkMoDL or NeuralODEMRI from a saved training checkpoint."""
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    saved_args = ckpt.get("args", {})
    model_type = saved_args.get("model", expected_model or "bjork")

    common = dict(
        num_shots=saved_args.get("num_shots", 16),
        nfe=saved_args.get("nfe", 512),
        decim=saved_args.get("decim", 4),
        MODLtol=saved_args.get("modl_tol", 1e-4),
        grid_size=saved_args.get("grid_size", 2.0),
        numpoints=saved_args.get("numpoints", 6),
        g_max=saved_args.get("g_max", 4.0),
        s_max=saved_args.get("s_max", 15000.0),
        denoiser_filters=saved_args.get("filters", 64),
        denoiser_layers=saved_args.get("layers", 5),
        device=device,
    )

    if model_type == "node":
        model = NeuralODEMRI(
            ode_steps=saved_args.get("ode_steps", 4),
            ode_method=saved_args.get("ode_method", "rk4"),
            traj_mode=saved_args.get("traj_mode", "bspline"),
            freeze_traj=saved_args.get("freeze_traj", False),
            **common,
        ).to(device)
    else:
        model = BjorkMoDL(
            num_blocks=saved_args.get("num_blocks", 4),
            MODLLambda=saved_args.get("modl_lambda", 0.05),
            cg_max_iter=saved_args.get("cg_max_iter", 8),
            **common,
        ).to(device)

    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, saved_args


def load_training_log(csv_path):
    """Reads training_log.csv into column lists if present."""
    if not csv_path or not os.path.exists(csv_path):
        return None
    rows = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: float(v) for k, v in row.items()})
    return rows if rows else None


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    traj = sum(p.numel() for p in model.netSampling.parameters())
    recon = total - traj
    return {"total": int(total), "recon": int(recon), "traj": int(traj)}


def plot_convergence_comparison(bjork_log, node_log, save_path):
    """Plots training loss and validation PSNR/SSIM trajectories for both models."""
    if not bjork_log and not node_log:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=220)
    apply_theme(fig, axes)

    def _plot_series(ax, key, ylabel, title):
        if bjork_log and key in bjork_log[0]:
            ax.plot(
                [r["epoch"] for r in bjork_log],
                [r[key] for r in bjork_log],
                color=COLOR_PRIMARY,
                linewidth=2.2,
                marker="o",
                markersize=3,
                label="BJORK (Unrolled MoDL)",
            )
        if node_log and key in node_log[0]:
            ax.plot(
                [r["epoch"] for r in node_log],
                [r[key] for r in node_log],
                color=COLOR_NODE,
                linewidth=2.2,
                marker="s",
                markersize=3,
                label="Neural ODE",
            )
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, color=COLOR_GRID, linestyle="--", alpha=0.7)
        ax.legend(facecolor=COLOR_CARD_DARK, edgecolor=COLOR_BORDER, labelcolor=COLOR_TEXT_LIGHT, fontsize=9)

    _plot_series(axes[0], "recon_loss", "Training Recon Loss", "Training Loss Convergence")
    _plot_series(axes[1], "val_psnr", "Validation PSNR (dB)", "Validation PSNR")
    _plot_series(axes[2], "val_nmse", "Validation NMSE", "Validation NMSE")

    plt.tight_layout()
    plt.savefig(save_path, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


def plot_metrics_bar(summary, save_path):
    """Plots side-by-side summary bar charts for PSNR, SSIM, NMSE, and latency."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), dpi=220)
    apply_theme(fig, axes)

    labels = ["Zero-Filled", "BJORK", "Neural ODE"]
    colors = ["#64748B", COLOR_PRIMARY, COLOR_NODE]
    zf = summary["zero_filled"]
    bj = summary["bjork"]
    nd = summary["node"]

    specs = [
        ("PSNR (dB)", [zf["psnr_mean"], bj["psnr_mean"], nd["psnr_mean"]],
         [zf["psnr_std"], bj["psnr_std"], nd["psnr_std"]], "Higher is better"),
        ("SSIM", [zf["ssim_mean"], bj["ssim_mean"], nd["ssim_mean"]],
         [zf["ssim_std"], bj["ssim_std"], nd["ssim_std"]], "Higher is better"),
        ("NMSE", [zf["nmse_mean"], bj["nmse_mean"], nd["nmse_mean"]],
         [zf["nmse_std"], bj["nmse_std"], nd["nmse_std"]], "Lower is better"),
    ]

    for ax, (title, vals, errs, sub) in zip(axes[:3], specs):
        bars = ax.bar(labels, vals, yerr=errs, capsize=4, color=colors, edgecolor=COLOR_BORDER, linewidth=1.0)
        ax.set_title(f"{title}\n({sub})", fontsize=10.5, fontweight="bold")
        ax.grid(True, axis="y", color=COLOR_GRID, linestyle="--", alpha=0.7)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v, f"{v:.3f}" if title != "PSNR (dB)" else f"{v:.2f}",
                    ha="center", va="bottom", color=COLOR_TEXT_LIGHT, fontsize=8.5)

    # Latency bar (BJORK vs Neural ODE)
    lat_labels = ["BJORK", "Neural ODE"]
    lat_vals = [bj["latency_ms_mean"], nd["latency_ms_mean"]]
    bars = axes[3].bar(lat_labels, lat_vals, color=[COLOR_PRIMARY, COLOR_NODE], edgecolor=COLOR_BORDER)
    axes[3].set_title("Inference Latency (ms/slice)\n(Lower is faster)", fontsize=10.5, fontweight="bold")
    axes[3].grid(True, axis="y", color=COLOR_GRID, linestyle="--", alpha=0.7)
    for b, v in zip(bars, lat_vals):
        axes[3].text(b.get_x() + b.get_width() / 2.0, v, f"{v:.1f} ms",
                     ha="center", va="bottom", color=COLOR_TEXT_LIGHT, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(save_path, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


def plot_reconstructions(example, save_path):
    """Plots GT vs Zero-Filled vs BJORK vs Neural ODE + 5x amplified error maps."""
    gt = example["gt"]
    zf = example["zf"]
    bj = example["bjork"]
    nd = example["node"]

    vmax = max(float(np.percentile(gt, 99.5)), 1e-6)
    err_zf = np.abs(zf - gt) * 5.0
    err_bj = np.abs(bj - gt) * 5.0
    err_nd = np.abs(nd - gt) * 5.0
    emax = max(float(np.percentile(err_zf, 99)), 1e-6)

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5), dpi=220)
    apply_theme(fig, axes)

    top = [
        (gt, "Ground Truth (Fully Sampled)", ""),
        (zf, "Zero-Filled Adjoint", f"PSNR {example['zf_psnr']:.2f} dB"),
        (bj, "BJORK (Unrolled MoDL)", f"PSNR {example['bjork_psnr']:.2f} dB | SSIM {example['bjork_ssim']:.3f}"),
        (nd, "Neural ODE (Continuous)", f"PSNR {example['node_psnr']:.2f} dB | SSIM {example['node_ssim']:.3f}"),
    ]
    for ax, (img, title, sub) in zip(axes[0], top):
        ax.imshow(img, cmap="gray", vmin=0, vmax=vmax)
        ax.set_title(f"{title}\n{sub}" if sub else title, fontsize=10, fontweight="bold")
        ax.axis("off")

    axes[1, 0].text(0.5, 0.5, "5x Amplified\n|Recon - GT|\nError Maps", ha="center", va="center",
                    color=COLOR_TEXT_LIGHT, fontsize=11, fontweight="bold", transform=axes[1, 0].transAxes)
    axes[1, 0].axis("off")

    bot = [
        (err_zf, "Zero-Filled Error (5x)", f"NMSE {example['zf_nmse']:.4f}"),
        (err_bj, "BJORK Error (5x)", f"NMSE {example['bjork_nmse']:.4f}"),
        (err_nd, "Neural ODE Error (5x)", f"NMSE {example['node_nmse']:.4f}"),
    ]
    for ax, (err, title, sub) in zip(axes[1, 1:], bot):
        ax.imshow(err, cmap=CMAP_ERROR, vmin=0, vmax=emax)
        ax.set_title(f"{title}\n{sub}", fontsize=10, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


def plot_trajectories(bj_traj_info, nd_traj_info, g_max, s_max, save_path):
    """Plots learned k-space trajectories and hardware waveform envelopes for both models."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=220)
    apply_theme(fig, axes)

    for ax, info, title, col in [
        (axes[0, 0], bj_traj_info, "BJORK Learned k-space Trajectory", COLOR_PRIMARY),
        (axes[0, 1], nd_traj_info, "Neural ODE Learned k-space Trajectory", COLOR_NODE),
    ]:
        ktraj = info["ktraj"]  # [2, N]
        ax.scatter(ktraj[0], ktraj[1], s=0.8, c=col, alpha=0.65)
        ax.set_xlim(-np.pi * 1.05, np.pi * 1.05)
        ax.set_ylim(-np.pi * 1.05, np.pi * 1.05)
        ax.set_aspect("equal")
        ax.set_xlabel("kx (rad)")
        ax.set_ylabel("ky (rad)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, color=COLOR_GRID, linestyle="--", alpha=0.6)

    # Gradient magnitudes
    bj_g = np.linalg.norm(bj_traj_info["grad"], axis=0).max(axis=0)
    nd_g = np.linalg.norm(nd_traj_info["grad"], axis=0).max(axis=0)
    axes[1, 0].plot(bj_g, color=COLOR_PRIMARY, linewidth=1.8, label="BJORK max |G|")
    axes[1, 0].plot(nd_g, color=COLOR_NODE, linewidth=1.8, linestyle="--", label="Neural ODE max |G|")
    axes[1, 0].axhline(g_max, color="#EF4444", linestyle=":", linewidth=1.5, label=f"G_max = {g_max} G/cm")
    axes[1, 0].set_title("Peak Gradient Envelope Across Shots", fontsize=11, fontweight="bold")
    axes[1, 0].set_xlabel("Kernel / Sample Index")
    axes[1, 0].set_ylabel("|G| (G/cm)")
    axes[1, 0].grid(True, color=COLOR_GRID, linestyle="--", alpha=0.6)
    axes[1, 0].legend(facecolor=COLOR_CARD_DARK, edgecolor=COLOR_BORDER, labelcolor=COLOR_TEXT_LIGHT, fontsize=9)

    # Slew rate magnitudes
    bj_s = np.linalg.norm(bj_traj_info["slew"], axis=0).max(axis=0)
    nd_s = np.linalg.norm(nd_traj_info["slew"], axis=0).max(axis=0)
    axes[1, 1].plot(bj_s, color=COLOR_PRIMARY, linewidth=1.8, label="BJORK max |S|")
    axes[1, 1].plot(nd_s, color=COLOR_NODE, linewidth=1.8, linestyle="--", label="Neural ODE max |S|")
    axes[1, 1].axhline(s_max, color="#EF4444", linestyle=":", linewidth=1.5, label=f"S_max = {s_max} G/cm/s")
    axes[1, 1].set_title("Peak Slew Rate Envelope Across Shots", fontsize=11, fontweight="bold")
    axes[1, 1].set_xlabel("Kernel / Sample Index")
    axes[1, 1].set_ylabel("|S| (G/cm/s)")
    axes[1, 1].grid(True, color=COLOR_GRID, linestyle="--", alpha=0.6)
    axes[1, 1].legend(facecolor=COLOR_CARD_DARK, edgecolor=COLOR_BORDER, labelcolor=COLOR_TEXT_LIGHT, fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


def run_comparison(args):
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu")

    print("=" * 70)
    print("   BJORK (Unrolled MoDL) vs Neural ODE: Head-to-Head Evaluation")
    print("=" * 70)
    print(f"Device     : {device}")
    print(f"BJORK ckpt : {args.bjork_ckpt}")
    print(f"NODE ckpt  : {args.node_ckpt}")
    print(f"Eval data  : {args.data_path}")

    bjork_model, bj_args = load_model_from_checkpoint(args.bjork_ckpt, device, expected_model="bjork")
    node_model, nd_args = load_model_from_checkpoint(args.node_ckpt, device, expected_model="node")

    im_size = args.im_size or bj_args.get("im_size", 320)
    ncoils = args.ncoils or bj_args.get("ncoils", 15)
    loader = get_knee_dataloader(
        data_dir=args.data_path,
        batch_size=1,
        im_size=(im_size, im_size),
        ncoils=ncoils,
        is_train=False,
        num_workers=0,
    )

    per_slice = []
    example_record = None
    best_delta = -float("inf")

    use_cuda = device.type == "cuda" and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    total_slices = len(loader) if args.max_slices <= 0 else min(len(loader), args.max_slices)
    print(f"Evaluating {total_slices} slices...")

    with torch.no_grad():
        for idx, (Ireal, smap) in enumerate(loader):
            if args.max_slices > 0 and idx >= args.max_slices:
                break
            Ireal = Ireal.to(device)
            smap = smap.to(device)

            if use_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            bj_out = bjork_model(Ireal, smap, is_train=False)
            if use_cuda:
                torch.cuda.synchronize(device)
            bj_ms = (time.perf_counter() - t0) * 1000.0

            if use_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            nd_out = node_model(Ireal, smap, is_train=False)
            if use_cuda:
                torch.cuda.synchronize(device)
            nd_ms = (time.perf_counter() - t0) * 1000.0

            zf_m = compute_metrics(bj_out["Iunder"], Ireal)
            bj_m = compute_metrics(bj_out["recon"], Ireal)
            nd_m = compute_metrics(nd_out["recon"], Ireal)

            row = {
                "slice_idx": idx,
                "zf_psnr": zf_m["psnr"],
                "zf_ssim": zf_m["ssim"],
                "zf_nmse": zf_m["nmse"],
                "bjork_psnr": bj_m["psnr"],
                "bjork_ssim": bj_m["ssim"],
                "bjork_nmse": bj_m["nmse"],
                "bjork_latency_ms": bj_ms,
                "node_psnr": nd_m["psnr"],
                "node_ssim": nd_m["ssim"],
                "node_nmse": nd_m["nmse"],
                "node_latency_ms": nd_ms,
            }
            per_slice.append(row)

            # Capture representative visual slice
            score = max(bj_m["psnr"], nd_m["psnr"]) - zf_m["psnr"]
            if example_record is None or score > best_delta:
                best_delta = score
                gt_np = np.abs(Ireal.squeeze().cpu().numpy())
                zf_np = np.abs(bj_out["Iunder"].squeeze().cpu().numpy())
                # Scale zero-filled magnitude to GT range for fair visual/error display
                zf_scale = max(np.percentile(gt_np, 99), 1e-8) / max(np.percentile(zf_np, 99), 1e-8)
                example_record = {
                    "slice_idx": idx,
                    "gt": gt_np,
                    "zf": zf_np * zf_scale,
                    "bjork": np.abs(bj_out["recon"].squeeze().cpu().numpy()),
                    "node": np.abs(nd_out["recon"].squeeze().cpu().numpy()),
                    "zf_psnr": zf_m["psnr"],
                    "zf_nmse": zf_m["nmse"],
                    "bjork_psnr": bj_m["psnr"],
                    "bjork_ssim": bj_m["ssim"],
                    "bjork_nmse": bj_m["nmse"],
                    "node_psnr": nd_m["psnr"],
                    "node_ssim": nd_m["ssim"],
                    "node_nmse": nd_m["nmse"],
                }

            if (idx + 1) % 25 == 0 or (idx + 1) == total_slices:
                print(
                    f"  [{idx + 1}/{total_slices}] "
                    f"BJORK PSNR={bj_m['psnr']:.2f} dB | NODE PSNR={nd_m['psnr']:.2f} dB"
                )

    def _agg(prefix):
        psnrs = [r[f"{prefix}_psnr"] for r in per_slice]
        ssims = [r[f"{prefix}_ssim"] for r in per_slice]
        nmses = [r[f"{prefix}_nmse"] for r in per_slice]
        out = {
            "psnr_mean": float(np.mean(psnrs)),
            "psnr_std": float(np.std(psnrs)),
            "ssim_mean": float(np.mean(ssims)),
            "ssim_std": float(np.std(ssims)),
            "nmse_mean": float(np.mean(nmses)),
            "nmse_std": float(np.std(nmses)),
        }
        if f"{prefix}_latency_ms" in per_slice[0]:
            lats = [r[f"{prefix}_latency_ms"] for r in per_slice]
            out["latency_ms_mean"] = float(np.mean(lats))
            out["latency_ms_std"] = float(np.std(lats))
        return out

    with torch.no_grad():
        bj_traj, bj_grad, bj_slew = bjork_model.netSampling(1)
        nd_traj, nd_grad, nd_slew = node_model.netSampling(1)

    bj_traj_info = {
        "ktraj": bj_traj[0].cpu().numpy(),
        "grad": bj_grad.cpu().numpy(),
        "slew": bj_slew.cpu().numpy(),
    }
    nd_traj_info = {
        "ktraj": nd_traj[0].cpu().numpy(),
        "grad": nd_grad.cpu().numpy(),
        "slew": nd_slew.cpu().numpy(),
    }

    summary = {
        "num_slices_evaluated": len(per_slice),
        "im_size": im_size,
        "zero_filled": _agg("zf"),
        "bjork": {
            **_agg("bjork"),
            "params": count_parameters(bjork_model),
            "max_grad_g_cm": float(np.max(np.abs(bj_traj_info["grad"]))),
            "max_slew_g_cm_s": float(np.max(np.abs(bj_traj_info["slew"]))),
        },
        "node": {
            **_agg("node"),
            "params": count_parameters(node_model),
            "ode_method": nd_args.get("ode_method", "rk4"),
            "ode_steps": nd_args.get("ode_steps", 4),
            "traj_mode": nd_args.get("traj_mode", "bspline"),
            "max_grad_g_cm": float(np.max(np.abs(nd_traj_info["grad"]))),
            "max_slew_g_cm_s": float(np.max(np.abs(nd_traj_info["slew"]))),
        },
        "peak_gpu_memory_gb": float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
        if use_cuda else 0.0,
    }

    # Save JSON summary
    json_path = os.path.join(args.out_dir, "comparison_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Save per-slice CSV
    csv_path = os.path.join(args.out_dir, "comparison_per_slice.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_slice[0].keys()))
        writer.writeheader()
        writer.writerows(per_slice)

    # Save Markdown comparison report
    md_path = os.path.join(args.out_dir, "comparison_report.md")
    zf_s, bj_s, nd_s = summary["zero_filled"], summary["bjork"], summary["node"]
    with open(md_path, "w") as f:
        f.write("# BJORK vs Neural ODE Comparison Report\n\n")
        f.write(f"- **Evaluation Data**: `{args.data_path}` ({summary['num_slices_evaluated']} slices, `{im_size}x{im_size}`)\n")
        f.write(f"- **BJORK Checkpoint**: `{args.bjork_ckpt}`\n")
        f.write(f"- **Neural ODE Checkpoint**: `{args.node_ckpt}` (solver: `{nd_s['ode_method']}`, steps: `{nd_s['ode_steps']}`, traj: `{nd_s['traj_mode']}`)\n\n")
        f.write("## Quantitative Metrics\n\n")
        f.write("| Method | PSNR (dB) | SSIM | NMSE | Latency (ms/slice) | Total Params | Max |G| (G/cm) | Max |S| (G/cm/s) |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        f.write(f"| Zero-Filled Adjoint | {zf_s['psnr_mean']:.2f} ± {zf_s['psnr_std']:.2f} | {zf_s['ssim_mean']:.4f} ± {zf_s['ssim_std']:.4f} | {zf_s['nmse_mean']:.4f} ± {zf_s['nmse_std']:.4f} | — | — | — | — |\n")
        f.write(f"| BJORK (Unrolled MoDL) | {bj_s['psnr_mean']:.2f} ± {bj_s['psnr_std']:.2f} | {bj_s['ssim_mean']:.4f} ± {bj_s['ssim_std']:.4f} | {bj_s['nmse_mean']:.4f} ± {bj_s['nmse_std']:.4f} | {bj_s['latency_ms_mean']:.1f} | {bj_s['params']['total']:,} | {bj_s['max_grad_g_cm']:.2f} | {bj_s['max_slew_g_cm_s']:.1f} |\n")
        f.write(f"| Neural ODE | {nd_s['psnr_mean']:.2f} ± {nd_s['psnr_std']:.2f} | {nd_s['ssim_mean']:.4f} ± {nd_s['ssim_std']:.4f} | {nd_s['nmse_mean']:.4f} ± {nd_s['nmse_std']:.4f} | {nd_s['latency_ms_mean']:.1f} | {nd_s['params']['total']:,} | {nd_s['max_grad_g_cm']:.2f} | {nd_s['max_slew_g_cm_s']:.1f} |\n")

    # Generate plots
    bjork_log_path = args.bjork_log or os.path.join(os.path.dirname(args.bjork_ckpt), "training_log.csv")
    node_log_path = args.node_log or os.path.join(os.path.dirname(args.node_ckpt), "training_log.csv")
    plot_convergence_comparison(
        load_training_log(bjork_log_path),
        load_training_log(node_log_path),
        os.path.join(args.out_dir, "bjork_vs_node_convergence.png"),
    )
    plot_metrics_bar(summary, os.path.join(args.out_dir, "bjork_vs_node_metrics_bar.png"))
    if example_record is not None:
        plot_reconstructions(example_record, os.path.join(args.out_dir, "bjork_vs_node_reconstructions.png"))
    plot_trajectories(
        bj_traj_info,
        nd_traj_info,
        g_max=bj_args.get("g_max", 4.0),
        s_max=bj_args.get("s_max", 15000.0),
        save_path=os.path.join(args.out_dir, "bjork_vs_node_trajectories.png"),
    )

    print("\n" + "=" * 70)
    print("COMPARISON COMPLETE")
    print(f"  BJORK      : PSNR = {bj_s['psnr_mean']:.2f} dB | SSIM = {bj_s['ssim_mean']:.4f} | NMSE = {bj_s['nmse_mean']:.4f}")
    print(f"  Neural ODE : PSNR = {nd_s['psnr_mean']:.2f} dB | SSIM = {nd_s['ssim_mean']:.4f} | NMSE = {nd_s['nmse_mean']:.4f}")
    print(f"  Saved report & plots to: {args.out_dir}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Compare trained BJORK and Neural ODE models on fastMRI Knee")
    parser.add_argument("--bjork_ckpt", type=str, required=True, help="Path to trained BJORK checkpoint_best.pth")
    parser.add_argument("--node_ckpt", type=str, required=True, help="Path to trained Neural ODE checkpoint_best.pth")
    parser.add_argument("--bjork_log", type=str, default=None, help="Optional path to BJORK training_log.csv")
    parser.add_argument("--node_log", type=str, default=None, help="Optional path to Neural ODE training_log.csv")
    parser.add_argument("--data_path", type=str, required=True, help="Path to validation/test .h5 directory")
    parser.add_argument("--out_dir", type=str, default="./results/comparison_bjork_vs_node", help="Output directory")
    parser.add_argument("--im_size", type=int, default=None, help="Override image size")
    parser.add_argument("--ncoils", type=int, default=None, help="Override coil count")
    parser.add_argument("--max_slices", type=int, default=0, help="Max slices to evaluate (0 = all)")
    parser.add_argument("--device", type=str, default="cuda:0", help="PyTorch device")

    args = parser.parse_args()
    run_comparison(args)


if __name__ == "__main__":
    main()
