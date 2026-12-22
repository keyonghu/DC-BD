"""100-seed FFCAC evaluation matching MAR's "average of 100 tests" protocol.

Features are extracted ONCE from the full training pool and test set using the frozen
AudioSet-pretrained AST encoder. Each episode r in [0, runs) independently resamples
K-shot supports using ``seed = start_seed + r``, rebuilds DC clouds from scratch, and
evaluates all 10 incremental sessions.

Example:
    python -u eval_100seeds.py --config configs/ls100.yaml --runs 100
    python -u eval_100seeds.py --config configs/nsynth100.yaml --runs 100
"""
import argparse
import csv
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from mar_utils.data_manager import DataManager
from run import MelExtractor, build_ast, evaluate_episode, extract_features


def parse_args():
    parser = argparse.ArgumentParser(description="DC-BD 100-seed evaluation runner.")
    parser.add_argument("--config", default="configs/ls100.yaml", help="Path to YAML config.")
    parser.add_argument("--runs", type=int, default=None, help="Number of episodes (default: 100).")
    parser.add_argument("--start-seed", type=int, default=None, help="Starting seed (default: 1).")
    parser.add_argument("--device", default="cuda", help="Device: cuda or cpu.")
    parser.add_argument("--pool-mode", choices=["mean", "mean_std"], default=None)
    parser.add_argument("--distance", choices=["knn", "cosine"], default="knn")
    parser.add_argument("--decode-mode", choices=["balanced", "argmax"], default=None)
    parser.add_argument("--cov-scale", type=float, default=None)
    parser.add_argument("--samples-per-support", type=int, default=None)
    parser.add_argument("--knn-k", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--data-path", default=None, help="Override dataset root path.")
    parser.add_argument("--ckpt", default=None, help="Override AudioSet AST checkpoint path.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-session lines.")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if args.start_seed is not None:
        cfg["seed"] = args.start_seed
    if args.pool_mode is not None:
        cfg["model"]["pool_mode"] = args.pool_mode
    if args.decode_mode is not None:
        cfg["decode"]["mode"] = args.decode_mode
    if args.cov_scale is not None:
        cfg["dc"]["cov_scale"] = args.cov_scale
    if args.samples_per_support is not None:
        cfg["dc"]["samples_per_support"] = args.samples_per_support
    if args.knn_k is not None:
        cfg["dc"]["knn_k"] = args.knn_k
    if args.temperature is not None:
        cfg["decode"]["temperature"] = args.temperature
    if args.data_path is not None:
        cfg["dataset"]["path"] = args.data_path
    if args.ckpt is not None:
        cfg["paths"]["audioset_ckpt"] = args.ckpt

    ds_cfg = cfg["dataset"]
    class_split = cfg["protocol"]["class_split"]
    k_shot = cfg["protocol"]["k_shot"]
    nb_tasks = len(class_split)
    all_classes = sum(class_split)
    n_runs = int(args.runs if args.runs is not None else cfg.get("multi_run", {}).get("runs", 100))
    base_seed = int(cfg["seed"])
    report_std = bool(cfg.get("multi_run", {}).get("report_std", True))
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    emb_dim = 768 if cfg["model"]["pool_mode"] == "mean" else 1536

    print("=" * 78)
    print(
        f"DC-BD Multi-Seed Evaluation | Dataset: {ds_cfg['name']} | "
        f"Runs: {n_runs} (seeds {base_seed}..{base_seed + n_runs - 1})"
    )
    print(
        f"Protocol: {nb_tasks} sessions x {class_split[0]} classes, {k_shot}-shot "
        f"| Device: {device} | input_tdim={ds_cfg['input_tdim']}"
    )
    print(
        f"Pool: {cfg['model']['pool_mode']} ({emb_dim}-dim, norm={cfg['model']['pool_norm']}) "
        f"| Classifier: {args.distance} (cs={cfg['dc']['cov_scale']}, "
        f"M={cfg['dc']['samples_per_support']}, k={cfg['dc']['knn_k']}) "
        f"| Decode: {cfg['decode']['mode']} (T={cfg['decode']['temperature']})"
    )
    print("=" * 78)

    dm = DataManager(
        ds_cfg["name"],
        seed=base_seed,
        init_cls=class_split[0],
        increment=class_split[1],
        shot=k_shot,
        ds_cfg=ds_cfg,
    )

    model = build_ast(cfg).to(device)
    mel_extractor = MelExtractor(ds_cfg, device)

    # Extract frozen features once over the entire training pool and test set
    pool_ds = dm.get_dataset(np.arange(0, all_classes), source="train", mode="train", full=True)
    test_ds_all = dm.get_dataset(np.arange(0, all_classes), source="test", mode="test")
    print(
        f"[INFO] Caching features once: {len(pool_ds.audios)} train pool + "
        f"{len(test_ds_all.audios)} test clips"
    )
    feat_cache = extract_features(
        model,
        mel_extractor,
        list(pool_ds.audios) + list(test_ds_all.audios),
        device=device,
        sample_rate=ds_cfg["sample_rate"],
    )

    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    per_run_csv = results_dir / f"dcbd_{ds_cfg['name']}_{n_runs}seeds_{stamp}_per_run.csv"
    summary_csv = results_dir / f"dcbd_{ds_cfg['name']}_{n_runs}seeds_{stamp}_summary.csv"

    all_sess = []
    run_aas, run_pds = [], []

    with open(per_run_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["run", "seed", "session", "num_classes", "accuracy_pct"])

        for r in range(n_runs):
            seed_r = base_seed + r
            torch.manual_seed(seed_r)
            np.random.seed(seed_r)
            random.seed(seed_r)

            sds = dm.get_dataset(
                np.arange(0, all_classes), source="train", mode="train", seed=seed_r
            )
            accs = evaluate_episode(
                dm,
                feat_cache,
                cfg,
                sds.audios,
                np.asarray(sds.labels),
                distance=args.distance,
                device=device,
                verbose=(not args.quiet and n_runs <= 5),
            )
            for task, acc in enumerate(accs):
                writer.writerow([r, seed_r, task, class_split[0] * (task + 1), f"{acc:.2f}"])

            aa_r = float(np.mean(accs))
            pd_r = float(accs[0] - accs[-1])
            all_sess.append(accs)
            run_aas.append(aa_r)
            run_pds.append(pd_r)
            print(
                f"Run {r + 1:>3d}/{n_runs} | seed={seed_r:<4d} | "
                f"AA={aa_r:6.2f}% | PD={pd_r:6.2f}%",
                flush=True,
            )

    sess_mat = np.asarray(all_sess)  # (runs, nb_tasks)
    sess_mean = sess_mat.mean(axis=0)
    sess_std = sess_mat.std(axis=0, ddof=1) if n_runs > 1 else np.zeros(nb_tasks)
    aa_mean, pd_mean = float(np.mean(run_aas)), float(np.mean(run_pds))
    aa_std = float(np.std(run_aas, ddof=1)) if n_runs > 1 else 0.0
    pd_std = float(np.std(run_pds, ddof=1)) if n_runs > 1 else 0.0

    with open(summary_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        header = ["run", "seed"] + [f"S{t}" for t in range(nb_tasks)] + ["AA", "PD"]
        writer.writerow(header)
        for r in range(n_runs):
            row = [r, base_seed + r] + [f"{v:.2f}" for v in sess_mat[r]] + [
                f"{run_aas[r]:.2f}", f"{run_pds[r]:.2f}"
            ]
            writer.writerow(row)
        writer.writerow([])
        writer.writerow(
            ["MEAN", "-"] + [f"{v:.2f}" for v in sess_mean] + [f"{aa_mean:.2f}", f"{pd_mean:.2f}"]
        )
        if report_std:
            writer.writerow(
                ["STD", "-"] + [f"{v:.2f}" for v in sess_std] + [f"{aa_std:.2f}", f"{pd_std:.2f}"]
            )

    print("\n" + "=" * 78)
    ep_word = "episode" if n_runs == 1 else "episodes"
    print(f"Summary ({n_runs} {ep_word}, seeds {base_seed}..{base_seed + n_runs - 1})")
    print("-" * 78)
    print("Session: " + " | ".join(f"S{t}:{sess_mean[t]:6.2f}" for t in range(nb_tasks)))
    if report_std:
        print("Std:     " + " | ".join(f"S{t}:{sess_std[t]:6.2f}" for t in range(nb_tasks)))
        print(f"AA: {aa_mean:.2f} +/- {aa_std:.2f}% | PD: {pd_mean:.2f} +/- {pd_std:.2f}%")
    else:
        print(f"AA: {aa_mean:.2f}% | PD: {pd_mean:.2f}%")
    print(f"Per-run CSV : {per_run_csv}")
    print(f"Summary CSV : {summary_csv}")
    print("=" * 78)


if __name__ == "__main__":
    main()
