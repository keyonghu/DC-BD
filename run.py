"""Single-episode DC-BD evaluation on LS-100 or NSynth-100 (50-class, 10-session, 5-shot).

Example:
    python run.py --config configs/ls100.yaml --seed 1
    python run.py --config configs/nsynth100.yaml --seed 1
    # Disable modules for orthogonal ablation:
    python run.py --config configs/nsynth100.yaml --pool-mode mean --distance cosine --decode-mode argmax
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path

import librosa
import numpy as np
import torch
import yaml
from torchlibrosa.stft import LogmelFilterBank, Spectrogram
from tqdm import tqdm

from mar_utils.data_manager import DataManager
from models.ast import ASTModel
from models.prototype import DCBDClassifier


class MelExtractor:
    """MAR-aligned GPU Log-Mel spectrogram extractor."""

    def __init__(self, ds_cfg, device):
        sr = ds_cfg["sample_rate"]
        n_fft = ds_cfg["n_fft"]
        hop = ds_cfg["hop_length"]
        n_mels = ds_cfg["n_mels"]
        fmax = ds_cfg.get("fmax", 8000)
        self.spectrogram = Spectrogram(
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window="hann",
            center=True,
            pad_mode="reflect",
            freeze_parameters=True,
        ).to(device)
        self.logmel = LogmelFilterBank(
            sr=sr,
            n_fft=n_fft,
            n_mels=n_mels,
            fmin=0,
            fmax=fmax,
            ref=1.0,
            amin=1e-10,
            top_db=None,
            freeze_parameters=True,
        ).to(device)

    def __call__(self, waveform):
        x = self.spectrogram(waveform)
        x = self.logmel(x).squeeze(1)
        return (x + 4.26) / (4.57 * 2)


def build_ast(cfg):
    ds_cfg = cfg["dataset"]
    m_cfg = cfg["model"]
    return ASTModel(
        label_dim=m_cfg.get("label_dim", 527),
        fstride=m_cfg.get("fstride", 10),
        tstride=m_cfg.get("tstride", 10),
        input_fdim=m_cfg.get("input_fdim", 128),
        input_tdim=ds_cfg["input_tdim"],
        imagenet_pretrain=False,
        audioset_pretrain=True,
        audioset_ckpt=cfg["paths"]["audioset_ckpt"],
        pool_mode=m_cfg.get("pool_mode", "mean_std"),
        pool_norm=bool(m_cfg.get("pool_norm", True)),
        verbose=False,
    )


@torch.no_grad()
def extract_features(model, mel_extractor, paths, device, sample_rate=16000, batch_size=25):
    """Extract frozen AST embeddings once and return a ``{path_str: cpu_tensor}`` map."""
    model.eval()
    unique_paths = list(dict.fromkeys(str(p) for p in paths))
    feats = {}
    n_batches = (len(unique_paths) + batch_size - 1) // batch_size
    for start in tqdm(
        range(0, len(unique_paths), batch_size),
        desc="Extracting AST features",
        total=n_batches,
        ncols=90,
    ):
        batch = unique_paths[start : start + batch_size]
        wavs = [torch.from_numpy(librosa.load(p, sr=sample_rate)[0]).float() for p in batch]
        mel = mel_extractor(torch.stack(wavs).to(device))
        emb = model(mel).cpu()
        for idx, path_str in enumerate(batch):
            feats[path_str] = emb[idx]
    return feats


def evaluate_episode(dm, feat_cache, cfg, support_paths, support_labels, distance, device,
                     verbose=True):
    """Run one complete 10-session FFCAC episode and return per-session accuracies (%)."""
    class_split = cfg["protocol"]["class_split"]
    init_cls = class_split[0]
    nb_tasks = len(class_split)
    dc_cfg = cfg["dc"]
    dec_cfg = cfg["decode"]

    clf = DCBDClassifier(
        distance=distance,
        cov_scale=dc_cfg["cov_scale"],
        alpha=dc_cfg["alpha"],
        k_neighbors=dc_cfg["k_neighbors"],
        samples_per_support=dc_cfg["samples_per_support"],
        knn_k=dc_cfg["knn_k"],
        dc_seed=dc_cfg["seed"],
        decode_mode=dec_cfg["mode"],
        decode_temperature=dec_cfg["temperature"],
        decode_iters=dec_cfg["iters"],
        device=device,
    )

    accs = []
    for task in range(nb_tasks):
        total = init_cls * (task + 1)
        new_cls = np.arange(0, total) if task == 0 else np.arange(init_cls * task, total)
        mask = np.isin(support_labels, new_cls)
        tr_paths = np.asarray(support_paths)[mask]
        tr_labs = np.asarray(support_labels)[mask]

        tr_embs = torch.stack([feat_cache[str(p)] for p in tr_paths])
        tr_y = torch.tensor(tr_labs.tolist())
        clf.collect_support(tr_embs, tr_y)
        clf.build_clouds()

        test_ds = dm.get_dataset(np.arange(0, total), source="test", mode="test")
        te_embs = torch.stack([feat_cache[str(p)] for p in test_ds.audios])
        te_y = torch.tensor(list(test_ds.labels))
        acc = clf.accuracy(te_embs, te_y) * 100.0
        accs.append(acc)
        if verbose:
            print(f"  Session {task} | Seen classes: {total:2d} | Accuracy: {acc:6.2f}%")
    return accs


def parse_args():
    parser = argparse.ArgumentParser(description="DC-BD single-episode evaluation.")
    parser.add_argument("--config", default="configs/ls100.yaml", help="Path to YAML config.")
    parser.add_argument("--seed", type=int, default=None, help="Override sampling seed.")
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
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if args.seed is not None:
        cfg["seed"] = args.seed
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
    all_classes = sum(class_split)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    emb_dim = 768 if cfg["model"]["pool_mode"] == "mean" else 1536

    print("=" * 72)
    print(f"DC-BD | Dataset: {ds_cfg['name']} | Seed: {cfg['seed']} | Device: {device}")
    print(
        f"Protocol: {len(class_split)} sessions x {class_split[0]} classes, {k_shot}-shot "
        f"| input_tdim={ds_cfg['input_tdim']}"
    )
    print(
        f"Pool: {cfg['model']['pool_mode']} ({emb_dim}-dim, norm={cfg['model']['pool_norm']}) "
        f"| Classifier: {args.distance} (cs={cfg['dc']['cov_scale']}, "
        f"M={cfg['dc']['samples_per_support']}, k={cfg['dc']['knn_k']}) "
        f"| Decode: {cfg['decode']['mode']} (T={cfg['decode']['temperature']})"
    )
    print("=" * 72)

    dm = DataManager(
        ds_cfg["name"],
        seed=cfg["seed"],
        init_cls=class_split[0],
        increment=class_split[1],
        shot=k_shot,
        ds_cfg=ds_cfg,
    )

    model = build_ast(cfg).to(device)
    mel_extractor = MelExtractor(ds_cfg, device)

    support_ds = dm.get_dataset(np.arange(0, all_classes), source="train", mode="train")
    test_ds_all = dm.get_dataset(np.arange(0, all_classes), source="test", mode="test")
    feat_cache = extract_features(
        model,
        mel_extractor,
        list(support_ds.audios) + list(test_ds_all.audios),
        device=device,
        sample_rate=ds_cfg["sample_rate"],
    )

    accs = evaluate_episode(
        dm,
        feat_cache,
        cfg,
        support_ds.audios,
        np.asarray(support_ds.labels),
        distance=args.distance,
        device=device,
        verbose=True,
    )
    aa = float(np.mean(accs))
    pd_val = float(accs[0] - accs[-1])

    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = results_dir / f"dcbd_{ds_cfg['name']}_seed{cfg['seed']}_{stamp}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["session", "num_classes", "accuracy_pct"])
        for task, acc in enumerate(accs):
            writer.writerow([task, class_split[0] * (task + 1), f"{acc:.2f}"])

    print("-" * 72)
    print(f"Final Result | AA: {aa:.2f}% | PD: {pd_val:.2f}%")
    print(f"Saved CSV    | {csv_path}")


if __name__ == "__main__":
    main()
