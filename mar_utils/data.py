"""Dataset loaders for LS-100 and NSynth-100 under the 50-class FFCAC protocol.

Follows the official MAR benchmark partitions (first 50 classes).
All paths default to relative ``./data/`` directories and can be overridden via YAML.
"""
import json
import os

import numpy as np
import pandas as pd


class BaseAudioData:
    class_order = None

    def load(self):
        raise NotImplementedError


class LibriSpeechFFCAC(BaseAudioData):
    """LS-100 speech benchmark (first 50 speakers; 500 train / 100 test clips per class)."""

    class_order = np.arange(50).tolist()

    def __init__(self, ds_cfg=None):
        self.ds_cfg = ds_cfg or {}

    def load(self):
        ds = self.ds_cfg
        base = ds.get("path", "./data/librispeech_fscil")
        fs = ds.get("fold_split") or {}
        seg_dir = ds.get("segments_dir", "100spks_segments")
        train_csv = os.path.join(base, fs.get("train", "librispeech_fscil_train.csv"))
        test_csv = os.path.join(base, fs.get("test", "librispeech_fscil_test.csv"))

        train_df = pd.read_csv(train_csv)
        test_df = pd.read_csv(test_csv)

        n_train = len(self.class_order) * 500
        n_test = len(self.class_order) * 100

        self.train_data = [
            os.path.join(base, seg_dir, train_df["filename"][i]) for i in range(n_train)
        ]
        self.train_targets = [int(train_df["label"][i]) for i in range(n_train)]

        self.test_data = [
            os.path.join(base, seg_dir, test_df["filename"][i]) for i in range(n_test)
        ]
        self.test_targets = [int(test_df["label"][i]) for i in range(n_test)]


class NSynthFFCAC(BaseAudioData):
    """NSynth-100 musical instrument benchmark (first 50 classes; 200 train / 100 test per class)."""

    class_order = np.arange(50).tolist()

    def __init__(self, ds_cfg=None):
        self.ds_cfg = ds_cfg or {}

    def load(self):
        ds = self.ds_cfg
        base = ds.get("path", "./data/The_NSynth_Dataset")
        fs = ds.get("fold_split") or {}
        audio_dir = ds.get("audio_dir", "audio")
        train_csv = os.path.join(base, fs.get("train", "nsynth-100-fs-meta/nsynth-100-fs_train.csv"))
        test_csv = os.path.join(base, fs.get("test", "nsynth-100-fs-meta/nsynth-100-fs_test.csv"))
        vocab_fn = os.path.join(base, fs.get("vocab", "nsynth-100-fs-meta/nsynth-100-fs_vocab.json"))

        with open(vocab_fn, "r", encoding="utf-8") as fh:
            label_to_ix = json.load(fh)
        label_to_ix = label_to_ix.get("label_to_ix", label_to_ix)

        n_keep = len(self.class_order)

        def build(csv_path):
            df = pd.read_csv(csv_path)
            paths, labels = [], []
            for fn, inst, src in zip(df["filename"], df["instrument"], df["audio_source"]):
                lab = int(label_to_ix[str(inst)])
                if lab < n_keep:
                    paths.append(os.path.join(base, str(src), audio_dir, f"{fn}.wav"))
                    labels.append(lab)
            return paths, labels

        self.train_data, self.train_targets = build(train_csv)
        self.test_data, self.test_targets = build(test_csv)
