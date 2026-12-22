"""MAR-aligned data manager for FFCAC session construction and episode sampling."""
import numpy as np
import torch
from torch.utils.data import Dataset

from mar_utils.data import LibriSpeechFFCAC, NSynthFFCAC


class AudioPathDataset(Dataset):
    """Lightweight container holding audio file paths and class indices."""

    def __init__(self, audios, labels):
        assert len(audios) == len(labels), "Audio paths and labels must have equal length."
        self.audios = audios.tolist()
        self.labels = labels

    def __len__(self):
        return len(self.audios)

    def __getitem__(self, idx):
        return idx, self.audios[idx], self.labels[idx]


class DataManager:
    """Manages class ordering, incremental splits, and deterministic K-shot sampling."""

    def __init__(self, dataset_name, seed, init_cls, increment, shot, ds_cfg=None):
        self.dataset_name = dataset_name
        self.seed = seed
        self.shot = shot
        self._setup_data(dataset_name, ds_cfg)

        assert init_cls <= len(self._class_order), "Not enough classes for initial session."
        self._increments = [init_cls]
        while sum(self._increments) + increment < len(self._class_order):
            self._increments.append(increment)
        offset = len(self._class_order) - sum(self._increments)
        if offset > 0:
            self._increments.append(offset)

    @property
    def nb_tasks(self):
        return len(self._increments)

    def get_dataset(self, indices, source, mode, full=False, seed=None):
        """Return a dataset slice for the requested class indices.

        Args:
            indices: Iterable of integer class IDs.
            source: ``"train"`` or ``"test"``.
            mode: ``"train"`` (samples ``shot`` clips per class unless ``full=True``)
                  or ``"test"`` (returns all clips).
            full: If ``True`` and ``mode="train"``, return the full training pool so
                  features can be cached once across multi-seed episodes.
            seed: Optional override for the per-class sampling RNG seed.
        """
        if source == "train":
            x, y = self._train_data, self._train_targets
        elif source == "test":
            x, y = self._test_data, self._test_targets
        else:
            raise ValueError(f"Unknown data source: {source}")

        data, targets = [], []
        sample_seed = self.seed if seed is None else seed
        for idx in indices:
            class_data, class_targets = self._select(x, y, low=idx, high=idx + 1)
            if mode == "train" and not full:
                torch.manual_seed(sample_seed)
                pos = torch.randperm(len(class_data))[: self.shot].numpy()
                class_data, class_targets = class_data[pos], class_targets[pos]
            data.append(class_data)
            targets.append(class_targets)

        data = np.concatenate(data)
        targets = np.concatenate(targets)
        return AudioPathDataset(data, targets)

    def _setup_data(self, dataset_name, ds_cfg=None):
        name = dataset_name.lower()
        if name in ("ls-100", "librispeech"):
            idata = LibriSpeechFFCAC(ds_cfg)
        elif name in ("nsynth-100", "nsynth100", "nsynth"):
            idata = NSynthFFCAC(ds_cfg)
        else:
            raise NotImplementedError(f"Unknown dataset: {dataset_name}")

        idata.load()
        self._class_order = idata.class_order
        self._train_data = idata.train_data
        self._test_data = idata.test_data
        self._train_targets = _map_class_index(idata.train_targets, self._class_order)
        self._test_targets = _map_class_index(idata.test_targets, self._class_order)

    @staticmethod
    def _select(x, y, low, high):
        x, y = np.asarray(x), np.asarray(y)
        idxes = np.where(np.logical_and(y >= low, y < high))[0]
        return x[idxes], y[idxes]


def _map_class_index(y, order):
    return np.array([order.index(label) for label in y])
