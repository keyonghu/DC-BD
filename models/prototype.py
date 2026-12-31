"""Distribution-calibrated local k-NN classifier with optional balanced OT decoding."""
import math

import torch
import torch.nn.functional as F

from models.decode import balanced_decode


class DCBDClassifier:
    """Training-free classifier supporting DC-BD and baseline NCM ablations.

    Modes:
        - ``distance="knn"`` (default): Distribution calibration (self-centered shrinkage
          + pooled within-class covariance + Cholesky-free low-rank Gaussian sampling)
          paired with class-wise mean top-k local Euclidean scoring.
        - ``distance="cosine"``: Nearest class mean (NCM) with cosine similarity (used
          to disable DC during the 2^3 orthogonal ablation study).
    """

    def __init__(
        self,
        distance="knn",
        cov_scale=2.5,
        alpha=1e-5,
        samples_per_support=4800,
        knn_k=80,
        dc_seed=0,
        decode_mode="balanced",
        decode_temperature=0.15,
        decode_iters=30,
        device="cuda",
    ):
        self.distance = distance
        self.cov_scale = float(cov_scale)
        self.alpha = float(alpha)
        self.samples_per_support = int(samples_per_support)
        self.knn_k = int(knn_k)
        self.dc_seed = int(dc_seed)

        self.decode_mode = str(decode_mode)
        self.decode_temperature = float(decode_temperature)
        self.decode_iters = int(decode_iters)
        self.device = torch.device(device)

        self.real_points = []
        self.prototypes = None
        self._seen_real = []
        self._means = None
        self._pooled_centered = None
        self._pooled_dof = 1

    def collect_support(self, embeddings, labels):
        """Append K-shot real embeddings for newly arriving classes."""
        for c in torch.unique(labels):
            idx = labels == c
            real = embeddings[idx].detach().cpu()
            if self.distance == "knn":
                self.real_points.append(real)
            proto = real.mean(dim=0, keepdim=True)
            if self.prototypes is None:
                self.prototypes = proto
            else:
                self.prototypes = torch.cat([self.prototypes, proto], dim=0)
        return self.prototypes

    def _build_class_cloud(self, class_idx):
        """Generate calibrated virtual samples for one class on ``self.device``."""
        embs = self._seen_real[class_idx]
        if self.samples_per_support <= 0:
            return embs

        k_shot, dim = embs.shape
        n_sup = self._pooled_centered.size(0)

        # Eq. (3): strict self-centered shrinkage toward own class mean mu_c
        shrunk_centers = 0.5 * (self._means[class_idx].unsqueeze(0) + embs)

        # Eq. (6): Cholesky-free low-rank Gaussian sampling in FP32 on self.device
        gen = torch.Generator(device=self.device).manual_seed(self.dc_seed + class_idx)
        n_virt = k_shot * self.samples_per_support
        z1 = torch.randn((n_virt, dim), generator=gen, device=self.device, dtype=torch.float32)
        z2 = torch.randn((n_virt, n_sup), generator=gen, device=self.device, dtype=torch.float32)
        scale_r = math.sqrt(self.cov_scale) / math.sqrt(self._pooled_dof)
        virtual = (
            shrunk_centers.repeat_interleave(self.samples_per_support, dim=0)
            + math.sqrt(self.alpha) * z1
            + scale_r * (z2 @ self._pooled_centered)
        )
        return torch.cat([embs, virtual], dim=0)

    def build_clouds(self):
        """Prepare pooled within-class residual statistics on ``self.device``.

        Per-class calibrated clouds are streamed on-the-fly during ``predict_scores``
        with deterministic per-class seeds, keeping peak GPU memory below 1 GB.
        """
        if self.distance != "knn" or not self.real_points:
            return
        self._seen_real = [r.to(self.device, dtype=torch.float32) for r in self.real_points]
        self._means = torch.stack([r.mean(dim=0) for r in self._seen_real])
        centered = [r - self._means[ci] for ci, r in enumerate(self._seen_real)]
        self._pooled_centered = torch.cat(centered, dim=0)
        self._pooled_dof = max(self._pooled_centered.size(0) - self._means.size(0), 1)

    @torch.no_grad()
    def predict_scores(self, query_embeddings):
        """Return ``(N, C)`` similarity matrix (higher is more similar)."""
        orig_device = query_embeddings.device
        q = query_embeddings.to(self.device, dtype=torch.float32)

        if self.distance == "cosine":
            p = self.prototypes.to(self.device, dtype=torch.float32)
            scores = torch.mm(F.normalize(q, dim=1), F.normalize(p, dim=1).t())
            return scores.to(orig_device)

        if self.distance == "knn":
            k = max(1, self.knn_k)
            num_classes = len(self._seen_real)
            q2 = (q ** 2).sum(dim=1, keepdim=True)
            scores = torch.empty((q.size(0), num_classes), device=self.device, dtype=torch.float32)
            for ci in range(num_classes):
                pts = self._build_class_cloud(ci)
                kk = min(k, pts.size(0))
                p2 = (pts ** 2).sum(dim=1, keepdim=True).t()
                dists = torch.sqrt(torch.clamp(q2 + p2 - 2.0 * torch.mm(q, pts.t()), min=1e-12))
                topk, _ = torch.topk(dists, k=kk, dim=1, largest=False)
                scores[:, ci] = -topk.mean(dim=1)
            return scores.to(orig_device)

        raise ValueError(f"Unsupported distance mode: {self.distance}")

    @torch.no_grad()
    def predict_labels(self, query_embeddings):
        scores = self.predict_scores(query_embeddings)
        if self.decode_mode == "balanced":
            return balanced_decode(
                scores, temperature=self.decode_temperature, iters=self.decode_iters
            )
        return scores.argmax(dim=1)

    @torch.no_grad()
    def accuracy(self, query_embeddings, labels):
        preds = self.predict_labels(query_embeddings)
        return float((preds == labels).float().mean().item())
