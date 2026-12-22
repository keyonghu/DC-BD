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
        k_neighbors=1,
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
        self.k_neighbors = int(k_neighbors)
        self.samples_per_support = int(samples_per_support)
        self.knn_k = int(knn_k)
        self.dc_seed = int(dc_seed)

        self.decode_mode = str(decode_mode)
        self.decode_temperature = float(decode_temperature)
        self.decode_iters = int(decode_iters)
        self.device = device

        self.real_points = []
        self.class_points = []
        self.prototypes = None
        self._centered = []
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

    def _sample_low_rank(self, num, centered, dof, generator):
        """Sample from N(0, cov_scale * Sigma_pooled + alpha * I) without Cholesky.

        Computes:
            eps = sqrt(alpha) * z1 + sqrt(cov_scale / dof) * (z2 @ R),
        where R holds the class-centered residuals across all seen classes.
        """
        z1 = torch.randn(num, centered.size(1), generator=generator)
        z2 = torch.randn(num, centered.size(0), generator=generator)
        return (
            math.sqrt(self.alpha) * z1
            + math.sqrt(self.cov_scale) * (z2 @ centered) / math.sqrt(dof)
        )

    def _build_class_cloud(self, class_idx, embs, all_means):
        """Generate calibrated virtual samples for one class and retain real supports."""
        gen = torch.Generator().manual_seed(self.dc_seed + class_idx)
        dist = ((all_means - embs.unsqueeze(1)) ** 2).sum(dim=-1)  # (K, C)
        k_nb = max(1, min(self.k_neighbors, dist.size(1)))
        nn_idx = torch.topk(dist, k_nb, dim=1, largest=False).indices
        # With k_neighbors=1 and self included, mu_tilde = (mu_c + x_j) / 2
        shrunk_centers = (all_means[nn_idx].sum(dim=1) + embs) / (k_nb + 1)

        virtual_chunks = [
            shrunk_centers[j].unsqueeze(0)
            + self._sample_low_rank(
                self.samples_per_support, self._pooled_centered, self._pooled_dof, gen
            )
            for j in range(embs.size(0))
        ]
        virtual = torch.cat(virtual_chunks, dim=0)
        return torch.cat([embs, virtual], dim=0)

    def build_clouds(self):
        """Refresh calibrated point clouds over all seen classes."""
        if self.distance != "knn" or not self.real_points:
            return
        self.class_points = []
        means = torch.stack([r.mean(dim=0) for r in self.real_points])
        self._centered = [r - m for r, m in zip(self.real_points, means)]
        self._pooled_centered = torch.cat(self._centered, dim=0)
        self._pooled_dof = max(self._pooled_centered.size(0) - means.size(0), 1)

        for ci, real in enumerate(self.real_points):
            self.class_points.append(self._build_class_cloud(ci, real, means).to(self.device))

    @torch.no_grad()
    def predict_scores(self, query_embeddings):
        """Return ``(N, C)`` similarity matrix (higher is more similar)."""
        orig_device = query_embeddings.device
        q = query_embeddings.to(self.device)

        if self.distance == "cosine":
            p = self.prototypes.to(self.device)
            scores = torch.mm(F.normalize(q, dim=1), F.normalize(p, dim=1).t())
            return scores.to(orig_device)

        if self.distance == "knn":
            k = max(1, self.knn_k)
            q2 = (q ** 2).sum(dim=1, keepdim=True)
            scores = []
            for pts in self.class_points:
                kk = min(k, pts.size(0))
                p2 = (pts ** 2).sum(dim=1, keepdim=True).t()
                dists = torch.sqrt(torch.clamp(q2 + p2 - 2 * torch.mm(q, pts.t()), min=1e-12))
                topk, _ = torch.topk(dists, k=kk, dim=1, largest=False)
                scores.append(-topk.mean(dim=1, keepdim=True))
            return torch.cat(scores, dim=1).to(orig_device)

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
