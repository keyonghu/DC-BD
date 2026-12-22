# -*- coding: utf-8 -*-
# Adapted from Audio Spectrogram Transformer (AST):
#   Yuan Gong, Yu-An Chung, James Glass, "AST: Audio Spectrogram Transformer",
#   Interspeech 2021 (MIT License, https://github.com/YuanGongND/ast).
# Extended with Temporal Statistics Pooling (TSP) for DC-BD.
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_

from models.vit.vision_transformer import (
    vit_deit_base_distilled_patch16_224,
    vit_deit_base_distilled_patch16_384,
    vit_deit_small_distilled_patch16_224,
    vit_deit_tiny_distilled_patch16_224,
)


class ASTModel(nn.Module):
    """Frozen AudioSet-pretrained Audio Spectrogram Transformer with optional TSP.

    When ``pool_mode == "mean_std"``, the final patch token sequence is reshaped back
    to the ``(f_dim, t_dim, 768)`` time-frequency grid, aggregating the global mean and
    the temporal standard deviation averaged across frequency bands. With
    ``pool_norm == True``, both 768-dim blocks are independently L2-normalized and
    concatenated with ``sqrt(768)`` scaling to produce a 1536-dim embedding.
    """

    def __init__(
        self,
        label_dim=527,
        fstride=10,
        tstride=10,
        input_fdim=128,
        input_tdim=201,
        imagenet_pretrain=False,
        audioset_pretrain=True,
        model_size="base384",
        audioset_ckpt="",
        pool_mode="mean_std",
        pool_norm=True,
        verbose=False,
    ):
        super().__init__()
        self.out_dim = 768
        self.pool_mode = pool_mode
        self.pool_norm = pool_norm

        if verbose:
            print("--------------- AST Model Summary ---------------")
            print(f"ImageNet pretraining: {imagenet_pretrain}, AudioSet pretraining: {audioset_pretrain}")

        if not audioset_pretrain:
            if model_size == "tiny224":
                self.v = vit_deit_tiny_distilled_patch16_224(pretrained=imagenet_pretrain)
            elif model_size == "small224":
                self.v = vit_deit_small_distilled_patch16_224(pretrained=imagenet_pretrain)
            elif model_size == "base224":
                self.v = vit_deit_base_distilled_patch16_224(pretrained=imagenet_pretrain)
            elif model_size == "base384":
                self.v = vit_deit_base_distilled_patch16_384(pretrained=imagenet_pretrain)
            else:
                raise ValueError(
                    "model_size must be one of: tiny224, small224, base224, base384."
                )

            self.original_num_patches = self.v.patch_embed.num_patches
            self.original_hw = int(self.original_num_patches ** 0.5)
            self.original_embedding_dim = self.v.pos_embed.shape[2]
            self.ln = nn.LayerNorm(self.original_embedding_dim)

            f_dim, t_dim = self.get_shape(fstride, tstride, input_fdim, input_tdim)
            num_patches = f_dim * t_dim
            self.v.patch_embed.num_patches = num_patches

            new_proj = nn.Conv2d(
                1, self.original_embedding_dim, kernel_size=(16, 16), stride=(fstride, tstride)
            )
            if imagenet_pretrain:
                new_proj.weight = nn.Parameter(
                    torch.sum(self.v.patch_embed.proj.weight, dim=1).unsqueeze(1)
                )
                new_proj.bias = self.v.patch_embed.proj.bias
            self.v.patch_embed.proj = new_proj

            if imagenet_pretrain:
                pos = (
                    self.v.pos_embed[:, 2:, :]
                    .detach()
                    .reshape(1, self.original_num_patches, self.original_embedding_dim)
                    .transpose(1, 2)
                    .reshape(1, self.original_embedding_dim, self.original_hw, self.original_hw)
                )
                if t_dim <= self.original_hw:
                    start_t = int(self.original_hw / 2) - int(t_dim / 2)
                    pos = pos[:, :, :, start_t : start_t + t_dim]
                else:
                    pos = F.interpolate(pos, size=(self.original_hw, t_dim), mode="bilinear")
                if f_dim <= self.original_hw:
                    start_f = int(self.original_hw / 2) - int(f_dim / 2)
                    pos = pos[:, :, start_f : start_f + f_dim, :]
                else:
                    pos = F.interpolate(pos, size=(f_dim, t_dim), mode="bilinear")
                pos = pos.reshape(1, self.original_embedding_dim, num_patches).transpose(1, 2)
                self.v.pos_embed = nn.Parameter(
                    torch.cat([self.v.pos_embed[:, :2, :].detach(), pos], dim=1)
                )
            else:
                self.v.pos_embed = nn.Parameter(
                    torch.zeros(1, num_patches + 2, self.original_embedding_dim)
                )
                trunc_normal_(self.v.pos_embed, std=0.02)
        else:
            if not audioset_ckpt:
                raise ValueError("audioset_ckpt path is required when audioset_pretrain=True.")
            sd = torch.load(audioset_ckpt, map_location="cpu")
            audio_model = ASTModel(
                label_dim=label_dim,
                fstride=10,
                tstride=10,
                input_fdim=128,
                input_tdim=1024,
                imagenet_pretrain=False,
                audioset_pretrain=False,
                model_size="base384",
                verbose=False,
            )
            audio_model = nn.DataParallel(audio_model)
            audio_model.load_state_dict(sd, strict=False)
            self.v = audio_model.module.v
            self.original_embedding_dim = self.v.pos_embed.shape[2]

            f_dim, t_dim = self.get_shape(fstride, tstride, input_fdim, input_tdim)
            num_patches = f_dim * t_dim
            self.v.patch_embed.num_patches = num_patches
            if verbose:
                print(f"frequency stride={fstride}, time stride={tstride}")
                print(f"number of patches={num_patches} ({f_dim} x {t_dim})")

            pos = (
                self.v.pos_embed[:, 2:, :]
                .detach()
                .reshape(1, 1212, 768)
                .transpose(1, 2)
                .reshape(1, 768, 12, 101)
            )
            if t_dim < 101:
                start_t = 50 - int(t_dim / 2)
                pos = pos[:, :, :, start_t : start_t + t_dim]
            else:
                pos = F.interpolate(pos, size=(12, t_dim), mode="bilinear")
            if f_dim < 12:
                start_f = 6 - int(f_dim / 2)
                pos = pos[:, :, start_f : start_f + f_dim, :]
            elif f_dim > 12:
                pos = F.interpolate(pos, size=(f_dim, t_dim), mode="bilinear")
            pos = pos.reshape(1, 768, num_patches).transpose(1, 2)
            self.v.pos_embed = nn.Parameter(pos)

    def get_shape(self, fstride, tstride, input_fdim=128, input_tdim=1024):
        test_input = torch.randn(1, 1, input_fdim, input_tdim)
        test_proj = nn.Conv2d(
            1, self.original_embedding_dim, kernel_size=(16, 16), stride=(fstride, tstride)
        )
        test_out = test_proj(test_input)
        return test_out.shape[2], test_out.shape[3]

    def forward(self, x):
        """Extract audio embeddings from Log-Mel spectrograms.

        Args:
            x: Spectrogram tensor of shape ``(B, T, F)``.

        Returns:
            ``(B, D)`` embedding tensor where ``D = 1536`` for ``pool_mode="mean_std"``
            and ``D = 768`` for ``pool_mode="mean"``.
        """
        x = x.unsqueeze(1).transpose(2, 3)  # (B, 1, F, T)
        b_size, _, f_in, t_in = x.shape

        x = self.v.patch_embed(x)
        x = x + self.v.pos_embed
        x = self.v.pos_drop(x)
        for blk in self.v.blocks:
            x = blk(x)
        x = self.v.norm(x)

        if self.pool_mode == "mean_std":
            n_tok = self.v.patch_embed.num_patches
            z = x[:, -n_tok:, :]
            kh, kw = self.v.patch_embed.proj.kernel_size
            sh, sw = self.v.patch_embed.proj.stride
            f_dim = (f_in - kh) // sh + 1
            t_dim = (t_in - kw) // sw + 1
            z = z.reshape(b_size, f_dim, t_dim, z.size(-1))

            mean_vec = z.mean(dim=(1, 2))            # Global mean (768)
            std_vec = z.std(dim=2).mean(dim=1)       # Temporal std averaged over bands (768)
            if self.pool_norm:
                mean_vec = F.normalize(mean_vec, dim=1)
                std_vec = F.normalize(std_vec, dim=1)
                return torch.cat([mean_vec, std_vec], dim=1) * (self.out_dim ** 0.5)
            return torch.cat([mean_vec, std_vec], dim=1)

        return x.mean(dim=1)
