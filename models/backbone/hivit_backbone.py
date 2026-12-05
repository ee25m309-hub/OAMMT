import torch
import torch.nn as nn
from functools import partial

from .hivit import HiViT


class HiViTBackbone(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        inner_patches=4,
        embed_dim=384,
        depths=(2, 2, 20),
        num_heads=6,
        stem_mlp_ratio=3.0,
        mlp_ratio=4.0,
        drop_path_rate=0.1,
        ape=True,
        rpe=True,
        patch_norm=True,
        use_checkpoint=True,
    ):
        super().__init__()

        self.patch_size = patch_size
        self.embed_dim = embed_dim

        self.backbone = HiViT(
            img_size=img_size,
            patch_size=patch_size,
            inner_patches=inner_patches,
            in_chans=3,
            num_classes=0,
            embed_dim=embed_dim,
            depths=list(depths),
            num_heads=num_heads,
            stem_mlp_ratio=stem_mlp_ratio,
            mlp_ratio=mlp_ratio,
            drop_path_rate=drop_path_rate,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            ape=ape,
            rpe=rpe,
            patch_norm=patch_norm,
            use_checkpoint=use_checkpoint,
        )

    def extract_features(self, images, name="image"):
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected [B,3,H,W], got {tuple(images.shape)}")

        B, _, H, W = images.shape
        p = self.patch_size

        print(f"\n[HiViT INPUT] {name}: {tuple(images.shape)}", flush=True)

        if H % p != 0 or W % p != 0:
            raise ValueError(f"Image dimensions must be divisible by {p}")

        tokens = self.backbone.forward_features(images)

        print(f"[HiViT OUTPUT] {name}: {tuple(tokens.shape)}", flush=True)

        gh, gw = H // p, W // p

        if tokens.shape[1] != gh * gw:
            raise RuntimeError(f"Expected {gh * gw} tokens, got {tokens.shape[1]}")

        features = tokens.transpose(1, 2).reshape(B, self.embed_dim, gh, gw)

        print(f"[ADAPTER OUTPUT] {name}: {tuple(features.shape)}", flush=True)

        return features

    def forward(self, template, search):
        if template.ndim != 4:
            raise ValueError("Template must have shape [B,3,H,W]")

        if search.ndim == 4:
            search = search.unsqueeze(1)

        if search.ndim != 5:
            raise ValueError("Search must have shape [B,T,3,H,W]")

        B, T, C, H, W = search.shape

        if template.shape[0] != B:
            raise ValueError("Template and search batch sizes must match")

        if C != 3:
            raise ValueError("Search images must have 3 channels")

        template_features = self.extract_features(template, "TEMPLATE")


        search_flat = search.reshape(B * T, C, H, W)
        search_features = self.extract_features(search_flat, "SEARCH")
        search_features = search_features.reshape(
            B, T, self.embed_dim,
            search_features.shape[-2],
            search_features.shape[-1]
        )
        print("[HiViTBackbone FINAL OUTPUT]")
        print("Template:", tuple(template_features.shape), flush=True)
        print("Search:", tuple(search_features.shape), flush=True)
        return {
            "template_features": template_features,
            "search_features": search_features,
        }
