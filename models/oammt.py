
import torch
import torch.nn as nn
from models.backbone.hivit_backbone import HiViTBackbone
from models.head.center_head import CenterHead


class OAMMT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        b = cfg["MODEL"]["BACKBONE"]
        h = cfg["MODEL"]["HEAD"]

        self.backbone = HiViTBackbone(
            img_size=b["REFERENCE_SIZE"],
            patch_size=b["PATCH_SIZE"],
            inner_patches=b["INNER_PATCHES"],
            embed_dim=b["EMBED_DIM"],
            depths=tuple(b["DEPTHS"]),
            num_heads=b["NUM_HEADS"],
            stem_mlp_ratio=b["STEM_RATIO"],
            mlp_ratio=b["MLP_RATIO"],
            drop_path_rate=b["DROP_PATH_RATE"],
            ape=b["APE"],
            rpe=b["RPE"],
            patch_norm=b["PATCH_NORM"],
            use_checkpoint=b["USE_CHECKPOINT"]
        )

        self.head = CenterHead(
            in_channels=b["EMBED_DIM"],
            hidden_dim=h["HIDDEN_DIM"]
        )

        self.stride = b["PATCH_SIZE"]

    def forward(self, template, search):
        if search.ndim == 4:
            search = search.unsqueeze(1)

        if search.ndim != 5:
            raise ValueError(
                f"Expected search [B,T,3,H,W], got {search.shape}"
            )

        B, T, C, H, W = search.shape

        if template.shape[0] != B:
            raise ValueError("Template/search batch mismatch")

        f = self.backbone(template, search)
        tf = f["template_features"]
        sf = f["search_features"]

        if sf.shape[1] != T:
            raise RuntimeError("Backbone search-frame count mismatch")

        tf = tf[:, None].expand(-1, T, -1, -1, -1).reshape(
            B * T, *tf.shape[1:]
        )

        sf = sf.reshape(B * T, *sf.shape[2:])

        p = self.head(tf, sf)

        return {
            "heatmap_logits": p["heatmap_logits"].reshape(
                B, T, *p["heatmap_logits"].shape[1:]
            ),
            "bbox_distances": p["bbox_distances"].reshape(
                B, T, *p["bbox_distances"].shape[1:]
            )
        }
