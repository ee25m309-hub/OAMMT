import torch
import torch.nn as nn
import torch.nn.functional as F


class CenterHead(nn.Module):
    def __init__(self, in_channels=384, hidden_dim=256):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Conv2d(in_channels * 2 + 1, hidden_dim, 1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.cls_head = nn.Conv2d(hidden_dim, 1, 1)
        self.box_head = nn.Conv2d(hidden_dim, 4, 1)

    def forward(self, template_feat, search_feat):
        device = search_feat.device

        def check(name, x):
            torch.cuda.synchronize(device)
            print(f"{name}: shape={tuple(x.shape)}, dtype={x.dtype}, "
                f"device={x.device}, contiguous={x.is_contiguous()}", flush=True)
            return x

        check("template_feat", template_feat)
        check("search_feat", search_feat)

        template = F.adaptive_avg_pool2d(template_feat, 1)
        check("pool", template)

        template = F.normalize(template, dim=1)
        check("template_norm", template)

        search_norm = F.normalize(search_feat, dim=1)
        check("search_norm", search_norm)

        template_map = template.expand_as(search_feat)
        check("template_map", template_map)

        similarity = (search_norm * template_map).sum(dim=1, keepdim=True)
        check("similarity", similarity)

        fused = torch.cat([search_feat, template_map, similarity], dim=1)
        check("concat", fused)

        fused = self.fusion(fused)
        check("fusion", fused)

        heatmap_logits = self.cls_head(fused)
        check("classification_head", heatmap_logits)

        raw_box = self.box_head(fused.contiguous())
        check("box_head", raw_box)

        bbox_distances = F.softplus(raw_box)
        check("softplus", bbox_distances)
        
        print("\n[CENTER HEAD INPUT]", flush=True)

        print("Template:", tuple(template_feat.shape), flush=True)
        print("Search:", tuple(search_feat.shape), flush=True)

        return {
            "heatmap_logits": heatmap_logits,
            "bbox_distances": bbox_distances
        }