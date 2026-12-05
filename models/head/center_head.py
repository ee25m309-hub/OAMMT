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
        template = F.adaptive_avg_pool2d(template_feat, 1)
        template = F.normalize(template, dim=1)
        search_norm = F.normalize(search_feat, dim=1)
        template_map = template.expand_as(search_feat)
        similarity = (search_norm * template_map).sum(dim=1, keepdim=True)
        fused = torch.cat([search_feat, template_map, similarity], dim=1)
        fused = self.fusion(fused)
        heatmap_logits = self.cls_head(fused)
        bbox_distances = F.softplus(self.box_head(fused.contiguous()))
        return {"heatmap_logits": heatmap_logits, "bbox_distances": bbox_distances}