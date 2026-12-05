import torch


def generate_center_targets(boxes, feat_h, feat_w, stride=16, sigma=2.0):
    """
    boxes: [B,4], XYXY coordinates in 256x256 search-image pixels.
    Returns Gaussian heatmap, center indices, and LTRB targets.
    """
    device = boxes.device
    B = boxes.shape[0]

    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2

    ix = (cx / stride).long().clamp(0, feat_w - 1)
    iy = (cy / stride).long().clamp(0, feat_h - 1)

    yy, xx = torch.meshgrid(
        torch.arange(feat_h, device=device),
        torch.arange(feat_w, device=device),
        indexing="ij"
    )

    heatmap = torch.zeros(B, 1, feat_h, feat_w, device=device)

    for i in range(B):
        gaussian = torch.exp(
            -((xx - ix[i]).float() ** 2 +
              (yy - iy[i]).float() ** 2) / (2 * sigma ** 2)
        )
        heatmap[i, 0] = gaussian
        heatmap[i, 0, iy[i], ix[i]] = 1.0

    point_x = (ix.float() + 0.5) * stride
    point_y = (iy.float() + 0.5) * stride

    ltrb = torch.stack([
        point_x - boxes[:, 0],
        point_y - boxes[:, 1],
        boxes[:, 2] - point_x,
        boxes[:, 3] - point_y
    ], dim=1).clamp(min=0.0)

    center_index = iy * feat_w + ix

    return heatmap, center_index, ltrb


def decode_center_boxes(distances, center_index, feat_h, feat_w, stride=16):
    """
    distances: [B,4,H,W], positive LTRB distances in pixels.
    Returns predicted XYXY boxes: [B,4].
    """
    B = distances.shape[0]
    flat = distances.flatten(2)

    index = center_index[:, None, None].expand(-1, 4, 1)
    ltrb = flat.gather(2, index).squeeze(-1)

    ix = (center_index % feat_w).float()
    iy = (center_index // feat_w).float()

    px = (ix + 0.5) * stride
    py = (iy + 0.5) * stride

    l, t, r, b = ltrb.unbind(dim=1)

    return torch.stack([px - l, py - t, px + r, py + b], dim=1)