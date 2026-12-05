
import torch
from libs.utils.targets import generate_center_targets, decode_center_boxes

def gaussian_focal_loss(prediction, target, alpha=2, beta=4):
    prediction = prediction.float()
    target = target.to(device=prediction.device, dtype=torch.float32)
    prediction = prediction.clamp(1e-6, 1.0 - 1e-6)

    positive = target.eq(1).float()
    negative = target.lt(1).float()
    negative_weights = (1.0 - target).pow(beta)

    positive_loss = torch.log(prediction) * (1.0 - prediction).pow(alpha) * positive
    negative_loss = torch.log1p(-prediction) * prediction.pow(alpha) * negative_weights * negative

    num_positive = positive.sum()
    loss = -(positive_loss.sum() + negative_loss.sum()) / num_positive.clamp(min=1.0)

    return loss

def siou_loss(pred, target, theta=4):
    pred, target = pred.float(), target.float()
    eps = 1e-6

    cxp = (pred[:, 0] + pred[:, 2]) * 0.5
    cyp = (pred[:, 1] + pred[:, 3]) * 0.5
    cxg = (target[:, 0] + target[:, 2]) * 0.5
    cyg = (target[:, 1] + target[:, 3]) * 0.5

    dx, dy = cxp - cxg, cyp - cyg
    dist = torch.sqrt(dx.square() + dy.square() + eps)

    ch = torch.maximum(cyg, cyp) - torch.minimum(cyg, cyp)
    x = (ch / (dist + eps)).clamp(0.0, 1.0 - eps)
    angle = 1 - 2 * torch.sin(torch.arcsin(x) - torch.pi / 4).square()

    xmin = torch.minimum(pred[:, 0], target[:, 0])
    xmax = torch.maximum(pred[:, 2], target[:, 2])
    ymin = torch.minimum(pred[:, 1], target[:, 1])
    ymax = torch.maximum(pred[:, 3], target[:, 3])

    cw = (xmax - xmin).clamp(min=eps)
    ch = (ymax - ymin).clamp(min=eps)

    px = ((cxg - cxp) / cw).square()
    py = ((cyg - cyp) / ch).square()
    gamma = 2 - angle

    distance_cost = (1 - torch.exp(-gamma * px)) + \
                    (1 - torch.exp(-gamma * py))

    wp, hp = pred[:, 2] - pred[:, 0], pred[:, 3] - pred[:, 1]
    wg, hg = target[:, 2] - target[:, 0], target[:, 3] - target[:, 1]

    ww = torch.abs(wp - wg) / (torch.maximum(wp, wg) + eps)
    wh = torch.abs(hp - hg) / (torch.maximum(hp, hg) + eps)

    shape_cost = (1 - torch.exp(-wh)).pow(theta) + \
                 (1 - torch.exp(-ww)).pow(theta)

    lt = torch.maximum(pred[:, :2], target[:, :2])
    rb = torch.minimum(pred[:, 2:], target[:, 2:])
    inter_wh = (rb - lt).clamp(min=0)

    overlap = inter_wh[:, 0] * inter_wh[:, 1]
    area1, area2 = wp * hp, wg * hg
    union = (area1 + area2 - overlap).clamp(min=eps)
    iou = overlap / union

    siou = 1 - iou + (shape_cost + distance_cost) * 0.5
    return siou.mean(), iou

def power_occlusion_loss(pred_fg, pred_bg, target,
                         lambda_f=1.0, lambda_b=1.0, margin=0.1,
                         eps=1e-7):

    # Foreground IoU
    fg_lt = torch.maximum(pred_fg[:, :2], target[:, :2])
    fg_rb = torch.minimum(pred_fg[:, 2:], target[:, 2:])
    fg_wh = (fg_rb - fg_lt).clamp(min=0)
    fg_inter = fg_wh[:, 0] * fg_wh[:, 1]
    fg_area_pred = (
        (pred_fg[:, 2] - pred_fg[:, 0]).clamp(min=0)
        * (pred_fg[:, 3] - pred_fg[:, 1]).clamp(min=0)
    )
    fg_area_gt = (
        (target[:, 2] - target[:, 0]).clamp(min=0)
        * (target[:, 3] - target[:, 1]).clamp(min=0)
    )
    fg_union = fg_area_pred + fg_area_gt - fg_inter
    iou_fg = fg_inter / (fg_union + eps)

    # Background IoU
    bg_lt = torch.maximum(pred_bg[:, :2], target[:, :2])
    bg_rb = torch.minimum(pred_bg[:, 2:], target[:, 2:])
    bg_wh = (bg_rb - bg_lt).clamp(min=0)
    bg_inter = bg_wh[:, 0] * bg_wh[:, 1]
    bg_area_pred = (
        (pred_bg[:, 2] - pred_bg[:, 0]).clamp(min=0)
        * (pred_bg[:, 3] - pred_bg[:, 1]).clamp(min=0)
    )
    bg_union = bg_area_pred + fg_area_gt - bg_inter
    iou_bg = bg_inter / (bg_union + eps)
    # Power-based foreground-background loss
    fg_loss = lambda_f * (1 - iou_fg).pow(2)
    bg_loss = lambda_b * torch.relu(iou_bg - margin).pow(3)
    loss = (fg_loss + bg_loss).mean()

    return loss

def l1_box_loss(pred, target):
    loss = torch.abs(pred - target)
    loss = loss.mean(dim=1)

    return loss.mean()

def total_tracking_loss(prediction, heatmap_target,
                        pred_box, gt_box,
                        pred_fg, pred_bg,
                        lambda_focal=1.0,
                        lambda_siou=2.0,
                        lambda_fb=0.5,
                        lambda_l1=5.0):

    focal = gaussian_focal_loss(prediction, heatmap_target)

    siou, iou = siou_loss(pred_box, gt_box)

    fb = power_occlusion_loss(pred_fg, pred_bg, gt_box)

    l1 = l1_box_loss(pred_box, gt_box)

    total = (
        lambda_focal * focal
        + lambda_siou * siou
        + lambda_fb * fb
        + lambda_l1 * l1
    )

    return total, {
        "focal_loss": focal,
        "siou_loss": siou,
        "fb_loss": fb,
        "l1_loss": l1,
        "iou": iou.mean()
    }
def a0_tracking_loss(predictions, gt_box, lambda_focal=1.0,
                     lambda_siou=2.0, lambda_l1=5.0):

    logits = predictions["heatmap_logits"].float()
    distances = predictions["bbox_distances"].float()
    gt_box = gt_box.float()
    stride = predictions["stride"]

    if logits.ndim == 5:
        B, T, _, H, W = logits.shape
        logits = logits.reshape(B*T, 1, H, W)
        distances = distances.reshape(B*T, 4, H, W)
        gt_box = gt_box.reshape(B*T, 4)

    B, _, H, W = logits.shape

    heatmap_target, center_index, _ = generate_center_targets(
        gt_box, H, W, stride
    )

    probability = torch.sigmoid(logits).clamp(1e-6, 1.0-1e-6)

    focal = gaussian_focal_loss(probability, heatmap_target)

    pred_box = decode_center_boxes(
        distances, center_index, H, W, stride
    ).float()

    siou, iou = siou_loss(pred_box, gt_box)
    l1 = l1_box_loss(pred_box, gt_box)

    total = (
        lambda_focal * focal
        + lambda_siou * siou
        + lambda_l1 * l1
    )

    if not torch.isfinite(total):
        raise FloatingPointError(
            f"Non-finite loss: focal={focal.item()}, "
            f"siou={siou.item()}, l1={l1.item()}"
        )

    return total, {
        "focal_loss": focal.detach(),
        "siou_loss": siou.detach(),
        "l1_loss": l1.detach(),
        "iou": iou.mean().detach(),
        "pred_box": pred_box.detach()
    }