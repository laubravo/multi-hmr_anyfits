# Multi-HMR
# Copyright (c) 2024-present NAVER Corp.
# CC BY-NC-SA 4.0 license

import torch


def _get_points_by_batch(coords_tuple, num_total_points, device):
    """Organise (batch, y, x) index tuples into a per-batch dict."""
    points_by_batch = {}
    if num_total_points == 0:
        return points_by_batch

    b_coords, y_coords, x_coords = coords_tuple
    unique_batch_ids, inverse_indices = torch.unique(b_coords, return_inverse=True)
    original_indices_all = torch.arange(num_total_points, device=device)

    for i, b_id_val in enumerate(unique_batch_ids):
        mask = (inverse_indices == i)
        points_by_batch[b_id_val.item()] = (
            y_coords[mask],
            x_coords[mask],
            original_indices_all[mask],
        )
    return points_by_batch


def _find_nearest_neighbors(source_by_batch, target_by_batch, num_source, sq_dist_thresh, device):
    """For each source point find its nearest target point within threshold."""
    nn_indices = torch.full((num_source,), -1, dtype=torch.long, device=device)
    nn_dists_sq = torch.full((num_source,), float('inf'), dtype=torch.float32, device=device)

    for b_id, (y_s, x_s, orig_s) in source_by_batch.items():
        if b_id not in target_by_batch:
            continue
        y_t, x_t, orig_t = target_by_batch[b_id]
        if y_s.numel() == 0 or y_t.numel() == 0:
            continue

        src = torch.stack((y_s.float(), x_s.float()), dim=1)
        tgt = torch.stack((y_t.float(), x_t.float()), dim=1)
        dist_sq = torch.cdist(src, tgt, p=2.0) ** 2

        min_dists_sq, best_tgt_local = torch.min(dist_sq, dim=1)
        within = min_dists_sq <= sq_dist_thresh
        if torch.any(within):
            nn_indices[orig_s[within]] = orig_t[best_tgt_local[within]]
            nn_dists_sq[orig_s[within]] = min_dists_sq[within]

    return nn_indices, nn_dists_sq


def match_indices(idx_predicted, idx_ground_truth, distance_threshold=10.0):
    """Combine predicted and input patch indices via mutual nearest-neighbour matching.

    For each input (bbox-derived) patch index:
    - If a mutual nearest-neighbour exists in the predicted set (within distance_threshold),
      snap it to that predicted patch index.
    - Otherwise keep the original input patch index, so every detected person gets a query.

    Args:
        idx_predicted:    tuple(batch, y, x) long tensors from score thresholding.
        idx_ground_truth: tuple(batch, y, x) long tensors derived from detected bboxes.
        distance_threshold: max patch-grid distance for a valid match.

    Returns:
        tuple(batch, y, x), length == len(idx_ground_truth[0]).
    """
    device = torch.device('cpu')
    if idx_predicted and idx_predicted[0].numel() > 0:
        device = idx_predicted[0].device
    elif idx_ground_truth and idx_ground_truth[0].numel() > 0:
        device = idx_ground_truth[0].device

    n_pred = idx_predicted[0].shape[0] if idx_predicted and idx_predicted[0].numel() > 0 else 0
    n_gt = idx_ground_truth[0].shape[0] if idx_ground_truth and idx_ground_truth[0].numel() > 0 else 0

    if n_pred == 0 and n_gt == 0:
        return tuple(torch.empty(0, dtype=torch.long, device=device) for _ in range(3))
    if n_pred == 0:
        return idx_ground_truth
    if n_gt == 0:
        return tuple(torch.empty(0, dtype=torch.long, device=device) for _ in range(3))

    pred_by_batch = _get_points_by_batch(idx_predicted, n_pred, device)
    gt_by_batch = _get_points_by_batch(idx_ground_truth, n_gt, device)

    sq_thresh = distance_threshold ** 2
    nn_gt_to_pred, _ = _find_nearest_neighbors(gt_by_batch, pred_by_batch, n_gt, sq_thresh, device)
    nn_pred_to_gt, _ = _find_nearest_neighbors(pred_by_batch, gt_by_batch, n_pred, sq_thresh, device)

    final = [torch.full((n_gt,), -1, dtype=torch.long, device=device) for _ in range(3)]
    gt_orig = torch.arange(n_gt, device=device)

    valid_fwd = nn_gt_to_pred != -1
    if torch.any(valid_fwd):
        preds_for_gt = nn_gt_to_pred[valid_fwd]
        back_match = nn_pred_to_gt[preds_for_gt]
        gt_fwd_orig = gt_orig[valid_fwd]
        mutual = (back_match == gt_fwd_orig)
        gt_mutual = gt_fwd_orig[mutual]
        pred_mutual = preds_for_gt[mutual]
        for d in range(3):
            if pred_mutual.numel() > 0:
                final[d][gt_mutual] = idx_predicted[d][pred_mutual]

    # Fall back to bbox-derived index for unmatched persons
    unmatched = (final[0] == -1)
    for d in range(3):
        final[d][unmatched] = idx_ground_truth[d][unmatched]

    valid = (final[0] != -1)
    return tuple(f[valid] for f in final)
