import numpy as np


def triangulate_pose_candidates(r_set, t_set, pts1, pts2, k1, k2):
    """Linearly triangulate 3D points for each candidate (R, t) pair."""
    p1 = k1 @ np.hstack((np.eye(3), np.zeros((3, 1))))
    points_3d_set = []

    for r, t in zip(r_set, t_set):
        p2 = k2 @ np.hstack((r, t))
        pts_3d = []
        for x1, x2 in zip(pts1, pts2):
            a = np.array(
                [
                    x1[0] * p1[2] - p1[0],
                    x1[1] * p1[2] - p1[1],
                    x2[0] * p2[2] - p2[0],
                    x2[1] * p2[2] - p2[1],
                ]
            )
            _, _, vt = np.linalg.svd(a)
            x = vt[-1]
            x = x / x[3]
            pts_3d.append(x[:3])
        points_3d_set.append(np.asarray(pts_3d))

    return points_3d_set


def count_positive_depths(pts_3d: np.ndarray, r: np.ndarray, t: np.ndarray) -> int:
    """Count 3D points lying in front of both Camera 1 and Camera 2."""
    r3 = r[2, :].reshape(1, 3)
    count = 0
    for p in pts_3d:
        depth1 = p[2]
        depth2 = float((r3 @ p.reshape(3, 1))[0, 0] + t[2, 0])
        if depth1 > 0 and depth2 > 0:
            count += 1
    return count


def select_best_pose(r_set, t_set, pts_3d_set):
    """Select (R_best, t_best, X_best, best_idx) via the cheirality condition."""
    best_idx = 0
    best_count = -1
    for i, (r, t, pts_3d) in enumerate(zip(r_set, t_set, pts_3d_set)):
        count = count_positive_depths(pts_3d, r, t)
        if count > best_count:
            best_count = count
            best_idx = i
    return r_set[best_idx], t_set[best_idx], pts_3d_set[best_idx], best_idx
