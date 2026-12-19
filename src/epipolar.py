import numpy as np


def estimate_fundamental_matrix(pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """Estimate a rank-2 Fundamental Matrix F from Nx2 correspondence arrays."""
    n = len(pts1)
    if n < 8:
        raise ValueError("At least 8 point correspondences are required.")

    a = np.zeros((n, 9), dtype=np.float64)
    x1, y1 = pts1[:, 0], pts1[:, 1]
    x2, y2 = pts2[:, 0], pts2[:, 1]
    a[:, 0] = x2 * x1
    a[:, 1] = x2 * y1
    a[:, 2] = x2
    a[:, 3] = y2 * x1
    a[:, 4] = y2 * y1
    a[:, 5] = y2
    a[:, 6] = x1
    a[:, 7] = y1
    a[:, 8] = 1.0

    _, _, vt = np.linalg.svd(a)
    f = vt[-1].reshape(3, 3)

    u_f, s_f, vt_f = np.linalg.svd(f)
    s_f[-1] = 0.0
    f_rank2 = u_f @ np.diag(s_f) @ vt_f
    return f_rank2 / f_rank2[2, 2] if abs(f_rank2[2, 2]) > 1e-12 else f_rank2


def ransac_fundamental_matrix(
    pts1: np.ndarray,
    pts2: np.ndarray,
    iterations: int = 1000,
    threshold: float = 0.05,
    seed: int = 42,
):
    """Robustly estimate F and return (inliers1, inliers2, best_F)."""
    rng = np.random.default_rng(seed)
    n = pts1.shape[0]
    pts1_h = np.hstack((pts1, np.ones((n, 1))))
    pts2_h = np.hstack((pts2, np.ones((n, 1))))

    max_inliers = 0
    best_mask = None

    for _ in range(iterations):
        idx = rng.choice(n, size=8, replace=False)
        f_cand = estimate_fundamental_matrix(pts1[idx], pts2[idx])
        errors = np.abs(np.sum(pts2_h * (pts1_h @ f_cand.T), axis=1))
        mask = errors < threshold
        count = int(np.sum(mask))
        if count > max_inliers:
            max_inliers = count
            best_mask = mask

    if best_mask is None or int(np.sum(best_mask)) < 8:
        best_f = estimate_fundamental_matrix(pts1, pts2)
        return pts1, pts2, best_f

    inliers1 = pts1[best_mask]
    inliers2 = pts2[best_mask]
    best_f = estimate_fundamental_matrix(inliers1, inliers2)
    return inliers1, inliers2, best_f


def estimate_essential_matrix(k1: np.ndarray, k2: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Compute Essential Matrix E = K2^T F K1 projected onto singular values (1, 1, 0)."""
    e = k2.T @ f @ k1
    u, _, vt = np.linalg.svd(e)
    return u @ np.diag([1.0, 1.0, 0.0]) @ vt


def decompose_essential_matrix(e: np.ndarray):
    """Return four candidate (R, t) camera pose pairs from E."""
    u, _, vt = np.linalg.svd(e)
    if np.linalg.det(u) < 0:
        u = -u
    if np.linalg.det(vt) < 0:
        vt = -vt

    w = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    r1 = u @ w @ vt
    r2 = u @ w.T @ vt
    if np.linalg.det(r1) < 0:
        r1 = -r1
    if np.linalg.det(r2) < 0:
        r2 = -r2

    t1 = u[:, 2].reshape(3, 1)
    t2 = -u[:, 2].reshape(3, 1)

    r_set = [r1, r1, r2, r2]
    t_set = [t1, t2, t1, t2]
    return r_set, t_set
