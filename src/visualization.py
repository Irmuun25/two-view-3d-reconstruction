import cv2
import matplotlib.pyplot as plt
import numpy as np


def display_matches(img1, img2, pts1, pts2, seed: int = 42):
    rng = np.random.default_rng(seed)
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    canvas = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = img1
    canvas[:h2, w1 : w1 + w2] = img2

    for p1, p2 in zip(pts1, pts2):
        pt1 = (int(p1[0]), int(p1[1]))
        pt2 = (int(p2[0] + w1), int(p2[1]))
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        cv2.circle(canvas, pt1, 4, color, -1)
        cv2.circle(canvas, pt2, 4, color, -1)
        cv2.line(canvas, pt1, pt2, color, 1)

    plt.figure(figsize=(15, 8))
    plt.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    plt.title("Feature Matches")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def draw_epipolar_lines(img2, pts1, f, seed: int = 42):
    rng = np.random.default_rng(seed)
    pts1_h = np.hstack((pts1, np.ones((pts1.shape[0], 1))))
    lines = (f @ pts1_h.T).T

    cols = img2.shape[1]
    out = img2.copy()
    for r in lines:
        if abs(r[1]) < 1e-8:
            continue
        color = tuple(int(c) for c in rng.integers(0, 256, 3))
        x0, y0 = 0, int(-r[2] / r[1])
        x1, y1 = cols, int(-(r[2] + r[0] * cols) / r[1])
        cv2.line(out, (x0, y0), (x1, y1), color, 1)

    plt.figure(figsize=(10, 8))
    plt.imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    plt.title("Epipolar Lines")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def plot_colored_point_cloud(img1, pts1, pts_3d):
    img_rgb = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    colors = []
    for pt in pts1:
        x, y = int(pt[0]), int(pt[1])
        if 0 <= y < h and 0 <= x < w:
            colors.append(img_rgb[y, x] / 255.0)
        else:
            colors.append([0.0, 0.0, 0.0])

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(pts_3d[:, 0], pts_3d[:, 1], pts_3d[:, 2], c=colors, s=15, alpha=0.5, label="3D Points")
    ax.scatter(0, 0, 0, c="r", marker="^", s=150, label="Camera 1")
    ax.set_title("Colored 3D Point Cloud")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend()
    plt.tight_layout()
    plt.show()
