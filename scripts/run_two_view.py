import argparse
import cv2
import numpy as np

from src.epipolar import (
    decompose_essential_matrix,
    estimate_essential_matrix,
    ransac_fundamental_matrix,
)
from src.triangulation import select_best_pose, triangulate_pose_candidates
from src.visualization import display_matches, draw_epipolar_lines, plot_colored_point_cloud


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img1", required=True)
    parser.add_argument("--img2", required=True)
    parser.add_argument("--matches", required=True)
    parser.add_argument("--intrinsics", required=True)
    args = parser.parse_args()

    img1 = cv2.imread(args.img1)
    img2 = cv2.imread(args.img2)
    matches = np.load(args.matches)
    intr = np.load(args.intrinsics)

    pts1, pts2 = matches["pts1"], matches["pts2"]
    k1, k2 = intr["K1"], intr["K2"]

    display_matches(img1, img2, pts1, pts2)
    in1, in2, f = ransac_fundamental_matrix(pts1, pts2)
    draw_epipolar_lines(img2, in1, f)

    e = estimate_essential_matrix(k1, k2, f)
    r_set, t_set = decompose_essential_matrix(e)
    pts_3d_set = triangulate_pose_candidates(r_set, t_set, in1, in2, k1, k2)
    _, _, x_best, best_idx = select_best_pose(r_set, t_set, pts_3d_set)
    print(f"Selected pose index: {best_idx} ({len(x_best)} points)")
    plot_colored_point_cloud(img1, in1, x_best)


if __name__ == "__main__":
    main()
