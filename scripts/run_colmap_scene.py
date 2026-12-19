import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pycolmap
from matplotlib.animation import FuncAnimation, PillowWriter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("colmap_output"))
    parser.add_argument("--gif", type=Path, default=Path("custom_reconstruction.gif"))
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    db_path = args.output / "database.db"

    pycolmap.extract_features(db_path, args.images)
    pycolmap.match_exhaustive(db_path)
    reconstructions = pycolmap.incremental_mapping(db_path, args.images, args.output)

    if not reconstructions:
        raise RuntimeError("Reconstruction failed. Use more overlapping, well-textured photos.")

    rec = reconstructions[0]
    xyz = np.array([p.xyz for p in rec.points3D.values()])
    colors = np.array([p.color for p in rec.points3D.values()]) / 255.0
    cam_centers = np.array([img.projection_center() for img in rec.images.values()])

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=colors, s=1, alpha=0.6, label="3D Points")
    ax.scatter(
        cam_centers[:, 0],
        cam_centers[:, 1],
        cam_centers[:, 2],
        c="red",
        marker="^",
        s=50,
        label="Camera Poses",
    )
    ax.set_title("Custom Scene 3D Reconstruction", fontsize=16)
    ax.axis("off")
    ax.legend()
    ax.invert_yaxis()
    ax.invert_zaxis()

    def update(frame):
        ax.view_init(elev=20, azim=frame)
        return (fig,)

    ani = FuncAnimation(fig, update, frames=np.arange(0, 360, 10), blit=False)
    ani.save(args.gif, writer=PillowWriter(fps=10))
    plt.close(fig)
    print(f"Saved GIF to {args.gif}")


if __name__ == "__main__":
    main()
```[cite: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
