import numpy as np
import open3d as o3d

arr = np.load(
    r"Data/processed/2025.09.09 東北町左_segmented.npy"
)

pile = arr[arr[:, -1] == 1, :3]

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(pile)

o3d.visualization.draw_geometries([pcd])