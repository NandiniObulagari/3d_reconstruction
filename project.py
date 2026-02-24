#!/usr/bin/env python3
"""
project.py
Structured-light / light-deformation -> depth -> pointcloud -> volume
Drop this file into your project root and run: python project.py

Assumptions:
 - Put your captured images into folder "3D_Image_Data" (change FOLDER variable below)
 - Images can be HEIC (iPhone) or common formats (.jpg/.png/.jpeg)
 - This is an approximate pipeline using image difference (good for grid/stripe structured-light)
 - For best accuracy you should later replace difference->depth with Gray-code decoding + stereo triangulation
"""

import os
import glob
import math
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import open3d as o3d
from scipy.ndimage import median_filter, gaussian_filter

# optional HEIC support: pillow-heif registers HEIF/HEIC decoders into Pillow
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    # pillow-heif not installed or not available; PIL still supports jpg/png
    pass

# ---------------- USER CONFIG (edit these) ----------------
FOLDER = "3D_Image_Data"           # folder that contains your 24 captured images
OUT_DIR = "models_and_outputs"
TARGET_SIZE = None                 # (width, height) or None to use first image size
SMOOTH_SIGMA = 1.5                 # gaussian smooth for deformation -> depth
DEPTH_SCALE = 0.01                 # scale factor to convert normalized deformation -> meters (tune)
VOXEL_SIZE = 0.002                 # for downsampling & volume voxelization (m)
POISSON_DEPTH = 8                  # Poisson reconstruction depth (8..10 typical)
FX_PIXELS = None                   # if you know camera fx in pixels, put here; else estimated
BASELINE_METERS = 0.06             # approximate baseline used for scale sanity (affects depth absolute scale)
# ---------------------------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)

def find_images(folder):
    exts = ("*.heic","*.HEIC","*.jpg","*.JPG","*.png","*.PNG","*.jpeg","*.JPEG")
    files = []
    for e in exts:
        files += glob.glob(os.path.join(folder, e))
    files = sorted(files)
    return files

def load_and_standardize(img_paths, target_size=None):
    imgs_gray = []
    imgs_color = []
    if len(img_paths) == 0:
        return imgs_gray, imgs_color

    # load first image to decide target size if not provided
    with Image.open(img_paths[0]) as im0:
        w0, h0 = im0.size
    if target_size is None:
        target_size = (w0, h0)  # (width, height)
    tw, th = target_size

    for p in img_paths:
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                im = im.resize((tw, th), Image.LANCZOS)
                arr_color = np.asarray(im)  # HxWx3 RGB
                arr_gray = cv2.cvtColor(arr_color, cv2.COLOR_RGB2GRAY)
                imgs_color.append(arr_color)
                imgs_gray.append(arr_gray)
        except Exception as e:
            print(f"Warning: failed to load {p}: {e}")
    return imgs_gray, imgs_color

def build_reference(imgs_gray):
    stack = np.stack(imgs_gray, axis=0).astype(np.float32)
    ref = np.median(stack, axis=0).astype(np.uint8)
    return ref

def compute_deformations(imgs_gray, ref_gray):
    deforms = []
    for img in imgs_gray:
        diff = cv2.absdiff(img, ref_gray)
        # optional median to remove salt noise and small flicker
        diff = median_filter(diff, size=3)
        deforms.append(diff)
    return deforms

def deformation_to_depth_map(deform, smooth_sigma=1.5, depth_scale=0.01):
    # Normalize deformation to 0..1
    d = deform.astype(np.float32)
    if np.nanmax(d) <= 0:
        return None
    d = (d - d.min()) / (d.max() - d.min() + 1e-8)
    # smooth
    d_s = gaussian_filter(d, sigma=smooth_sigma)
    # convert normalized -> meters (this is approximate; tune DEPTH_SCALE)
    depth = d_s * depth_scale
    return depth

def depth_to_pointcloud(depth_map, rgb_image=None, fx=None):
    h, w = depth_map.shape
    if fx is None:
        # estimate fx from width assuming ~60deg HFOV if unknown
        fx = w / (2.0 * math.tan(math.radians(60.0/2.0)))
    fy = fx
    cx = w / 2.0
    cy = h / 2.0
    points = []
    colors = []
    for v in range(h):
        for u in range(w):
            z = depth_map[v, u]
            if not (np.isfinite(z) and z > 1e-6):
                continue
            x = (u - cx) * z / fx
            y = (v - cy) * z / fy
            points.append([x, -y, z])   # flip y for visualization uprightness
            if rgb_image is not None:
                colors.append(rgb_image[v, u] / 255.0)
            else:
                colors.append([z, z, z])
    if len(points) == 0:
        return None
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.array(points, dtype=np.float32))
    pcd.colors = o3d.utility.Vector3dVector(np.array(colors, dtype=np.float32))
    return pcd

def poisson_mesh_and_volume(pcd, poisson_depth=8):
    # estimate normals
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.01, max_nn=30))
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=poisson_depth)
    # crop by bounding box to remove distant artifacts
    bbox = pcd.get_axis_aligned_bounding_box()
    mesh_crop = mesh.crop(bbox)
    # compute approximate (signed) volume via tetra sum (works if mesh is reasonably watertight)
    verts = np.asarray(mesh_crop.vertices)
    tris = np.asarray(mesh_crop.triangles)
    if len(verts) == 0 or len(tris) == 0:
        return mesh_crop, 0.0
    v0 = verts[tris[:,0]]
    v1 = verts[tris[:,1]]
    v2 = verts[tris[:,2]]
    vol_tetra = np.einsum('ij,ij->i', np.cross(v0, v1), v2)
    volume = abs(vol_tetra.sum()) / 6.0
    return mesh_crop, volume

def voxel_volume_estimate(pcd, voxel_size=0.002):
    # convert to voxel grid and count occupied voxels
    vg = o3d.geometry.VoxelGrid.create_from_point_cloud(pcd, voxel_size=voxel_size)
    return len(vg.get_voxels()) * (voxel_size ** 3)

def main():
    print("=== Structured-light deformation -> 3D -> volume ===")
    img_paths = find_images(FOLDER)
    print("Found images:", len(img_paths))
    if len(img_paths) == 0:
        raise SystemExit(f"No images found in folder '{FOLDER}'. Put your 24 frames there (HEIC/jpg/png).")

    # LOAD
    print("Loading images (this may take a while)...")
    imgs_gray, imgs_color = load_and_standardize(img_paths, target_size=TARGET_SIZE)
    if len(imgs_gray) == 0:
        raise SystemExit("No images could be loaded after conversion/resizing.")

    print("Loaded frames:", len(imgs_gray), "frame shape:", imgs_gray[0].shape)

    # Reference
    print("Building median reference image...")
    ref = build_reference(imgs_gray)
    plt.figure(figsize=(6,6)); plt.title("Reference (median)"); plt.axis('off'); plt.imshow(ref, cmap='gray'); plt.show()

    # Deformations
    print("Computing deformation maps...")
    deforms = compute_deformations(imgs_gray, ref)

    # average deformation across frames (robustness)
    avg_def = np.mean(np.stack(deforms, axis=0), axis=0).astype(np.float32)
    plt.figure(figsize=(6,6)); plt.title("Average deformation"); plt.axis('off'); plt.imshow(avg_def, cmap='magma'); plt.colorbar(); plt.show()

    # Convert deformation -> depth (tune DEPTH_SCALE to match real-world sizes)
    print("Converting deformation -> depth (pseudo-depth). Tune DEPTH_SCALE if needed.")
    depth = deformation_to_depth_map(avg_def, smooth_sigma=SMOOTH_SIGMA, depth_scale=DEPTH_SCALE)
    if depth is None:
        raise SystemExit("Depth conversion failed (empty deformation).")

    plt.figure(figsize=(6,6)); plt.title("Depth map (meters approx)"); plt.axis('off'); plt.imshow(depth, cmap='viridis'); plt.colorbar(); plt.show()

    # Build point cloud from depth (use first color image for visualization)
    print("Building point cloud...")
    rgb_ref = imgs_color[0] if len(imgs_color) > 0 else None

    # estimate fx from image width if not provided
    h, w = depth.shape
    fx_use = FX_PIXELS if FX_PIXELS is not None else (w / (2.0 * math.tan(math.radians(60.0/2.0))))
    pcd = depth_to_pointcloud(depth, rgb_image=rgb_ref, fx=fx_use)
    if pcd is None:
        raise SystemExit("Point cloud creation failed (no points).")

    # downsample & save
    print("Downsampling point cloud for speed...")
    pcd = pcd.voxel_down_sample(voxel_size=VOXEL_SIZE)
    out_ply = os.path.join(OUT_DIR, "object_cloud.ply")
    o3d.io.write_point_cloud(out_ply, pcd)
    print("Saved point cloud:", out_ply)

    # Poisson mesh + volume
    print("Running Poisson reconstruction (depth=%d)..." % POISSON_DEPTH)
    try:
        mesh, volume_poisson = poisson_mesh_and_volume(pcd, poisson_depth=POISSON_DEPTH)
    except Exception as e:
        print("Poisson reconstruction failed:", e)
        mesh, volume_poisson = None, 0.0

    if mesh is not None and len(mesh.vertices) > 0:
        out_mesh = os.path.join(OUT_DIR, "mesh_poisson.ply")
        o3d.io.write_triangle_mesh(out_mesh, mesh)
        print("Saved mesh:", out_mesh)
    else:
        print("Mesh empty or invalid, skipping mesh write.")

    # Voxel-based volume (fallback + sanity)
    voxel_vol = voxel_volume_estimate(pcd, voxel_size=VOXEL_SIZE)

    # Choose which estimate to prefer: poisson if >0 else voxel
    final_volume = volume_poisson if volume_poisson > 0 else voxel_vol

    # Save numeric results
    res_path = os.path.join(OUT_DIR, "volume_estimate.txt")
    with open(res_path, "w") as f:
        f.write("=== Volume Estimation Results ===\n")
        f.write(f"Number of input frames: {len(imgs_gray)}\n")
        f.write(f"Depth scale used (m per normalized unit): {DEPTH_SCALE}\n")
        f.write(f"Voxel size (m): {VOXEL_SIZE}\n")
        f.write(f"Estimated volume (Poisson tetra sum) m^3: {volume_poisson:.6e}\n")
        f.write(f"Estimated volume (voxel count) m^3: {voxel_vol:.6e}\n")
        f.write(f"Final chosen volume (m^3): {final_volume:.6e}\n")
        f.write(f"Final chosen volume (liters): {final_volume*1000.0:.6f}\n")
    print("Saved numeric results to", res_path)
    print("DONE. You can open object_cloud.ply / mesh_poisson.ply in MeshLab or visualize using Open3D.")

    # Show point cloud in Open3D window
    try:
        print("Launching Open3D visualizer...")
        o3d.visualization.draw_geometries([pcd])
    except Exception as e:
        print("Open3D visualizer failed (headless or GUI issue):", e)

if __name__ == "__main__":
    main()
