# -*- coding: utf-8 -*-
"""
POS → local ENU transform + simple image-footprint projection to a flat ground plane.

Outputs (text files in save_path):
- center.txt         : Nx3 camera centers in ENU (meters) [Ex, Ny, U z]
- ground_center.txt  : Nx3 projected centers on ground plane z = z_ground (ENU)
- corner.txt         : Nx8 ground-plane footprint corners per image: (x1,y1,...,x4,y4) in ENU
- quicklook.png      : quick visualization of centers and a subset of footprints

Assumptions / knobs you can adjust:
- Ground reference elevation (absolute, ellipsoidal) base_h_abs_m = 35.0 (meters)
- Intrinsics: principal distance f_mm switches between 25mm and 35mm (first 1/5 vs rest, like your original).
- Sensor size & image size assumed for Sony a6000 (approx. 6000x4000, pixel size ~3.92 μm). Adjust if needed.
- Rotation convention: Omega (x), Phi (y), Kappa (z), R_gc = Rz(kappa) @ Ry(phi) @ Rx(omega);
  camera-to-ground/world rotation R_cg = R_gc.T. Camera optical axis is -Zc (classical photogrammetry sign).

This script is robust to messy POS headers and delimiters.
"""
import os
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyproj import CRS, Transformer

# ----------- CONFIG -----------
file_path = r'G:\data\chengzhen\n\110301\posrecord.txt'   # your POS path
save_path = r'G:\data\chengzhen\n\110301\result'          # output dir
os.makedirs(save_path, exist_ok=True)

# Ground reference absolute elevation (meters, WGS84 ellipsoidal or same vertical datum used by POS "HEIGHT")
base_h_abs_m = 35.0

# Image intrinsics (defaults approximate Sony a6000)
img_w_px = 6000
img_h_px = 4000
pixel_size_mm = 3.92e-3    # 3.92 μm
ppx = (img_w_px - 1) / 2.0 # principal point assumed at image center
ppy = (img_h_px - 1) / 2.0

f_mm_first = 25.0
f_mm_later = 35.0

# How many polygons to draw in quicklook (avoid huge plots)
preview_stride = 20

# ----------- Robust POS loader -----------
def load_pos_flex(path):
    try:
        df = pd.read_csv(path, sep=r'[,\t\s]+', engine='python', comment="#", skip_blank_lines=True)
    except Exception as e:
        raise RuntimeError(f"读取POS失败: {e}")

    if df.shape[1] == 1:
        # try an even looser separator set
        df = pd.read_csv(path, sep=r'[,\|\t; ]+', engine='python', comment="#", skip_blank_lines=True)

    # normalize headers
    norm = (df.columns.astype(str).str.strip().str.lower()
            .str.encode('utf-8', 'ignore').str.decode('utf-8', 'ignore')
            .str.replace(r'[^a-z0-9]+', '_', regex=True))
    df.columns = norm

    aliases = {
        'longitude':'lon','long':'lon','lon':'lon','jingdu':'lon','经度':'lon',
        'latitude':'lat','lat':'lat','weidu':'lat','纬度':'lat',
        'height':'h','altitude':'h','alt':'h','h':'h','gaodu':'h','高度':'h',
        'omega':'omega','roll':'omega',
        'phi':'phi','pitch':'phi',
        'kappa':'kappa','yaw':'kappa'
    }
    rename = {}
    for c in df.columns:
        c2 = c.replace('_','')
        if c in aliases:
            rename[c] = aliases[c]
        elif c2 in aliases:
            rename[c] = aliases[c2]
    df = df.rename(columns=rename)

    need = {'lon','lat','h','omega','phi','kappa'}
    if not need.issubset(set(df.columns)):
        if df.shape[1] >= 7:
            cols = list(df.columns)
            # assume: [idx, lon, lat, h, omega, phi, kappa, ...]
            pos_map = {cols[1]:'lon', cols[2]:'lat', cols[3]:'h',
                       cols[4]:'omega', cols[5]:'phi', cols[6]:'kappa'}
            df = df.rename(columns=pos_map)
        else:
            raise ValueError(f"POS列不足或表头缺失，检测到列: {list(df.columns)}")

    for k in ['lon','lat','h','omega','phi','kappa']:
        df[k] = pd.to_numeric(df[k], errors='coerce')
    df = df.dropna(subset=['lon','lat','h','omega','phi','kappa']).reset_index(drop=True)

    return df

# ----------- Geodesy helpers -----------
def geodetic_to_ecef(lon_deg, lat_deg, h_m):
    # pyproj transformer
    transformer = Transformer.from_crs(CRS.from_epsg(4979), CRS.from_epsg(4978), always_xy=True)  # (lon,lat,h) -> ECEF
    x, y, z = transformer.transform(lon_deg, lat_deg, h_m)
    return np.array([x, y, z], dtype=float)

def ecef_to_enu(ecef, ref_ecef, ref_lon_deg, ref_lat_deg):
    # ENU rotation at reference (lon0,lat0)
    lon0 = math.radians(ref_lon_deg)
    lat0 = math.radians(ref_lat_deg)
    cl = math.cos(lat0); sl = math.sin(lat0)
    cln = math.cos(lon0); sln = math.sin(lon0)
    # Rotation ECEF->ENU
    R = np.array([
        [-sln,           cln,            0.0],
        [-cln*sl,       -sln*sl,         cl ],
        [ cln*cl,        sln*cl,         sl ]
    ])
    d = ecef - ref_ecef
    return R @ d  # (3,)

# Rotation matrices
def Rx(a):
    ca, sa = np.cos(a), np.sin(a)
    return np.array([[1,0,0],
                     [0,ca,-sa],
                     [0,sa, ca]])
def Ry(a):
    ca, sa = np.cos(a), np.sin(a)
    return np.array([[ ca,0,sa],
                     [  0,1,0],
                     [-sa,0,ca]])
def Rz(a):
    ca, sa = np.cos(a), np.sin(a)
    return np.array([[ca,-sa,0],
                     [sa, ca,0],
                     [ 0,  0,1]])

# ----------- Main -----------
def main():
    t0 = time.time()
    df = load_pos_flex(file_path)
    N = len(df)
    print(f"[POS] loaded: {N} rows; columns: {list(df.columns)}")

    # Reference at first image
    ref_lon, ref_lat, ref_h = float(df.loc[0,'lon']), float(df.loc[0,'lat']), float(df.loc[0,'h'])
    ref_ecef = geodetic_to_ecef(ref_lon, ref_lat, ref_h)

    centers_enu = np.zeros((N,3), dtype=float)
    ground_centers_enu = np.zeros((N,3), dtype=float)
    footprints = np.zeros((N,8), dtype=float)  # x1,y1,...,x4,y4

    # Ground plane z in ENU (constant absolute base height)
    # Convert absolute plane altitude to local ENU z at origin (z_plane = base_h - ref_h)
    z_plane = base_h_abs_m - ref_h

    # Precompute camera intrinsics in meters
    px = pixel_size_mm * 1e-3
    f_first = f_mm_first * 1e-3
    f_later = f_mm_later * 1e-3
    img_w_m = img_w_px * px
    img_h_m = img_h_px * px
    # Four image-plane corners in camera coordinates (origin at principal point, +x right, +y down, +z forward -> use -z for optical axis)
    corners_cam = np.array([
        [-(ppx)*px, -(ppy)*px, -1.0],                     # top-left (approx; y sign depends on convention)
        [ (img_w_px-1-ppx)*px, -(ppy)*px, -1.0],          # top-right
        [ (img_w_px-1-ppx)*px,  (img_h_px-1-ppy)*px, -1.0], # bottom-right
        [-(ppx)*px,  (img_h_px-1-ppy)*px, -1.0]           # bottom-left
    ])  # z will be scaled by f later

    for i in range(N):
        lon, lat, h = float(df.loc[i,'lon']), float(df.loc[i,'lat']), float(df.loc[i,'h'])
        omg = math.radians(float(df.loc[i,'omega']))
        phi = math.radians(float(df.loc[i,'phi']))
        kap = math.radians(float(df.loc[i,'kappa']))

        ecef = geodetic_to_ecef(lon, lat, h)
        enu  = ecef_to_enu(ecef, ref_ecef, ref_lon, ref_lat)
        centers_enu[i,:] = enu

        # choose focal
        f = f_first if i <= (N//5) else f_later

        # rotation: ground->camera (R_gc), camera->ground (R_cg)
        R_gc = Rz(kap) @ Ry(phi) @ Rx(omg)
        R_cg = R_gc.T

        # Ray through principal point (0,0,-f) in camera frame
        v_cam = np.array([0.0, 0.0, -f])
        v_world = R_cg @ (v_cam / np.linalg.norm(v_cam))

        # intersect with z=z_plane
        zc = enu[2]
        if abs(v_world[2]) < 1e-9:
            t = np.nan
            gp = np.array([np.nan, np.nan, np.nan])
        else:
            t = (z_plane - zc) / v_world[2]
            gp = enu + t * v_world
        ground_centers_enu[i,:] = gp

        # Project four corners
        for k in range(4):
            # corner ray: scale the normalized corner by focal length f
            dir_cam = corners_cam[k].copy()
            dir_cam[2] = -f  # set focal distance
            v_world_k = R_cg @ (dir_cam / np.linalg.norm(dir_cam))
            if abs(v_world_k[2]) < 1e-9:
                xk = yk = np.nan
            else:
                tk = (z_plane - zc) / v_world_k[2]
                Pk = enu + tk * v_world_k
                xk, yk = Pk[0], Pk[1]
            footprints[i,2*k:2*k+2] = [xk, yk]

    # Save outputs
    np.savetxt(os.path.join(save_path, 'center.txt'), centers_enu, fmt='%.6f')
    np.savetxt(os.path.join(save_path, 'ground_center.txt'), ground_centers_enu, fmt='%.6f')
    np.savetxt(os.path.join(save_path, 'corner.txt'), footprints, fmt='%.6f')

    # Quicklook
    fig, ax = plt.subplots(figsize=(8,8))
    ax.plot(centers_enu[:,0], centers_enu[:,1], '.', markersize=2, label='camera center')
    sel = np.arange(0, N, max(1, preview_stride))
    for i in sel:
        pts = footprints[i].reshape(4,2)
        ax.plot([pts[0,0],pts[1,0],pts[2,0],pts[3,0],pts[0,0]],
                [pts[0,1],pts[1,1],pts[2,1],pts[3,1],pts[0,1]], lw=0.6)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True)
    ax.legend()
    ax.set_title('Centers and ground footprints (ENU)')
    out_png = os.path.join(save_path, 'quicklook.png')
    plt.savefig(out_png, dpi=150, bbox_inches='tight')
    # plt.show()  # optional

    print(f"[DONE] N={N}")
    print(f" - center.txt         -> {os.path.join(save_path, 'center.txt')}")
    print(f" - ground_center.txt  -> {os.path.join(save_path, 'ground_center.txt')}")
    print(f" - corner.txt         -> {os.path.join(save_path, 'corner.txt')}")
    print(f" - quicklook.png      -> {out_png}")
    print(f"Elapsed: {time.time()-t0:.2f}s")

if __name__ == "__main__":
    main()
