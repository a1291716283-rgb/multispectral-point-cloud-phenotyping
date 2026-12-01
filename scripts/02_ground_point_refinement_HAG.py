# -*- coding: utf-8 -*-
"""
四种地面提取方法公平对比：

A) CSF + IDW
B) CSF + OSAVI + IDW
C) Local P1 + IDW
D) Local P1 + OSAVI + IDW

核心原则：
- 四种方法分别输出独立 LAS；
- 每个 LAS 中只写入一个统一的 HAG 字段；
- 四种方法统一使用相同 IDW 参数；
- CSF 与 CSF+OSAVI 用于直接评价多光谱信息对传统CSF地面点优化的作用；
- P1 与 P1+OSAVI 用于评价多光谱信息对低百分位地面点筛选的作用。

正式输出：
1) CSF_with_HAG.las
2) CSF_OSAVI_with_HAG.las
3) P1_with_HAG.las
4) P1_OSAVI_with_HAG.las

四个文件中均包含：
- HAG：离地高度
- GroundZ：该方法IDW构建的地面参考面高程
"""

import os
import sys
import time
import traceback
from io import StringIO
from dataclasses import dataclass

import numpy as np
import pandas as pd
import laspy
import CSF
from scipy.spatial import cKDTree


# =========================================================
# 日志工具
# =========================================================
class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


# =========================================================
# 参数
# =========================================================
@dataclass
class GroundParams:
    # ---------- 输入输出 ----------
    in_las: str = r"outputs/fusion/9.9-pointcloud_MS_indices.las"
    out_dir: str = r"outputs/ground"

    # =====================================================
    # A. CSF
    # =====================================================
    csf_cloth_resolution: float = 1
    csf_rigidness: int = 3
    csf_class_threshold: float = 0.02
    csf_iterations: int = 500

    # =====================================================
    # B/C. Local P1
    # =====================================================
    local_grid_size: float = 8       # 建议测试 0.5 / 0.75 / 1.0 m
    local_low_percentile: float = 0.5   # P1
    min_points_per_grid: int = 30       # 网格点数过少时跳过
    min_ground_points: int = 30

    # =====================================================
    # B/D. 植被指数筛选
    #
    # B: CSF + OSAVI
    # D: P1 + OSAVI
    #
    # 两种优化方法使用同一个指数和同一个手动阈值，
    # 便于公平评价多光谱信息的贡献。
    # =====================================================
    veg_index_name: str = "OSAVI"

    # manual 手动阈值/ otsu自动阈值
    veg_threshold_method: str = "otsu"
    veg_index_threshold: float = 0.2

    # 对OSAVI地面通常保留低值
    veg_index_rule: str = "<"

    # Otsu阈值来源：
    # all       = 全部有效点
    # candidate = 各方法自己的候选地面点
    #
    # 推荐 manual 做正式对比，因为这样 CSF+OSAVI 和
    # P1+OSAVI 使用完全相同的OSAVI阈值。
    otsu_source: str = "candidate"

    # =====================================================
    # 四组统一使用IDW
    # =====================================================
    idw_k: int = 320
    idw_power: float = 1.5
    idw_query_chunk_size: int = 200_000

    # =====================================================
    # HAG
    # =====================================================
    clip_negative_hag_to_zero: bool = True

    # =====================================================
    # 可选DEM GeoTIFF
    # =====================================================
    export_dem_geotiff: bool = True
    dem_resolution: float = 0.10
    point_epsg: int = 32645
    dem_max_cells: int = 20_000_000

    verbose: bool = True


# =========================================================
# 基础工具
# =========================================================
def log(msg, enabled=True):
    if enabled:
        print(msg)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def validate_file(path, name):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} 不存在: {path}")


def get_dimension_case_insensitive(las_obj, target):
    for name in las_obj.point_format.dimension_names:
        if name.lower() == target.lower():
            return name
    return None


def list_all_dimensions(las_obj):
    return list(las_obj.point_format.dimension_names)


def get_las_dimension_array(las_obj, name, dtype=np.float64):
    real = get_dimension_case_insensitive(las_obj, name)
    if real is None:
        raise AttributeError(
            f"LAS中未找到字段: {name}\n"
            f"当前字段: {list_all_dimensions(las_obj)}"
        )
    return np.asarray(las_obj[real], dtype=dtype)


def apply_threshold_rule(arr, threshold, rule):
    if rule == "<":
        return arr < threshold
    if rule == "<=":
        return arr <= threshold
    if rule == ">":
        return arr > threshold
    if rule == ">=":
        return arr >= threshold
    raise ValueError("rule只支持 <, <=, >, >=")


def compute_otsu_threshold(arr):
    arr = np.asarray(arr, dtype=np.float64)
    arr = arr[np.isfinite(arr)]

    if len(arr) == 0:
        raise ValueError("Otsu失败：无有效值。")

    if np.min(arr) == np.max(arr):
        return float(arr[0])

    hist, edges = np.histogram(arr, bins=256)
    hist = hist.astype(np.float64)

    prob = hist / hist.sum()
    omega = np.cumsum(prob)
    centers = (edges[:-1] + edges[1:]) / 2.0
    mu = np.cumsum(prob * centers)
    mu_t = mu[-1]

    sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1.0 - omega) + 1e-12)
    return float(centers[int(np.argmax(sigma_b))])


# =========================================================
# 1) CSF
# =========================================================
def get_csf_vector_class():
    candidates = [
        "VecInt", "IntVector", "Uint32Vector",
        "VectorInt", "VecUInt", "Uint16Vector"
    ]
    for name in candidates:
        if hasattr(CSF, name):
            return getattr(CSF, name)

    for name in dir(CSF):
        if "vector" in name.lower():
            return getattr(CSF, name)

    raise RuntimeError("无法找到CSF索引向量类。")


def detect_ground_csf(p, las_obj):
    print("\n========== A. CSF ==========")

    x = np.asarray(las_obj.x, dtype=np.float64)
    y = np.asarray(las_obj.y, dtype=np.float64)
    z = np.asarray(las_obj.z, dtype=np.float64)

    csf = CSF.CSF()

    if hasattr(csf.params, "cloth_resolution"):
        csf.params.cloth_resolution = p.csf_cloth_resolution
    if hasattr(csf.params, "rigidness"):
        csf.params.rigidness = p.csf_rigidness
    if hasattr(csf.params, "class_threshold"):
        csf.params.class_threshold = p.csf_class_threshold
    if hasattr(csf.params, "interations"):
        csf.params.interations = p.csf_iterations
    elif hasattr(csf.params, "iterations"):
        csf.params.iterations = p.csf_iterations

    xyz = np.ascontiguousarray(np.column_stack([x, y, z]), dtype=np.float64)
    csf.setPointCloud(xyz)

    Vec = get_csf_vector_class()
    ground = Vec()
    nonground = Vec()

    try:
        csf.do_filtering(ground, nonground, True)
    except TypeError:
        csf.do_filtering(ground, nonground)

    idx = np.asarray(list(ground), dtype=np.int64)

    mask = np.zeros(len(las_obj), dtype=bool)
    mask[idx] = True

    print(f"CSF地面点: {mask.sum():,}")
    print(f"CSF地面点比例: {mask.mean()*100:.4f}%")
    return mask


# =========================================================
# 2) Local P1
# =========================================================
def detect_ground_local_p1(p, las_obj):
    print("\n========== B. Local P1 ==========")

    x = np.asarray(las_obj.x, dtype=np.float64)
    y = np.asarray(las_obj.y, dtype=np.float64)
    z = np.asarray(las_obj.z, dtype=np.float64)

    if p.local_grid_size <= 0:
        raise ValueError("local_grid_size必须 > 0")

    if not (0 < p.local_low_percentile <= 100):
        raise ValueError("local_low_percentile必须在(0,100]")

    x0 = x.min()
    y0 = y.min()

    gx = np.floor((x - x0) / p.local_grid_size).astype(np.int64)
    gy = np.floor((y - y0) / p.local_grid_size).astype(np.int64)

    nx = int(gx.max()) + 1
    cell_id = gx + gy * nx

    order = np.argsort(cell_id, kind="mergesort")
    cell_sorted = cell_id[order]

    unique_cell, starts, counts = np.unique(
        cell_sorted,
        return_index=True,
        return_counts=True
    )

    p1_mask = np.zeros(len(las_obj), dtype=bool)

    used_cells = 0
    skipped_cells = 0

    for start, count in zip(starts, counts):
        if count < p.min_points_per_grid:
            skipped_cells += 1
            continue

        idx = order[start:start+count]
        zz = z[idx]

        valid = np.isfinite(zz)
        if valid.sum() == 0:
            skipped_cells += 1
            continue

        threshold = np.percentile(
            zz[valid],
            p.local_low_percentile
        )

        keep = idx[valid & (zz <= threshold)]

        if len(keep) > 0:
            p1_mask[keep] = True
            used_cells += 1
        else:
            skipped_cells += 1

    print(f"网格大小: {p.local_grid_size:.3f} m")
    print(f"局部百分位: P{p.local_low_percentile:g}")
    print(f"总网格数: {len(unique_cell):,}")
    print(f"有效网格数: {used_cells:,}")
    print(f"跳过网格数: {skipped_cells:,}")
    print(f"P1地面候选点: {p1_mask.sum():,}")
    print(f"P1点比例: {p1_mask.mean()*100:.4f}%")

    if p1_mask.sum() < p.min_ground_points:
        raise RuntimeError(
            f"P1候选地面点太少({p1_mask.sum()})，"
            "请增大网格大小、增大百分位或降低min_points_per_grid。"
        )

    return p1_mask


# =========================================================
# 3) 候选地面点 + 植被指数二次筛选
#    同一个函数同时用于：
#    B) CSF + OSAVI
#    D) Local P1 + OSAVI
# =========================================================
def refine_candidate_by_vegetation_index(
    p,
    las_obj,
    candidate_mask,
    method_name
):
    """
    对输入的候选地面点进行植被指数二次筛选。

    逻辑：
        候选地面点
            ↓
        OSAVI阈值筛选
            ↓
        剔除候选地面点中的植被干扰点
            ↓
        优化后的地面参考点

    参数
    ----------
    candidate_mask:
        CSF候选地面点 或 Local P1候选地面点

    method_name:
        用于日志，例如 "CSF+OSAVI" 或 "P1+OSAVI"
    """
    print(f"\n========== {method_name} ==========")

    vi = get_las_dimension_array(
        las_obj,
        p.veg_index_name,
        dtype=np.float64
    )

    finite = np.isfinite(vi)

    if finite.sum() == 0:
        raise ValueError(
            f"{p.veg_index_name}没有有效值。"
        )

    method = p.veg_threshold_method.lower()

    if method == "manual":
        threshold = float(
            p.veg_index_threshold
        )

    elif method == "otsu":

        source_mode = p.otsu_source.lower()

        if source_mode == "all":
            source = vi[finite]

        elif source_mode == "candidate":
            source = vi[
                finite &
                candidate_mask
            ]

        else:
            raise ValueError(
                "otsu_source只支持 all / candidate"
            )

        threshold = compute_otsu_threshold(
            source
        )

    else:
        raise ValueError(
            "veg_threshold_method只支持 manual / otsu"
        )

    spectral_ground = np.zeros(
        len(las_obj),
        dtype=bool
    )

    spectral_ground[finite] = apply_threshold_rule(
        vi[finite],
        threshold,
        p.veg_index_rule
    )

    optimized_mask = (
        candidate_mask &
        spectral_ground
    )

    removed_mask = (
        candidate_mask &
        ~optimized_mask
    )

    print(
        f"植被指数: {p.veg_index_name}"
    )

    print(
        f"阈值方法: {p.veg_threshold_method}"
    )

    print(
        f"规则: {p.veg_index_name} "
        f"{p.veg_index_rule} "
        f"{threshold:.6f}"
    )

    print(
        f"原候选地面点: "
        f"{candidate_mask.sum():,}"
    )

    print(
        f"植被指数剔除点: "
        f"{removed_mask.sum():,}"
    )

    print(
        f"优化后地面点: "
        f"{optimized_mask.sum():,}"
    )

    removed_ratio = (
        removed_mask.sum()
        /
        max(
            1,
            candidate_mask.sum()
        )
        *
        100.0
    )

    print(
        f"剔除比例: "
        f"{removed_ratio:.4f}%"
    )

    if optimized_mask.sum() < p.min_ground_points:
        raise RuntimeError(
            f"{method_name}地面点太少"
            f"({optimized_mask.sum()})，"
            f"请调整{p.veg_index_name}阈值。"
        )

    return (
        optimized_mask,
        threshold
    )


# =========================================================
# 4) IDW
# =========================================================
def idw_ground_surface(p, las_obj, ground_mask, tag):
    x = np.asarray(las_obj.x, dtype=np.float64)
    y = np.asarray(las_obj.y, dtype=np.float64)
    z = np.asarray(las_obj.z, dtype=np.float64)

    idx = np.where(ground_mask)[0]

    if len(idx) < 3:
        raise RuntimeError(f"{tag}: 地面点不足，无法IDW")

    ground_xy = np.column_stack([x[idx], y[idx]])
    ground_z = z[idx]

    valid = (
        np.isfinite(ground_xy[:, 0]) &
        np.isfinite(ground_xy[:, 1]) &
        np.isfinite(ground_z)
    )

    ground_xy = ground_xy[valid]
    ground_z = ground_z[valid]

    tree = cKDTree(ground_xy)

    query_xy = np.column_stack([x, y])
    n = len(query_xy)

    k = min(max(1, p.idw_k), len(ground_xy))
    power = p.idw_power

    result = np.empty(n, dtype=np.float64)

    print(f"\n>> {tag} IDW: ground={len(ground_xy):,}, k={k}, p={power}")

    for s in range(0, n, p.idw_query_chunk_size):
        e = min(s + p.idw_query_chunk_size, n)

        dist, nn = tree.query(
            query_xy[s:e],
            k=k,
            workers=-1
        )

        if k == 1:
            dist = dist[:, None]
            nn = nn[:, None]

        z_nei = ground_z[nn]

        zero = dist <= 1e-12
        has_zero = zero.any(axis=1)

        w = 1.0 / np.maximum(dist, 1e-6) ** power
        pred = np.sum(w * z_nei, axis=1) / np.sum(w, axis=1)

        if np.any(has_zero):
            rows = np.where(has_zero)[0]
            cols = np.argmax(zero[rows], axis=1)
            pred[rows] = z_nei[rows, cols]

        result[s:e] = pred
        print(f"   {tag}: {e:,}/{n:,}")

    return result


# =========================================================
# 5) HAG
# =========================================================
def compute_hag(z, z_ground, clip_negative=True):
    raw = z - z_ground

    if clip_negative:
        hag = np.maximum(raw, 0.0)
    else:
        hag = raw.copy()

    return hag.astype(np.float32), raw.astype(np.float32)


# =========================================================
# 6) DEM输出
# =========================================================
def export_dem_geotiff(
    p,
    las_obj,
    ground_mask,
    out_path,
    tag
):
    if not p.export_dem_geotiff:
        return

    try:
        import rasterio
        from rasterio.transform import from_origin
    except Exception as e:
        print(f"[WARN] rasterio不可用，跳过DEM输出: {e}")
        return

    x = np.asarray(las_obj.x, dtype=np.float64)
    y = np.asarray(las_obj.y, dtype=np.float64)
    z = np.asarray(las_obj.z, dtype=np.float64)

    idx = np.where(ground_mask)[0]
    gx = x[idx]
    gy = y[idx]
    gz = z[idx]

    valid = np.isfinite(gx) & np.isfinite(gy) & np.isfinite(gz)
    gx, gy, gz = gx[valid], gy[valid], gz[valid]

    minx, maxx = x.min(), x.max()
    miny, maxy = y.min(), y.max()

    res = p.dem_resolution

    width = int(np.ceil((maxx - minx) / res)) + 1
    height = int(np.ceil((maxy - miny) / res)) + 1

    total_cells = width * height

    if total_cells > p.dem_max_cells:
        print(
            f"[WARN] {tag} DEM太大: {width}×{height}={total_cells:,}，跳过"
        )
        return

    print(f">> 输出 {tag} DEM: {width}×{height}, res={res}")

    xs = minx + (np.arange(width) + 0.5) * res
    ys = maxy - (np.arange(height) + 0.5) * res

    tree = cKDTree(np.column_stack([gx, gy]))
    k = min(max(1, p.idw_k), len(gx))

    dem = np.empty((height, width), dtype=np.float32)

    chunk_rows = min(500, height)

    for rs in range(0, height, chunk_rows):
        re = min(rs + chunk_rows, height)

        yy, xx = np.meshgrid(
            ys[rs:re],
            xs,
            indexing="ij"
        )

        qxy = np.column_stack([
            xx.ravel(),
            yy.ravel()
        ])

        dist, nn = tree.query(qxy, k=k, workers=-1)

        if k == 1:
            dist = dist[:, None]
            nn = nn[:, None]

        z_nei = gz[nn]

        zero = dist <= 1e-12
        has_zero = zero.any(axis=1)

        w = 1.0 / np.maximum(dist, 1e-6) ** p.idw_power
        pred = np.sum(w * z_nei, axis=1) / np.sum(w, axis=1)

        if np.any(has_zero):
            rows = np.where(has_zero)[0]
            cols = np.argmax(zero[rows], axis=1)
            pred[rows] = z_nei[rows, cols]

        dem[rs:re] = pred.reshape(
            re-rs,
            width
        ).astype(np.float32)

    transform = from_origin(
        minx,
        maxy,
        res,
        res
    )

    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype=np.float32,
        crs=f"EPSG:{p.point_epsg}",
        transform=transform,
        nodata=np.nan,
        compress="lzw"
    ) as ds:
        ds.write(dem, 1)

    print("   已保存:", out_path)


# =========================================================
# 7) LAS写出
# =========================================================
def add_dim_if_missing(las_obj, name, dtype=np.float32):
    if get_dimension_case_insensitive(las_obj, name) is None:
        las_obj.add_extra_dim(
            laspy.ExtraBytesParams(
                name=name,
                type=dtype
            )
        )


def save_subset_las(source_las, mask, path, class_code=None):
    mask = np.asarray(mask, dtype=bool)

    if mask.sum() == 0:
        print(f"[WARN] {os.path.basename(path)}为空，跳过")
        return

    out = laspy.LasData(source_las.header)
    out.points = source_las.points[mask].copy()

    if class_code is not None:
        out.classification = np.full(
            mask.sum(),
            class_code,
            dtype=np.uint8
        )

    out.write(path)



def save_method_las_with_single_hag(
    source_las,
    ground_mask,
    hag_values,
    ground_z_values,
    out_path
):
    """
    为某一种地面提取方法输出独立LAS。

    每个LAS中：
    - HAG：该方法计算得到的离地高度；
    - GroundZ：该方法通过IDW构建的地面参考面高程；
    - Classification=2：该方法识别出的地面参考点；
    - Classification=1：其他点。

    注意：
    每个LAS只保存“当前方法”的HAG和GroundZ，
    不把其他方法的结果混入同一个LAS。
    """
    out = laspy.LasData(
        source_las.header.copy()
    )

    out.points = source_las.points.copy()

    # -----------------------------------------------------
    # HAG
    # -----------------------------------------------------
    hag_name = get_dimension_case_insensitive(
        out,
        "HAG"
    )

    if hag_name is None:
        out.add_extra_dim(
            laspy.ExtraBytesParams(
                name="HAG",
                type=np.float32
            )
        )

        hag_name = get_dimension_case_insensitive(
            out,
            "HAG"
        )

    out[hag_name] = np.asarray(
        hag_values,
        dtype=np.float32
    )

    # -----------------------------------------------------
    # GroundZ
    # 当前方法IDW插值得到的地面参考面高程
    # -----------------------------------------------------
    groundz_name = get_dimension_case_insensitive(
        out,
        "GroundZ"
    )

    if groundz_name is None:
        out.add_extra_dim(
            laspy.ExtraBytesParams(
                name="GroundZ",
                type=np.float64
            )
        )

        groundz_name = get_dimension_case_insensitive(
            out,
            "GroundZ"
        )

    out[groundz_name] = np.asarray(
        ground_z_values,
        dtype=np.float64
    )

    # -----------------------------------------------------
    # Classification
    # -----------------------------------------------------
    classification = np.full(
        len(out),
        1,
        dtype=np.uint8
    )

    classification[
        np.asarray(
            ground_mask,
            dtype=bool
        )
    ] = 2

    out.classification = classification

    out.write(
        out_path
    )

    print(
        f">> 已保存: {out_path}"
    )

    print(
        "   字段: HAG + GroundZ"
    )

    return out


# =========================================================
# 8) 主流程：四种方法对比
# =========================================================
def run(p):
    t0 = time.time()

    validate_file(
        p.in_las,
        "输入点云"
    )

    ensure_dir(
        p.out_dir
    )

    las = laspy.read(
        p.in_las
    )

    print(">> LAS字段:")
    print(
        "   " +
        ", ".join(
            list_all_dimensions(las)
        )
    )

    print(
        f">> 总点数: "
        f"{len(las):,}"
    )

    z = np.asarray(
        las.z,
        dtype=np.float64
    )

    # =====================================================
    # A. CSF
    # =====================================================
    ground_csf = detect_ground_csf(
        p,
        las
    )

    if ground_csf.sum() < p.min_ground_points:
        raise RuntimeError(
            f"CSF地面点太少: "
            f"{ground_csf.sum()}"
        )

    # =====================================================
    # B. CSF + OSAVI
    # =====================================================
    (
        ground_csf_osavi,
        threshold_csf_osavi
    ) = refine_candidate_by_vegetation_index(
        p,
        las,
        ground_csf,
        "CSF+OSAVI"
    )

    # =====================================================
    # C. Local P1
    # =====================================================
    ground_p1 = detect_ground_local_p1(
        p,
        las
    )

    # =====================================================
    # D. Local P1 + OSAVI
    # =====================================================
    (
        ground_p1_osavi,
        threshold_p1_osavi
    ) = refine_candidate_by_vegetation_index(
        p,
        las,
        ground_p1,
        "P1+OSAVI"
    )

    # =====================================================
    # 四组统一使用IDW
    # =====================================================
    print(
        "\n========== 四组统一使用IDW =========="
    )

    zground_csf = idw_ground_surface(
        p,
        las,
        ground_csf,
        "CSF"
    )

    zground_csf_osavi = idw_ground_surface(
        p,
        las,
        ground_csf_osavi,
        "CSF+OSAVI"
    )

    zground_p1 = idw_ground_surface(
        p,
        las,
        ground_p1,
        "P1"
    )

    zground_p1_osavi = idw_ground_surface(
        p,
        las,
        ground_p1_osavi,
        "P1+OSAVI"
    )

    # =====================================================
    # HAG
    # =====================================================
    print(
        "\n========== 构建四组HAG =========="
    )

    hag_csf, raw_csf = compute_hag(
        z,
        zground_csf,
        p.clip_negative_hag_to_zero
    )

    hag_csf_osavi, raw_csf_osavi = compute_hag(
        z,
        zground_csf_osavi,
        p.clip_negative_hag_to_zero
    )

    hag_p1, raw_p1 = compute_hag(
        z,
        zground_p1,
        p.clip_negative_hag_to_zero
    )

    hag_p1_osavi, raw_p1_osavi = compute_hag(
        z,
        zground_p1_osavi,
        p.clip_negative_hag_to_zero
    )

    # =====================================================
    # 四种方法分别输出独立LAS
    # 每个LAS只有一个标准字段HAG
    # =====================================================
    print(
        "\n========== 输出四套单HAG点云 =========="
    )

    csf_full_path = os.path.join(
        p.out_dir,
        "CSF_with_HAG.las"
    )

    csf_osavi_full_path = os.path.join(
        p.out_dir,
        "CSF_OSAVI_with_HAG.las"
    )

    p1_full_path = os.path.join(
        p.out_dir,
        "P1_with_HAG.las"
    )

    p1_osavi_full_path = os.path.join(
        p.out_dir,
        "P1_OSAVI_with_HAG.las"
    )

    out_csf = save_method_las_with_single_hag(
        source_las=las,
        ground_mask=ground_csf,
        hag_values=hag_csf,
        ground_z_values=zground_csf,
        out_path=csf_full_path
    )

    out_csf_osavi = save_method_las_with_single_hag(
        source_las=las,
        ground_mask=ground_csf_osavi,
        hag_values=hag_csf_osavi,
        ground_z_values=zground_csf_osavi,
        out_path=csf_osavi_full_path
    )

    out_p1 = save_method_las_with_single_hag(
        source_las=las,
        ground_mask=ground_p1,
        hag_values=hag_p1,
        ground_z_values=zground_p1,
        out_path=p1_full_path
    )

    out_p1_osavi = save_method_las_with_single_hag(
        source_las=las,
        ground_mask=ground_p1_osavi,
        hag_values=hag_p1_osavi,
        ground_z_values=zground_p1_osavi,
        out_path=p1_osavi_full_path
    )

    # =====================================================
    # 四套地面点LAS
    # =====================================================
    save_subset_las(
        out_csf,
        ground_csf,
        os.path.join(
            p.out_dir,
            "ground_CSF.las"
        ),
        class_code=2
    )

    save_subset_las(
        out_csf_osavi,
        ground_csf_osavi,
        os.path.join(
            p.out_dir,
            "ground_CSF_OSAVI.las"
        ),
        class_code=2
    )

    save_subset_las(
        out_p1,
        ground_p1,
        os.path.join(
            p.out_dir,
            "ground_LocalP1.las"
        ),
        class_code=2
    )

    save_subset_las(
        out_p1_osavi,
        ground_p1_osavi,
        os.path.join(
            p.out_dir,
            "ground_LocalP1_OSAVI.las"
        ),
        class_code=2
    )

    # =====================================================
    # 四套DEM
    # =====================================================
    if p.export_dem_geotiff:

        print(
            "\n========== 输出四套DEM =========="
        )

        export_dem_geotiff(
            p,
            las,
            ground_csf,
            os.path.join(
                p.out_dir,
                "DEM_CSF_IDW.tif"
            ),
            "CSF"
        )

        export_dem_geotiff(
            p,
            las,
            ground_csf_osavi,
            os.path.join(
                p.out_dir,
                "DEM_CSF_OSAVI_IDW.tif"
            ),
            "CSF+OSAVI"
        )

        export_dem_geotiff(
            p,
            las,
            ground_p1,
            os.path.join(
                p.out_dir,
                "DEM_P1_IDW.tif"
            ),
            "P1"
        )

        export_dem_geotiff(
            p,
            las,
            ground_p1_osavi,
            os.path.join(
                p.out_dir,
                "DEM_P1_OSAVI_IDW.tif"
            ),
            "P1+OSAVI"
        )

    # =====================================================
    # QC统计
    # =====================================================
    removed_csf = int(
        (
            ground_csf &
            ~ground_csf_osavi
        ).sum()
    )

    removed_p1 = int(
        (
            ground_p1 &
            ~ground_p1_osavi
        ).sum()
    )

    qc = pd.DataFrame([
        {
            "Method": "CSF",
            "Ground_points": int(
                ground_csf.sum()
            ),
            "Ground_ratio_percent": float(
                ground_csf.mean() * 100
            ),
            "VI_removed_points": 0,
            "VI_removed_percent": 0.0,
            "Raw_HAG_negative_ratio_percent": float(
                (raw_csf < 0).mean() * 100
            ),
            "HAG_mean_m": float(
                np.mean(hag_csf)
            ),
            "HAG_std_m": float(
                np.std(hag_csf)
            ),
            "HAG_max_m": float(
                np.max(hag_csf)
            ),
        },

        {
            "Method": "CSF_OSAVI",
            "Ground_points": int(
                ground_csf_osavi.sum()
            ),
            "Ground_ratio_percent": float(
                ground_csf_osavi.mean() * 100
            ),
            "VI_removed_points": removed_csf,
            "VI_removed_percent": float(
                removed_csf
                /
                max(
                    1,
                    ground_csf.sum()
                )
                *
                100
            ),
            "Raw_HAG_negative_ratio_percent": float(
                (raw_csf_osavi < 0).mean() * 100
            ),
            "HAG_mean_m": float(
                np.mean(hag_csf_osavi)
            ),
            "HAG_std_m": float(
                np.std(hag_csf_osavi)
            ),
            "HAG_max_m": float(
                np.max(hag_csf_osavi)
            ),
        },

        {
            "Method": "Local_P1",
            "Ground_points": int(
                ground_p1.sum()
            ),
            "Ground_ratio_percent": float(
                ground_p1.mean() * 100
            ),
            "VI_removed_points": 0,
            "VI_removed_percent": 0.0,
            "Raw_HAG_negative_ratio_percent": float(
                (raw_p1 < 0).mean() * 100
            ),
            "HAG_mean_m": float(
                np.mean(hag_p1)
            ),
            "HAG_std_m": float(
                np.std(hag_p1)
            ),
            "HAG_max_m": float(
                np.max(hag_p1)
            ),
        },

        {
            "Method": "Local_P1_OSAVI",
            "Ground_points": int(
                ground_p1_osavi.sum()
            ),
            "Ground_ratio_percent": float(
                ground_p1_osavi.mean() * 100
            ),
            "VI_removed_points": removed_p1,
            "VI_removed_percent": float(
                removed_p1
                /
                max(
                    1,
                    ground_p1.sum()
                )
                *
                100
            ),
            "Raw_HAG_negative_ratio_percent": float(
                (raw_p1_osavi < 0).mean() * 100
            ),
            "HAG_mean_m": float(
                np.mean(hag_p1_osavi)
            ),
            "HAG_std_m": float(
                np.std(hag_p1_osavi)
            ),
            "HAG_max_m": float(
                np.max(hag_p1_osavi)
            ),
        },
    ])

    params_df = pd.DataFrame([
        [
            "local_grid_size_m",
            p.local_grid_size
        ],
        [
            "local_low_percentile",
            p.local_low_percentile
        ],
        [
            "min_points_per_grid",
            p.min_points_per_grid
        ],
        [
            "veg_index_name",
            p.veg_index_name
        ],
        [
            "veg_threshold_method",
            p.veg_threshold_method
        ],
        [
            "manual_veg_index_threshold",
            p.veg_index_threshold
        ],
        [
            "CSF_OSAVI_threshold_used",
            threshold_csf_osavi
        ],
        [
            "P1_OSAVI_threshold_used",
            threshold_p1_osavi
        ],
        [
            "veg_index_rule",
            p.veg_index_rule
        ],
        [
            "otsu_source",
            p.otsu_source
        ],
        [
            "idw_k",
            p.idw_k
        ],
        [
            "idw_power",
            p.idw_power
        ],
        [
            "csf_cloth_resolution",
            p.csf_cloth_resolution
        ],
        [
            "csf_rigidness",
            p.csf_rigidness
        ],
        [
            "csf_class_threshold",
            p.csf_class_threshold
        ],
        [
            "csf_iterations",
            p.csf_iterations
        ],
    ], columns=[
        "Parameter",
        "Value"
    ])

    qc_path = os.path.join(
        p.out_dir,
        "Ground_4_Method_Comparison_QC.xlsx"
    )

    with pd.ExcelWriter(
        qc_path,
        engine="openpyxl"
    ) as writer:

        qc.to_excel(
            writer,
            sheet_name="MethodComparison",
            index=False
        )

        params_df.to_excel(
            writer,
            sheet_name="Parameters",
            index=False
        )

    print(
        "\n========== 完成 =========="
    )

    print(
        "A CSF结果:",
        csf_full_path
    )

    print(
        "B CSF+OSAVI结果:",
        csf_osavi_full_path
    )

    print(
        "C P1结果:",
        p1_full_path
    )

    print(
        "D P1+OSAVI结果:",
        p1_osavi_full_path
    )

    print(
        "四个LAS中均包含字段: HAG + GroundZ"
    )

    print(
        "QC:",
        qc_path
    )

    print(
        f"总耗时: "
        f"{(time.time() - t0) / 60:.2f} min"
    )


# =========================================================
# 日志输出
# =========================================================
def export_log(log_text, out_dir):
    ensure_dir(out_dir)

    path = os.path.join(
        out_dir,
        "运行日志.txt"
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:
        f.write(log_text)

    return path


if __name__ == "__main__":
    params = GroundParams()

    original_stdout = sys.stdout
    original_stderr = sys.stderr

    log_buffer = StringIO()
    tee = Tee(
        original_stdout,
        log_buffer
    )

    sys.stdout = tee
    sys.stderr = tee

    try:
        run(params)

    except Exception as e:
        print("\n❌ 程序运行失败")
        print(
            f"错误类型: {type(e).__name__}"
        )
        print(
            f"错误信息: {e}"
        )
        traceback.print_exc()

    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr

        try:
            log_path = export_log(
                log_buffer.getvalue(),
                params.out_dir
            )
            print(
                f">> 运行日志已保存: {log_path}"
            )
        except Exception as e:
            print(
                f"[WARN] 日志保存失败: {e}"
            )