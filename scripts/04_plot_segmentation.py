# -*- coding: utf-8 -*-
"""
按小区SHP对LAS点云分类（只用XY） + 外点回填
并在最终结果中：
1) 对每个小区内部做后处理滤波（统计滤波 + 半径滤波）
2) 删除小于指定点数的小区
3) 删除未分类点（0类）

修复点：
1) Shapely 2.x 的 STRtree.query 默认返回“索引数组”，原先当几何对象用会导致 inside=0
2) 增加 SHP bbox 粗筛（大幅提速）
3) 外点最近 polygon 使用批量 query_nearest（避免逐点循环卡死）
"""

import os
import numpy as np
import laspy
import geopandas as gpd
from tqdm import tqdm

from shapely.geometry import Point
from shapely.prepared import prep
from shapely.strtree import STRtree

from scipy.spatial import cKDTree

# =========================================================
# 0) 输入输出（只改这里）
# =========================================================
IN_LAS = r"outputs/classification/REPLACE_WITH_RUN_FOLDER/Corn_only_filtered.las"
IN_SHP = r"inputs/plots.shp"
ID_FIELD = "Id"
PLOT_NAME_FIELD = "小区"

OUT_DIR = r"outputs/plot_segmentation"
os.makedirs(OUT_DIR, exist_ok=True)

OUT_LAS = os.path.join(OUT_DIR, "小区分割结果.las")
OUT_OUTSIDE_LAS = os.path.join(OUT_DIR, "shp范围外点.las")
OUT_LOOKUP_CSV = os.path.join(OUT_DIR, "plot_lookup.csv")
OUT_SUMMARY_CSV = os.path.join(OUT_DIR, "plot_point_count_summary.csv")

# =========================================================
# 1) 参数
# =========================================================
CHUNK_SIZE = 200_000  # 分块运行

# point_source_id 保存内部 PlotCode（1..N），兼容原流程
WRITE_TO_POINT_SOURCE_ID = True

# 同时保存SHP中的 Id 与“小区”名称编码
ID_EXTRA_DIM_NAME = "SHP_Id"
PLOT_NAME_CODE_DIM = "PlotNameID_u16"

USE_BUFFER_FOR_INSIDE = True
INSIDE_BUFFER_DIST = -0.50  # 给小区 polygon 向外扩 10 cm

# =========================================================
# 外点回填模式
# =========================================================
# "force"
#   = 当前做法：
#     先按最近 inside 点传播；
#     超过 MAX_NN_DIST 的剩余外点再强制分配到最近 polygon。
#
# "distance_only"
#   = 只按距离回填：
#     仅当外点到最近 inside 点的距离 <= MAX_NN_DIST 时才回填；
#     超过距离的点保持未分类（PlotCode=0），最终删除；
#     不再强制分配到最近 polygon。
OUTSIDE_ASSIGN_MODE = "distance_only"

# 外点到最近 inside 点的最大允许回填距离，单位 m
# 例：0.15 = 15 cm
# None = 不限制距离
MAX_NN_DIST = 0

# =========================================================
# 1.1) 小区内后处理滤波参数
# =========================================================
USE_PLOT_STATISTICAL_FILTER = False          # 是否启用小区内统计滤波
PLOT_FILTER_K = 8                           # 小区内统计滤波邻居数
PLOT_FILTER_STD_RATIO = 2.0                 # 小区内统计滤波标准差倍数

USE_PLOT_RADIUS_FILTER = False              # 是否启用小区内半径滤波
PLOT_RADIUS = 0.15                          # 小区内半径滤波半径（米）
PLOT_MIN_NEIGHBORS = 5                      # 半径内最少邻居数（不含自身）

MIN_POINTS_PER_PLOT_FOR_FILTER = 10         # 小区点数低于该值时跳过小区内滤波
MIN_POINTS_PER_PLOT_TO_KEEP = 500           # 小于这个点数的小区，整类删除

VERBOSE = True


def log(msg):
    if VERBOSE:
        print(msg)


# =========================================================
# 2) 读取 LAS（只用XY）
# =========================================================
las = laspy.read(IN_LAS)
x = np.asarray(las.x)
y = np.asarray(las.y)
npts = len(x)

print(f"[1] LAS 点数: {npts:,}")
print("[CHECK] LAS bounds:",
      float(x.min()), float(y.min()), float(x.max()), float(y.max()))

# =========================================================
# 3) 读取 SHP
# =========================================================
gdf = gpd.read_file(IN_SHP)
missing_fields = [
    f for f in [ID_FIELD, PLOT_NAME_FIELD]
    if f not in gdf.columns
]
if missing_fields:
    raise ValueError(
        f"SHP 中缺少字段: {missing_fields}。\n"
        f"当前字段：{list(gdf.columns)}\n"
        f"请确认 ID_FIELD 和 PLOT_NAME_FIELD。"
    )

# 只保留有效面
gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notnull()].copy()
gdf = gdf[gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
if len(gdf) == 0:
    raise RuntimeError("SHP 中没有有效 Polygon/MultiPolygon。")

# 修复无效几何
invalid_n = int((~gdf.is_valid).sum())
print(f"[CHECK] invalid polygons: {invalid_n} / {len(gdf)}")
if invalid_n > 0:
    print("[FIX] buffer(0) 修复无效几何 ...")
    gdf["geometry"] = gdf["geometry"].buffer(0)

print("[CHECK] SHP bounds:", gdf.total_bounds)
print("[CHECK] SHP CRS:", gdf.crs)
print("[CHECK] SHP 记录数:", len(gdf))
print("[CHECK] Id唯一值个数:", gdf[ID_FIELD].nunique(dropna=False))
print("[CHECK] 小区名称唯一值个数:", gdf[PLOT_NAME_FIELD].nunique(dropna=False))

id_vals = gdf[ID_FIELD].values
plot_name_vals = gdf[PLOT_NAME_FIELD].astype(str).values
polys0 = list(gdf.geometry.values)

# inside 判定用 buffer（只影响 inside）
if USE_BUFFER_FOR_INSIDE:
    polys_in = [p.buffer(INSIDE_BUFFER_DIST) for p in polys0]
    print(f"[2] inside 判定使用 buffer={INSIDE_BUFFER_DIST} m（仅用于inside判断）")
else:
    polys_in = polys0
    print("[2] inside 判定不使用 buffer")

# =========================================================
# 4) STRtree + prepared（Shapely 2.x query 返回索引）
# =========================================================
tree_in = STRtree(polys_in)   # 用于 inside 候选
tree0 = STRtree(polys0)       # 用于最近 polygon
preps_in = [prep(g) for g in polys_in]  # covers 精判加速

# =========================================================
# 5) bbox 粗筛（大幅提速）
# =========================================================
minx, miny, maxx, maxy = gdf.total_bounds
bbox_mask = (x >= minx) & (x <= maxx) & (y >= miny) & (y <= maxy)
idx_bbox = np.flatnonzero(bbox_mask)
print(f"[FAST] bbox粗筛：进入 inside 精判点数 {idx_bbox.size:,} / {npts:,}")

assigned_idx = np.full(npts, -1, dtype=np.int32)

# =========================================================
# 6) inside 归类（分块，query 返回索引）
# =========================================================
def classify_chunk_indices(idxs):
    """对 idxs 这批点做 inside 判定，返回对应 polygon 索引或 -1"""
    out_idx = np.full(len(idxs), -1, dtype=np.int32)
    for t in range(len(idxs)):
        i = int(idxs[t])
        pt = Point(float(x[i]), float(y[i]))

        cand = tree_in.query(pt)  # Shapely 2.x：返回候选 polygon 的索引数组
        if len(cand) == 0:
            continue

        # 精判 covers（包含边界）
        for j in cand:
            j = int(j)
            if preps_in[j].covers(pt):
                out_idx[t] = j
                break
    return out_idx


print("[3] SHP 内点归类（分块）...")
for s in tqdm(range(0, idx_bbox.size, CHUNK_SIZE)):
    e = min(idx_bbox.size, s + CHUNK_SIZE)
    chunk_ids = idx_bbox[s:e]
    assigned_idx[chunk_ids] = classify_chunk_indices(chunk_ids)

inside_mask = assigned_idx >= 0
outside_mask = ~inside_mask
n_in = int(inside_mask.sum())
n_out = int(outside_mask.sum())
print(f"[4] SHP 内点: {n_in:,}；SHP 外点: {n_out:,}；outside比例={n_out / max(1, npts) * 100:.2f}%")

# =========================================================
# 7) 外点回填
# =========================================================
mode = str(
    OUTSIDE_ASSIGN_MODE
).strip().lower()

if mode not in {
    "force",
    "distance_only"
}:
    raise ValueError(
        "OUTSIDE_ASSIGN_MODE 只支持 "
        "'force' 或 'distance_only'"
    )

print(
    f"[5] 外点回填模式: {mode}"
)

if n_out > 0:

    out_idx_global = np.flatnonzero(
        outside_mask
    )

    outside_xy = np.column_stack([
        x[outside_mask],
        y[outside_mask]
    ])

    # -----------------------------------------------------
    # 7.1 最近 inside 点传播
    # -----------------------------------------------------
    need_fallback = np.ones(
        outside_xy.shape[0],
        dtype=bool
    )

    if n_in > 0:

        inside_xy = np.column_stack([
            x[inside_mask],
            y[inside_mask]
        ])

        tree_pts = cKDTree(
            inside_xy
        )

        dists, nn_local = tree_pts.query(
            outside_xy,
            k=1,
            workers=-1
        )

        inside_global = np.flatnonzero(
            inside_mask
        )

        nn_assigned = assigned_idx[
            inside_global[
                nn_local
            ]
        ]

        if MAX_NN_DIST is None:

            ok = np.ones(
                len(dists),
                dtype=bool
            )

        else:

            ok = (
                dists
                <=
                float(
                    MAX_NN_DIST
                )
            )

        assigned_idx[
            out_idx_global[
                ok
            ]
        ] = nn_assigned[
            ok
        ]

        need_fallback = ~ok

        print(
            f"[5] 最近 inside 点回填成功: "
            f"{int(ok.sum()):,} / {n_out:,}"
        )

        if MAX_NN_DIST is None:
            print(
                "[5] MAX_NN_DIST=None，"
                "最近inside点传播不限制距离。"
            )
        else:
            print(
                f"[5] 最大允许回填距离: "
                f"{MAX_NN_DIST} m"
            )

    else:

        print(
            "[5] 无 inside 点。"
        )

        need_fallback[:] = True

    # -----------------------------------------------------
    # 7.2 force模式：
    #     对距离传播失败的点，继续强制最近polygon
    # -----------------------------------------------------
    if mode == "force":

        if need_fallback.any():

            fb_global = out_idx_global[
                need_fallback
            ]

            xo = outside_xy[
                need_fallback,
                0
            ]

            yo = outside_xy[
                need_fallback,
                1
            ]

            print(
                f"[5] force模式："
                f"剩余 {fb_global.size:,} 个外点"
                "强制分配到最近 polygon"
            )

            try:

                import shapely

                pts = shapely.points(
                    xo,
                    yo
                )

                r = tree0.query_nearest(
                    pts
                )

                idx_arr = (
                    r[0]
                    if isinstance(
                        r,
                        tuple
                    )
                    else r
                )

                assigned_idx[
                    fb_global
                ] = np.asarray(
                    idx_arr,
                    dtype=np.int32
                )

            except Exception as e:

                print(
                    "[WARN] 批量 query_nearest 失败，"
                    "回退逐点:",
                    repr(e)
                )

                for ii in tqdm(
                    range(
                        fb_global.size
                    ),
                    desc="Force outside -> nearest polygon"
                ):

                    pt = Point(
                        float(
                            xo[ii]
                        ),
                        float(
                            yo[ii]
                        )
                    )

                    r = tree0.query_nearest(
                        pt
                    )

                    idx_arr = (
                        r[0]
                        if isinstance(
                            r,
                            tuple
                        )
                        else r
                    )

                    j = (
                        int(
                            idx_arr[0]
                        )
                        if isinstance(
                            idx_arr,
                            np.ndarray
                        )
                        else int(
                            idx_arr
                        )
                    )

                    assigned_idx[
                        fb_global[ii]
                    ] = j

        # 最终兜底：
        # force模式下仍有 -1 时，继续强制最近polygon
        remain = (
            assigned_idx
            <
            0
        )

        if remain.any():

            idxs = np.flatnonzero(
                remain
            )

            print(
                f"[WARN] force模式仍有未分类点 "
                f"{idxs.size:,}，"
                "再次强制最近 polygon..."
            )

            try:

                import shapely

                pts = shapely.points(
                    x[idxs],
                    y[idxs]
                )

                r = tree0.query_nearest(
                    pts
                )

                idx_arr = (
                    r[0]
                    if isinstance(
                        r,
                        tuple
                    )
                    else r
                )

                assigned_idx[
                    idxs
                ] = np.asarray(
                    idx_arr,
                    dtype=np.int32
                )

            except Exception:

                for i in tqdm(
                    idxs,
                    desc="Force nearest polygon for remain"
                ):

                    pt = Point(
                        float(
                            x[i]
                        ),
                        float(
                            y[i]
                        )
                    )

                    r = tree0.query_nearest(
                        pt
                    )

                    idx_arr = (
                        r[0]
                        if isinstance(
                            r,
                            tuple
                        )
                        else r
                    )

                    j = (
                        int(
                            idx_arr[0]
                        )
                        if isinstance(
                            idx_arr,
                            np.ndarray
                        )
                        else int(
                            idx_arr
                        )
                    )

                    assigned_idx[
                        i
                    ] = j

    # -----------------------------------------------------
    # 7.3 distance_only模式：
    #     不再强制最近polygon
    # -----------------------------------------------------
    elif mode == "distance_only":

        remain = (
            assigned_idx
            <
            0
        )

        n_remain = int(
            remain.sum()
        )

        print(
            f"[5] distance_only模式："
            f"超过距离、保持未分类的点 = "
            f"{n_remain:,}"
        )

        print(
            "[5] 这些点不会强制分配到任何小区，"
            "最终将按 PlotCode=0 删除。"
        )

else:

    print(
        "[5] 没有SHP外点，无需回填。"
    )


# =========================================================
# 8) 同时映射 SHP Id 和 小区名称
#    注意：distance_only 模式下允许 assigned_idx=-1
# =========================================================

valid_assigned_mask = (
    assigned_idx
    >=
    0
)

n_unassigned = int(
    (
        ~valid_assigned_mask
    ).sum()
)

print(
    f"[6] 最终已分配点: "
    f"{int(valid_assigned_mask.sum()):,}"
)

print(
    f"[6] 最终未分配点: "
    f"{n_unassigned:,}"
)

# ---------------------------------------------------------
# 8.1 内部统一 PlotCode
# 未分配点保持 PlotCode=0
# ---------------------------------------------------------
plot_u16 = np.zeros(
    npts,
    dtype=np.uint16
)

polygon_indices_used = np.unique(
    assigned_idx[
        valid_assigned_mask
    ]
)

polygon_to_plotcode = {
    int(poly_idx): i + 1
    for i, poly_idx in enumerate(
        polygon_indices_used
    )
}

if valid_assigned_mask.any():

    plot_u16[
        valid_assigned_mask
    ] = np.array(
        [
            polygon_to_plotcode[
                int(poly_idx)
            ]
            for poly_idx in assigned_idx[
                valid_assigned_mask
            ]
        ],
        dtype=np.uint16
    )


# ---------------------------------------------------------
# 8.1.1 小区名称编码
# 未分配点保持 0
# ---------------------------------------------------------
unique_plot_names = list(
    dict.fromkeys(
        plot_name_vals.astype(
            str
        ).tolist()
    )
)

plot_name_to_code = {
    name: i + 1
    for i, name in enumerate(
        unique_plot_names
    )
}

plot_name_code = np.zeros(
    npts,
    dtype=np.uint16
)

if valid_assigned_mask.any():

    assigned_names = plot_name_vals[
        assigned_idx[
            valid_assigned_mask
        ]
    ].astype(
        str
    )

    plot_name_code[
        valid_assigned_mask
    ] = np.array(
        [
            plot_name_to_code[
                str(name)
            ]
            for name in assigned_names
        ],
        dtype=np.uint16
    )


# ---------------------------------------------------------
# 8.1.2 SHP Id
# 未分配点保持 0
# ---------------------------------------------------------
id_point_values = np.zeros(
    npts,
    dtype=np.int32
)

# 先判断整个SHP的Id是否可直接按整数保存
id_numeric_ok = True

try:

    id_vals_numeric = np.asarray(
        id_vals,
        dtype=np.float64
    )

    if not np.all(
        np.isfinite(
            id_vals_numeric
        )
    ):
        id_numeric_ok = False

    if (
        id_numeric_ok
        and
        not np.allclose(
            id_vals_numeric,
            np.round(
                id_vals_numeric
            )
        )
    ):
        id_numeric_ok = False

except Exception:

    id_numeric_ok = False


if id_numeric_ok:

    if valid_assigned_mask.any():

        id_point_values[
            valid_assigned_mask
        ] = np.round(
            id_vals_numeric[
                assigned_idx[
                    valid_assigned_mask
                ]
            ]
        ).astype(
            np.int32
        )

    id_storage_mode = (
        "original_numeric"
    )

else:

    unique_ids = list(
        dict.fromkeys(
            [
                str(v)
                for v in id_vals
            ]
        )
    )

    id_to_code = {
        value: i + 1
        for i, value in enumerate(
            unique_ids
        )
    }

    if valid_assigned_mask.any():

        assigned_ids = id_vals[
            assigned_idx[
                valid_assigned_mask
            ]
        ]

        id_point_values[
            valid_assigned_mask
        ] = np.array(
            [
                id_to_code[
                    str(v)
                ]
                for v in assigned_ids
            ],
            dtype=np.int32
        )

    id_storage_mode = (
        "encoded"
    )


# ---------------------------------------------------------
# 8.1.3 输出完整 lookup
# ---------------------------------------------------------
with open(
    OUT_LOOKUP_CSV,
    "w",
    encoding="utf-8-sig"
) as f:

    f.write(
        "PlotCode_u16,SHP_Id,PlotName,"
        "PlotNameID_u16,IdStorageMode\n"
    )

    for poly_idx in polygon_indices_used:

        poly_idx = int(
            poly_idx
        )

        plot_code = (
            polygon_to_plotcode[
                poly_idx
            ]
        )

        shp_id = id_vals[
            poly_idx
        ]

        plot_name = str(
            plot_name_vals[
                poly_idx
            ]
        )

        plot_name_id = (
            plot_name_to_code[
                plot_name
            ]
        )

        f.write(
            f"{plot_code},"
            f"{shp_id},"
            f"{plot_name},"
            f"{plot_name_id},"
            f"{id_storage_mode}\n"
        )

print(
    "[6] Lookup ->",
    OUT_LOOKUP_CSV
)

print(
    "[6] LAS中将同时保存："
)

print(
    "    point_source_id = PlotCode_u16"
)

print(
    f"    {ID_EXTRA_DIM_NAME} = SHP原始Id"
    if id_numeric_ok
    else
    f"    {ID_EXTRA_DIM_NAME} = SHP Id编码（真实值见lookup）"
)

print(
    f"    {PLOT_NAME_CODE_DIM} = "
    "小区名称编码（真实名称见lookup）"
)


# =========================================================
# 8.2) 对每个小区内部做滤波
# =========================================================
def filter_points_in_one_plot(global_indices):
    """
    对单个小区的点做后处理滤波（基于 XY）
    返回：在 global_indices 内部的 keep_local 掩膜
    """
    n = len(global_indices)
    keep_local = np.ones(n, dtype=bool)

    if n < MIN_POINTS_PER_PLOT_FOR_FILTER:
        return keep_local

    xy_plot = np.column_stack([x[global_indices], y[global_indices]])

    # ---------------------------------------------
    # A. 小区内统计滤波
    # ---------------------------------------------
    if USE_PLOT_STATISTICAL_FILTER:
        k_neighbors = min(max(1, PLOT_FILTER_K), n - 1)
        if k_neighbors >= 1:
            tree = cKDTree(xy_plot)
            dist, _ = tree.query(xy_plot, k=k_neighbors + 1)

            mean_dist = np.mean(dist[:, 1:], axis=1)
            mu = np.mean(mean_dist)
            sigma = np.std(mean_dist)
            threshold = mu + PLOT_FILTER_STD_RATIO * sigma

            keep_stat = mean_dist <= threshold
            keep_local &= keep_stat

    # 如果统计滤波后点太少，则回退
    if keep_local.sum() < MIN_POINTS_PER_PLOT_FOR_FILTER:
        keep_local[:] = True

    # ---------------------------------------------
    # B. 小区内半径滤波
    # ---------------------------------------------
    if USE_PLOT_RADIUS_FILTER:
        idx_work = np.where(keep_local)[0]
        if len(idx_work) >= MIN_POINTS_PER_PLOT_FOR_FILTER:
            xy_work = xy_plot[idx_work]
            tree = cKDTree(xy_work)
            neighbors_list = tree.query_ball_point(xy_work, r=PLOT_RADIUS)

            neighbor_counts = np.array(
                [max(0, len(lst) - 1) for lst in neighbors_list],
                dtype=np.int32
            )

            keep_radius_work = neighbor_counts >= PLOT_MIN_NEIGHBORS

            keep_radius = np.zeros(n, dtype=bool)
            keep_radius[idx_work[keep_radius_work]] = True

            if keep_radius.sum() >= MIN_POINTS_PER_PLOT_FOR_FILTER:
                keep_local = keep_radius

    return keep_local


print("[6.2] 开始按小区做后处理滤波（统计滤波 + 半径滤波）...")

keep_mask_plot_filter = np.zeros(npts, dtype=bool)
all_plot_ids = np.unique(plot_u16)

for pid in tqdm(all_plot_ids, desc="Filtering plots"):
    if pid <= 0:
        continue

    idx_plot = np.flatnonzero(plot_u16 == pid)
    if idx_plot.size == 0:
        continue

    keep_local = filter_points_in_one_plot(idx_plot)
    keep_mask_plot_filter[idx_plot[keep_local]] = True

n_keep_after_plot_filter = int(keep_mask_plot_filter.sum())
n_drop_after_plot_filter = int((~keep_mask_plot_filter).sum())

print(f"[6.2] 小区内滤波后保留点数: {n_keep_after_plot_filter:,}")
print(f"[6.2] 小区内滤波后删除点数: {n_drop_after_plot_filter:,}")

plot_u16_filtered = plot_u16[keep_mask_plot_filter]
id_point_values_filtered = id_point_values[keep_mask_plot_filter]
plot_name_code_filtered = plot_name_code[keep_mask_plot_filter]
outside_mask_filtered = outside_mask[keep_mask_plot_filter]

# =========================================================
# 8.5) 删除小于阈值点数的小区，并删除未分类点
# =========================================================
print(f"[6.5] 开始删除小于 {MIN_POINTS_PER_PLOT_TO_KEEP} 点的小区，并删除未分类点...")

ids_all, counts_all = np.unique(plot_u16_filtered, return_counts=True)
count_map = {int(pid): int(c) for pid, c in zip(ids_all, counts_all)}

small_plot_ids = [
    pid for pid, c in count_map.items()
    if pid > 0 and c < MIN_POINTS_PER_PLOT_TO_KEEP
]

print(f"[6.5] 小于 {MIN_POINTS_PER_PLOT_TO_KEEP} 点的小区数: {len(small_plot_ids)}")
if len(small_plot_ids) > 0:
    print(f"[6.5] 将删除的小区ID: {small_plot_ids}")

# 先基于全局长度构造最终保留掩膜
keep_mask_final = keep_mask_plot_filter.copy()

# 删除未分类点
keep_mask_final &= (plot_u16 > 0)

# 删除过小小区
if len(small_plot_ids) > 0:
    keep_mask_final &= ~np.isin(plot_u16, small_plot_ids)

n_keep = int(keep_mask_final.sum())
n_drop = int((~keep_mask_final).sum())
print(f"[6.5] 最终保留点数: {n_keep:,}")
print(f"[6.5] 最终删除点数: {n_drop:,}")

plot_u16_kept = plot_u16[keep_mask_final]
id_values_kept = id_point_values[keep_mask_final]
plot_name_code_kept = plot_name_code[keep_mask_final]

# =========================================================
# 9) 写出主LAS（同时保存 Id + 小区名称编码）
# =========================================================
from laspy import ExtraBytesParams

out = laspy.LasData(las.header.copy())
out.points = las.points[keep_mask_final].copy()

# 9.1 内部PlotCode
if WRITE_TO_POINT_SOURCE_ID:
    out.point_source_id = plot_u16_kept

# 9.2 保存 SHP Id
if ID_EXTRA_DIM_NAME not in out.point_format.dimension_names:
    out.add_extra_dim(
        ExtraBytesParams(name=ID_EXTRA_DIM_NAME, type=np.int32)
    )
out[ID_EXTRA_DIM_NAME] = id_values_kept.astype(np.int32)

# 9.3 保存 小区名称编码
if PLOT_NAME_CODE_DIM not in out.point_format.dimension_names:
    out.add_extra_dim(
        ExtraBytesParams(name=PLOT_NAME_CODE_DIM, type=np.uint16)
    )
out[PLOT_NAME_CODE_DIM] = plot_name_code_kept.astype(np.uint16)

out.write(OUT_LAS)
print("[7] DONE ->", OUT_LAS)
print("[7] 已写入字段：point_source_id,", ID_EXTRA_DIM_NAME, PLOT_NAME_CODE_DIM)

# =========================================================
# 10) 导出最终保留的 outside 点子集（质检）
# =========================================================
outside_keep_mask = outside_mask & keep_mask_final

if outside_keep_mask.any():
    from laspy import ExtraBytesParams

    out2 = laspy.LasData(las.header.copy())
    out2.points = las.points[outside_keep_mask].copy()
    out2.point_source_id = plot_u16[outside_keep_mask]

    if ID_EXTRA_DIM_NAME not in out2.point_format.dimension_names:
        out2.add_extra_dim(
            ExtraBytesParams(name=ID_EXTRA_DIM_NAME, type=np.int32)
        )
    out2[ID_EXTRA_DIM_NAME] = id_point_values[outside_keep_mask].astype(np.int32)

    if PLOT_NAME_CODE_DIM not in out2.point_format.dimension_names:
        out2.add_extra_dim(
            ExtraBytesParams(name=PLOT_NAME_CODE_DIM, type=np.uint16)
        )
    out2[PLOT_NAME_CODE_DIM] = plot_name_code[outside_keep_mask].astype(np.uint16)

    out2.write(OUT_OUTSIDE_LAS)
    print("[8] Outside LAS ->", OUT_OUTSIDE_LAS)
else:
    print("[8] 没有最终保留的 outside 点。")

# =========================================================
# 11) 统计每小区点数（基于最终保留点）
#     同时输出 Id 和 小区名称
# =========================================================
ids, counts = np.unique(plot_u16_kept, return_counts=True)
plotcode_to_polygon = {
    code_: poly_idx
    for poly_idx, code_ in polygon_to_plotcode.items()
}

with open(OUT_SUMMARY_CSV, "w", encoding="utf-8-sig") as f:
    f.write("PlotCode_u16,point_count,SHP_Id,PlotName,PlotNameID_u16\n")
    for pid, c in zip(ids, counts):
        pid = int(pid)
        poly_idx = int(plotcode_to_polygon[pid])
        shp_id = id_vals[poly_idx]
        plot_name = str(plot_name_vals[poly_idx])
        plot_name_id = plot_name_to_code[plot_name]
        f.write(
            f"{pid},{int(c)},{shp_id},{plot_name},{plot_name_id}\n"
        )

print("[9] Summary ->", OUT_SUMMARY_CSV)
print(
    "✅ 完成：SHP分类 + 同时保存Id和小区名称 + 外点回填 + "
    "小区内滤波 + 删除小于阈值点数小区 + 删除未分类点"
)