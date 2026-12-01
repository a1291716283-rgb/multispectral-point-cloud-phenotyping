# -*- coding: utf-8 -*-
import os
import time
import numpy as np
import laspy
import rasterio
from rasterio.transform import rowcol
from pyproj import Transformer

# shp裁剪所需
import geopandas as gpd
from shapely.geometry import Point
from shapely.prepared import prep

try:
    # shapely 2.x 向量化接口（更快）
    import shapely
    _HAS_SHAPELY_V2 = hasattr(shapely, "points")
except Exception:
    _HAS_SHAPELY_V2 = False


# =========================================================
# 1) 路径与参数（只改这里）
# =========================================================
las_file = r"inputs/cloud_merged.las"
out_dir  = r"outputs/fusion"
os.makedirs(out_dir, exist_ok=True)

blue_tif    = r"inputs/result_Blue.tif"
green_tif   = r"inputs/result_Green.tif"
red_tif     = r"inputs/result_Red.tif"
rededge_tif = r"inputs/result_RedEdge.tif"
nir_tif     = r"inputs/result_NIR.tif"

# shp裁剪范围
clip_shp = r"inputs/clip_area.shp"

out_las = os.path.join(out_dir, "9.9-pointcloud_MS_indices.las")
out_txt = os.path.join(out_dir, "9.9-pointcloud_MS_indices.txt")

CHUNK_SIZE = 2_000_000
EXPORT_ALL_POINTS_TO_TXT = True
TXT_DELIMITER = "\t"
TXT_FLOAT_FMT = "%.6f"

# 点云坐标系 EPSG
POINT_EPSG = 32645


# =========================================================
# 1.1) 植被指数配置（以后只改这里）
# 公式里只允许使用：
# Blue, Green, Red, RedEdge, NIR, eps, np
# =========================================================
VEG_INDEX_FORMULAS = {
    "NDVI":  "(NIR - Red) / (NIR + Red + eps)",
    "OSAVI": "(NIR - Red) / (NIR + Red + 0.16 + eps)",  # 优化土壤调节植被指数
    # 下面这些需要时直接取消注释或继续新增
    # "RVI":   "NIR / (Red + eps)",
    # "DVI":   "NIR - Red",
    # "MSAVI": "(2*NIR + 1 - np.sqrt(np.maximum((2*NIR + 1)**2 - 8*(NIR - Red), 0))) / 2",
}


# =========================================================
# 2) 工具函数
# =========================================================
def sanitize_las_field_name(name: str) -> str:
    """
    LAS extra dim 字段名尽量简洁、安全。
    只保留字母数字和下划线；长度过长时截断。
    """
    safe = "".join(c if (c.isalnum() or c == "_") else "_" for c in name)
    if not safe:
        raise ValueError(f"非法字段名：{name}")
    return safe[:32]


def compute_indices_from_formulas(B, G, R, RE, N, formulas: dict, eps=1e-6):
    """
    根据公式字典批量计算植被指数
    formulas 示例:
        {"NDVI": "(NIR - Red) / (NIR + Red + eps)"}
    公式中可用变量:
        Blue, Green, Red, RedEdge, NIR, eps, np
    """
    local_vars = {
        "Blue": B,
        "Green": G,
        "Red": R,
        "RedEdge": RE,
        "NIR": N,
        "eps": eps,
        "np": np,
    }

    result = {}
    for name, expr in formulas.items():
        try:
            arr = eval(expr, {"__builtins__": {}}, local_vars)
            arr = np.asarray(arr, dtype=np.float32)
            result[name] = arr
        except Exception as e:
            raise RuntimeError(f"计算植被指数 {name} 失败，公式为: {expr}\n错误信息: {e}")
    return result


def export_txt(txt_path, x, y, z, B, G, R, RE, N, indices_dict,
               export_all=True, delimiter="\t", float_fmt="%.6f"):
    """
    导出 TXT
    indices_dict: {"NDVI": ndvi_array, "OSAVI": osavi_array, ...}
    """
    if export_all:
        mask = np.ones_like(x, dtype=bool)
    else:
        mask = np.isfinite(B) & np.isfinite(G) & np.isfinite(R) & np.isfinite(RE) & np.isfinite(N)
        for arr in indices_dict.values():
            mask &= np.isfinite(arr)

    cols = [x[mask], y[mask], z[mask], B[mask], G[mask], R[mask], RE[mask], N[mask]]
    headers = ["X", "Y", "Z", "Blue", "Green", "Red", "RedEdge", "NIR"]

    for name, arr in indices_dict.items():
        cols.append(arr[mask])
        headers.append(name)

    data = np.column_stack(cols)
    header = delimiter.join(headers)
    fmt = [float_fmt] * data.shape[1]

    np.savetxt(txt_path, data, fmt=fmt, delimiter=delimiter, header=header, comments="")


def clip_points_by_shp(x_m, y_m, shp_path: str, point_epsg: int, chunk_size: int):
    """
    将 shp 重投影到点云EPSG后，判断点是否落在 shp 多边形内。
    返回：mask（bool，长度与x_m一致）
    """
    gdf = gpd.read_file(shp_path)
    if gdf.empty:
        raise RuntimeError("shp 为空，无法裁剪。")

    if gdf.crs is None:
        raise RuntimeError("shp 缺少 CRS（坐标系）。请先给 shp 定义 CRS。")

    # shp -> 点云坐标系
    gdf = gdf.to_crs(f"EPSG:{point_epsg}")

    try:
        geom = gdf.geometry.union_all()
    except Exception:
        geom = gdf.geometry.unary_union

    if geom is None or geom.is_empty:
        raise RuntimeError("shp 几何为空/无效，无法裁剪。")

    minx, miny, maxx, maxy = geom.bounds
    prepared = prep(geom)

    n = len(x_m)
    mask = np.zeros(n, dtype=bool)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        xs = x_m[start:end]
        ys = y_m[start:end]

        in_bbox = (xs >= minx) & (xs <= maxx) & (ys >= miny) & (ys <= maxy)
        if not np.any(in_bbox):
            continue

        idx_block = np.arange(start, end)
        idx_bbox = idx_block[in_bbox]

        x_use = xs[in_bbox]
        y_use = ys[in_bbox]

        if _HAS_SHAPELY_V2:
            pts = shapely.points(x_use, y_use)
            inside = shapely.contains(geom, pts)
            mask[idx_bbox] = np.asarray(inside, dtype=bool)
        else:
            inside = np.fromiter(
                (prepared.contains(Point(xi, yi)) for xi, yi in zip(x_use, y_use)),
                dtype=bool,
                count=len(x_use)
            )
            mask[idx_bbox] = inside

    return mask


def print_raster_info(path, name):
    """
    打印影像基础信息，便于检查投影/范围/分辨率
    """
    with rasterio.open(path) as ds:
        print(f"{name}:")
        print(f"   CRS: {ds.crs}")
        print(f"   尺寸: {ds.width} x {ds.height}")
        print(f"   分辨率: ({ds.transform.a}, {abs(ds.transform.e)})")
        print(f"   Bounds: {ds.bounds}")
        print(f"   Nodata: {ds.nodata}")


def sample_per_point_with_reproject(x_m, y_m,
                                    blue_path, green_path, red_path, re_path, nir_path,
                                    point_epsg: int, chunk_size: int,
                                    veg_index_formulas: dict):
    """
    点云坐标是 point_epsg（米），每个波段使用各自影像的 CRS / transform 独立采样。
    不再要求 5 个波段严格共网格。
    """

    def prepare_band_dataset(path, name):
        ds = rasterio.open(path)
        if ds.crs is None:
            ds.close()
            raise RuntimeError(f"{name} 影像缺少 CRS。")

        info = {
            "name": name,
            "ds": ds,
            "arr": ds.read(1),
            "nodata": ds.nodata,
            "transform": ds.transform,
            "bounds": ds.bounds,
            "height": ds.height,
            "width": ds.width,
            "crs": ds.crs,
            "transformer": Transformer.from_crs(f"EPSG:{point_epsg}", ds.crs, always_xy=True)
        }
        return info

    def sample_one_band(xs, ys, band_info):
        """
        对一个波段独立采样
        返回长度与 xs 相同的一维数组，采不到的位置为 np.nan
        """
        values = np.full(len(xs), np.nan, dtype=np.float32)

        x_img, y_img = band_info["transformer"].transform(xs, ys)
        x_img = np.asarray(x_img)
        y_img = np.asarray(y_img)

        bounds = band_info["bounds"]
        inside = (
            (x_img >= bounds.left) & (x_img <= bounds.right) &
            (y_img >= bounds.bottom) & (y_img <= bounds.top)
        )
        if not np.any(inside):
            return values

        x_use = x_img[inside]
        y_use = y_img[inside]

        rr, cc = rowcol(band_info["transform"], x_use, y_use)
        rr = np.asarray(rr)
        cc = np.asarray(cc)

        h = band_info["height"]
        w = band_info["width"]
        in_rc = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        if not np.any(in_rc):
            return values

        rr2 = rr[in_rc]
        cc2 = cc[in_rc]

        sampled = band_info["arr"][rr2, cc2].astype(np.float32)

        nodata = band_info["nodata"]
        if nodata is not None:
            sampled[sampled == nodata] = np.nan

        idx_inside = np.where(inside)[0]
        idx_valid = idx_inside[in_rc]
        values[idx_valid] = sampled

        return values

    # 打开 5 个波段
    band_B = prepare_band_dataset(blue_path, "Blue")
    band_G = prepare_band_dataset(green_path, "Green")
    band_R = prepare_band_dataset(red_path, "Red")
    band_RE = prepare_band_dataset(re_path, "RedEdge")
    band_N = prepare_band_dataset(nir_path, "NIR")

    try:
        n = len(x_m)

        B  = np.full(n, np.nan, dtype=np.float32)
        G  = np.full(n, np.nan, dtype=np.float32)
        R  = np.full(n, np.nan, dtype=np.float32)
        RE = np.full(n, np.nan, dtype=np.float32)
        N  = np.full(n, np.nan, dtype=np.float32)

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            xs = x_m[start:end]
            ys = y_m[start:end]

            B[start:end]  = sample_one_band(xs, ys, band_B)
            G[start:end]  = sample_one_band(xs, ys, band_G)
            R[start:end]  = sample_one_band(xs, ys, band_R)
            RE[start:end] = sample_one_band(xs, ys, band_RE)
            N[start:end]  = sample_one_band(xs, ys, band_N)

            print(f"   已完成采样: {end:,} / {n:,}")

        indices_all = compute_indices_from_formulas(
            B=B, G=G, R=R, RE=RE, N=N,
            formulas=veg_index_formulas,
            eps=1e-6
        )

        # 返回 Red 的 CRS 仅用于打印显示
        return B, G, R, RE, N, indices_all, band_R["crs"]

    finally:
        band_B["ds"].close()
        band_G["ds"].close()
        band_R["ds"].close()
        band_RE["ds"].close()
        band_N["ds"].close()


# =========================================================
# 3) 主程序
# =========================================================
def main():
    t0 = time.time()

    print("0) 检查影像信息 ...")
    print_raster_info(blue_tif, "Blue")
    print_raster_info(green_tif, "Green")
    print_raster_info(red_tif, "Red")
    print_raster_info(rededge_tif, "RedEdge")
    print_raster_info(nir_tif, "NIR")

    print("\n1) 读取点云 LAS ...")
    las = laspy.read(las_file)

    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)

    print(f"   点数: {len(x):,}")
    print(f"   LAS X范围: {x.min():.3f} ~ {x.max():.3f}")
    print(f"   LAS Y范围: {y.min():.3f} ~ {y.max():.3f}")
    print(f"   假定点云EPSG: {POINT_EPSG}")

    print("1.5) 按 shp 裁剪点云（先裁剪再融合）...")
    mask_shp = clip_points_by_shp(x, y, clip_shp, point_epsg=POINT_EPSG, chunk_size=CHUNK_SIZE)
    print(f"   shp内点数: {mask_shp.sum():,}")
    print(f"   shp外删除点数: {(~mask_shp).sum():,}")

    x = x[mask_shp]
    y = y[mask_shp]
    z = z[mask_shp]
    las_points_shp = las.points[mask_shp].copy()

    print("2) 每个波段独立采样 5 波段 + 植被指数 ...")
    B, G, R, RE, NIR, indices_dict, tif_crs = sample_per_point_with_reproject(
        x, y,
        blue_tif, green_tif, red_tif, rededge_tif, nir_tif,
        point_epsg=POINT_EPSG,
        chunk_size=CHUNK_SIZE,
        veg_index_formulas=VEG_INDEX_FORMULAS
    )

    print(f"   影像参考 CRS: {tif_crs}")
    print(f"   Blue 非NaN比例: {np.isfinite(B).mean() * 100:.2f}%")
    print(f"   Green 非NaN比例: {np.isfinite(G).mean() * 100:.2f}%")
    print(f"   Red 非NaN比例: {np.isfinite(R).mean() * 100:.2f}%")
    print(f"   RedEdge 非NaN比例: {np.isfinite(RE).mean() * 100:.2f}%")
    print(f"   NIR 非NaN比例: {np.isfinite(NIR).mean() * 100:.2f}%")

    print(f"   Blue 有效点数: {np.isfinite(B).sum():,}")
    print(f"   Green 有效点数: {np.isfinite(G).sum():,}")
    print(f"   Red 有效点数: {np.isfinite(R).sum():,}")
    print(f"   RedEdge 有效点数: {np.isfinite(RE).sum():,}")
    print(f"   NIR 有效点数: {np.isfinite(NIR).sum():,}")

    for name, arr in indices_dict.items():
        print(f"   {name} 非NaN比例: {np.isfinite(arr).mean() * 100:.2f}%")

    # 以5个基础波段是否有效作为保留标准
    valid = np.isfinite(B) & np.isfinite(G) & np.isfinite(R) & np.isfinite(RE) & np.isfinite(NIR)

    print(f"   删除无效点数: {(~valid).sum():,}")
    print(f"   保留点数: {valid.sum():,}")

    x = x[valid]
    y = y[valid]
    z = z[valid]
    B = B[valid]
    G = G[valid]
    R = R[valid]
    RE = RE[valid]
    NIR = NIR[valid]

    for name in indices_dict:
        indices_dict[name] = indices_dict[name][valid]

    las_points_valid = las_points_shp[valid].copy()

    print("3) 输出 LAS（原点 + 5波段 + 植被指数）...")
    out = laspy.create(point_format=las.header.point_format, file_version=las.header.version)
    out.header.scales = las.header.scales
    out.header.offsets = las.header.offsets

    out.points = las_points_valid

    out.add_extra_dim(laspy.ExtraBytesParams(name="Blue", type=np.float32))
    out.add_extra_dim(laspy.ExtraBytesParams(name="Green", type=np.float32))
    out.add_extra_dim(laspy.ExtraBytesParams(name="Red", type=np.float32))
    out.add_extra_dim(laspy.ExtraBytesParams(name="RedEdge", type=np.float32))
    out.add_extra_dim(laspy.ExtraBytesParams(name="NIR", type=np.float32))

    las_field_map = {}
    for name in indices_dict.keys():
        field_name = sanitize_las_field_name(name)
        if field_name in ["Blue", "Green", "Red", "RedEdge", "NIR"]:
            raise RuntimeError(f"植被指数名与已有字段冲突：{name}")
        if field_name in las_field_map.values():
            raise RuntimeError(f"植被指数字段名冲突：{name} -> {field_name}")
        las_field_map[name] = field_name
        out.add_extra_dim(laspy.ExtraBytesParams(name=field_name, type=np.float32))

    out.Blue = B.astype(np.float32)
    out.Green = G.astype(np.float32)
    out.Red = R.astype(np.float32)
    out.RedEdge = RE.astype(np.float32)
    out.NIR = NIR.astype(np.float32)

    for name, arr in indices_dict.items():
        setattr(out, las_field_map[name], arr.astype(np.float32))

    out.write(out_las)
    print(f"   输出 LAS: {out_las}")

    print("4) 输出 TXT（XYZ + 5通道 + 植被指数）...")
    export_txt(
        out_txt, x, y, z, B, G, R, RE, NIR, indices_dict,
        export_all=EXPORT_ALL_POINTS_TO_TXT,
        delimiter=TXT_DELIMITER,
        float_fmt=TXT_FLOAT_FMT
    )
    print(f"   输出 TXT: {out_txt}")

    print("5) 指数字段映射（TXT列名 -> LAS字段名）...")
    for k, v in las_field_map.items():
        print(f"   {k} -> {v}")

    print(f"\n完成，总耗时 {(time.time() - t0) / 60:.2f} 分钟")


if __name__ == "__main__":
    main()