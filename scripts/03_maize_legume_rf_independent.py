# -*- coding: utf-8 -*-
import os
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
import laspy

from dataclasses import dataclass, field
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    cohen_kappa_score
)
from sklearn.neighbors import KDTree


# =========================================================
# 参数
# =========================================================
@dataclass
class ClassifyParams:
    # ask：启动时弹窗选择；draw：手动圈选；files：沿用已有 LAS 或边界；
    # full：跳过试验区划分及独立验证，只做全区分类。
    startup_mode: str = "ask"
    # 可填写此前保存的“试验平台边界.json”，files 模式下复用。此时 train_las 填合并标注 LAS。
    platform_boundary_json: str = r""

    # 方式一：已有两份人工标注 LAS，分别填写以下两个路径。
    train_las: str = r""
    test_las: str = r""   # 试验1：氮平台第4区组人工标注点云

    # 使用合并标注 LAS 时，将路径填入 train_las，test_las 留空。
    # 可手动圈选，也可填写两块试验区的面边界。
    train_area_shp: str = r""  # 试验2：磷平台面边界
    test_area_shp: str = r""   # 试验1：氮平台面边界
    # 仅在 LAS 文件没有 CRS 时填写，例如确认文件为 EPSG:32645 后填写 "EPSG:32645"。
    labeled_las_crs: str = ""

    # 在输出目录下按输入标注 LAS 文件名建立子目录。
    out_dir: str = r"outputs/classification"
    validation_excel_name: str = "跨试验分类验证.xlsx"

    # 默认只运行独立验证。若需要重做全区分类，再启用此选项。
    # 启用后，使用两地全部标注点另训模型，输出到单独的“全区分类”目录。
    run_full_prediction: bool = False
    full_map_scheme: str = "HAG"
    pred_las: str = r""  # 全区 LAS，也可用于圈选时的俯视图预览

    # 输出文件名
    out_name_vegetation_only: str = "Vegetation_only_background_removed.las"
    out_name_all: str = "Corn_Legume_Only.las"
    out_name_corn: str = "Corn_only.las"
    out_name_legume: str = "Legume_only.las"
    out_name_corn_filtered: str = "Corn_only_filtered.las"
    out_name_legume_filtered: str = "Legume_only_filtered.las"
    out_excel_name: str = "玉米豆科分类报告_Classification_Report.xlsx"

    # 标注字段
    label_field: str = "Classification"

    # 类别定义
    legume_class: int = 1
    corn_class: int = 2
    target_classes: tuple = (1, 2)

    # =====================================================
    # 分类前：利用植被指数剔除土壤/非植被背景
    # =====================================================
    apply_background_removal: bool = True

    # 植被指数字段
    background_vi_field: str = "OSAVI"

    # manual / otsu
    background_threshold_method: str = "otsu"

    # 手动阈值；这是“分类前背景剔除阈值”，
    # 与前面 CSF+VI 地面参考点优化阈值是两个独立参数
    background_vi_threshold: float = 0.20

    # 对OSAVI通常保留较高值作为植被
    # 支持：<、<=、>、>=
    background_keep_rule: str = ">="

    # Otsu直方图分箱数
    background_otsu_bins: int = 256

    # VI为NaN/Inf时是否作为背景删除
    background_remove_nonfinite: bool = True

    # 两个方案使用相同的人工标注植被点，独立测试评价 RF 的二分类精度。
    # 字段名读取时忽略大小写，多光谱波段优先匹配 LAS 的额外维度。
    # 若 LAS 中红边波段名是 RE，请在此将 RedEdge 改为 RE。
    feature_sets: dict = field(default_factory=lambda: {
        "HAG": ["HAG"],
        "HAG+SF": ["HAG", "Blue", "Green", "Red", "RedEdge", "NIR", "NDVI", "OSAVI"],
    })

    # RF参数
    rf_n_estimators: int = 300
    rf_max_depth: int = 25
    rf_min_samples_leaf: int = 1
    rf_random_state: int = 42
    rf_use_balanced_weight: bool = True

    # ---------- 输出点云滤波参数 ----------
    apply_output_filter: bool = True
    filter_radius: float = 0.15   # 滤波时使用的邻域半径，单位通常是米
    filter_min_neighbors: int = 5 # 最少邻居数阈值（含自身）
    filter_on_corn: bool = True
    filter_on_legume: bool = True

    verbose: bool = True


# =========================================================
# 工具函数
# =========================================================
def log(msg: str, enabled: bool = True):
    if enabled:
        print(msg)


def validate_file(path: str, name: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} 不存在: {path}")


def get_dimension_case_insensitive(las_obj, dim_name: str):
    names = list(las_obj.point_format.dimension_names)
    requested = dim_name.lower()
    return next((name for name in names if name.lower() == requested), None)


def get_feature_dimension(las_obj, field_name):
    # LAS 的标准 red/green/blue 是 RGB 颜色，与融合后的光谱波段可能同名。
    requested = field_name.lower()
    if requested in {"red", "green", "blue"}:
        return next(
            (name for name in las_obj.point_format.extra_dimension_names if name.lower() == requested),
            None,
        )
    return get_dimension_case_insensitive(las_obj, field_name)


def get_label_array(las_obj, label_field: str) -> np.ndarray:
    if label_field.lower() == "classification":
        real_name = get_dimension_case_insensitive(las_obj, "classification")
        if real_name is None:
            raise AttributeError(
                f"未找到标注字段: {label_field}\n"
                f"当前字段有: {list(las_obj.point_format.dimension_names)}"
            )
        return np.asarray(las_obj[real_name], dtype=np.uint8)

    real_name = get_dimension_case_insensitive(las_obj, label_field)
    if real_name is None:
        raise AttributeError(
            f"未找到标注字段: {label_field}\n"
            f"当前字段有: {list(las_obj.point_format.dimension_names)}"
        )

    return np.asarray(las_obj[real_name], dtype=np.uint8)


def get_scaled_xyz(las_obj) -> np.ndarray:
    """
    获取缩放后的真实坐标（单位通常为米）
    优先使用 las_obj.xyz，若不可用则用 X/Y/Z + scale/offset 手动还原
    """
    try:
        xyz = np.asarray(las_obj.xyz, dtype=np.float64)
        if xyz.ndim == 2 and xyz.shape[1] == 3:
            return xyz.astype(np.float32)
    except Exception:
        pass

    x_name = get_dimension_case_insensitive(las_obj, "X")
    y_name = get_dimension_case_insensitive(las_obj, "Y")
    z_name = get_dimension_case_insensitive(las_obj, "Z")

    if x_name is None or y_name is None or z_name is None:
        raise AttributeError(
            f"未找到 X/Y/Z 坐标字段。\n当前字段有: {list(las_obj.point_format.dimension_names)}"
        )

    X_raw = np.asarray(las_obj[x_name], dtype=np.float64)
    Y_raw = np.asarray(las_obj[y_name], dtype=np.float64)
    Z_raw = np.asarray(las_obj[z_name], dtype=np.float64)

    scales = np.asarray(las_obj.header.scales, dtype=np.float64)
    offsets = np.asarray(las_obj.header.offsets, dtype=np.float64)

    x = X_raw * scales[0] + offsets[0]
    y = Y_raw * scales[1] + offsets[1]
    z = Z_raw * scales[2] + offsets[2]

    xyz = np.column_stack([x, y, z]).astype(np.float32)
    return xyz


def get_field_array(las_obj, field_name: str) -> np.ndarray:
    """
    通用读取 LAS 字段，兼容标准字段和额外维度，忽略大小写
    注意：
    - x/y/z 返回真实坐标
    - 其他字段返回原字段值
    """
    field_lower = field_name.lower()

    if field_lower in ["x", "y", "z"]:
        xyz = get_scaled_xyz(las_obj)
        axis_map = {"x": 0, "y": 1, "z": 2}
        return xyz[:, axis_map[field_lower]]

    real_name = get_feature_dimension(las_obj, field_name)
    if real_name is None:
        raise AttributeError(
            f"未找到字段: {field_name}\n"
            f"当前可用字段有: {list(las_obj.point_format.dimension_names)}"
        )

    return np.asarray(las_obj[real_name], dtype=np.float32)



# =========================================================
# 分类前背景剔除
# =========================================================
def apply_threshold_rule(arr, threshold, rule):
    if rule == "<":
        return arr < threshold
    if rule == "<=":
        return arr <= threshold
    if rule == ">":
        return arr > threshold
    if rule == ">=":
        return arr >= threshold

    raise ValueError(
        "background_keep_rule 只支持 <、<=、>、>="
    )


def compute_otsu_threshold(arr, bins=256):
    arr = np.asarray(arr, dtype=np.float64)
    arr = arr[np.isfinite(arr)]

    if len(arr) == 0:
        raise ValueError(
            "Otsu失败：植被指数没有有效值。"
        )

    if np.min(arr) == np.max(arr):
        return float(arr[0])

    hist, edges = np.histogram(
        arr,
        bins=int(bins)
    )

    hist = hist.astype(np.float64)

    prob = hist / max(hist.sum(), 1.0)
    omega = np.cumsum(prob)

    centers = (
        edges[:-1] +
        edges[1:]
    ) / 2.0

    mu = np.cumsum(
        prob * centers
    )

    mu_total = mu[-1]

    sigma_between = (
        (mu_total * omega - mu) ** 2
        /
        (
            omega * (1.0 - omega)
            +
            1e-12
        )
    )

    return float(
        centers[
            int(
                np.argmax(
                    sigma_between
                )
            )
        ]
    )


def remove_background_by_vi(
    las_obj,
    vi_field="OSAVI",
    threshold_method="manual",
    manual_threshold=0.20,
    keep_rule=">=",
    otsu_bins=256,
    remove_nonfinite=True
):
    """
    分类前利用植被指数剔除土壤/非植被背景。

    返回：
    vegetation_las
    vegetation_mask
    threshold_used
    stats
    """
    vi = get_field_array(
        las_obj,
        vi_field
    ).astype(np.float64)

    finite = np.isfinite(vi)

    if finite.sum() == 0:
        raise ValueError(
            f"{vi_field} 没有有效值，无法进行背景剔除。"
        )

    method = threshold_method.strip().lower()

    if method == "manual":
        threshold = float(
            manual_threshold
        )

    elif method == "otsu":
        threshold = compute_otsu_threshold(
            vi[finite],
            bins=otsu_bins
        )

    else:
        raise ValueError(
            "background_threshold_method 只支持 manual / otsu"
        )

    vegetation_mask = np.zeros(
        len(las_obj.points),
        dtype=bool
    )

    vegetation_mask[finite] = apply_threshold_rule(
        vi[finite],
        threshold,
        keep_rule
    )

    if not remove_nonfinite:
        vegetation_mask[~finite] = True

    n_total = int(
        len(las_obj.points)
    )

    n_vegetation = int(
        vegetation_mask.sum()
    )

    n_removed = (
        n_total -
        n_vegetation
    )

    vegetation_las = laspy.LasData(
        las_obj.header.copy()
    )

    vegetation_las.points = (
        las_obj.points[
            vegetation_mask
        ].copy()
    )

    stats = {
        "VI_field": vi_field,
        "Threshold_method": method,
        "Threshold": float(threshold),
        "Keep_rule": keep_rule,
        "Total_points": n_total,
        "Vegetation_points": n_vegetation,
        "Background_removed_points": int(n_removed),
        "Vegetation_ratio_percent": (
            n_vegetation /
            max(1, n_total)
            * 100.0
        ),
        "Background_removed_ratio_percent": (
            n_removed /
            max(1, n_total)
            * 100.0
        ),
        "Nonfinite_VI_points": int(
            (~finite).sum()
        )
    }

    return (
        vegetation_las,
        vegetation_mask,
        threshold,
        stats
    )


def check_feature_fields(las_obj, feature_fields, file_tag):
    missing = [
        name for name in feature_fields
        if get_feature_dimension(las_obj, name) is None
    ]
    if missing:
        raise ValueError(
            f"{file_tag}缺少特征字段：{missing}\n"
            f"额外维度：{list(las_obj.point_format.extra_dimension_names)}。"
            "请按实际字段名填写 feature_sets。标准 RGB 颜色字段不作为多光谱波段读取。"
        )


def build_feature_matrix(las_obj, feature_fields) -> np.ndarray:
    """
    按 feature_fields 批量构建特征矩阵
    """
    n_points = len(las_obj.points)
    feature_list = []

    for field_name in feature_fields:
        arr = get_field_array(las_obj, field_name)

        if len(arr) != n_points:
            raise ValueError(f"字段 {field_name} 长度与点数不一致。")

        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        feature_list.append(arr.astype(np.float32))

    X = np.column_stack(feature_list).astype(np.float32)
    return X


def save_subset_las(source_las, mask, save_path):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        print(f">> [WARN] 子集为空，未导出 / Empty subset, not exported: {save_path}")
        return False

    out = laspy.LasData(source_las.header.copy())
    out.points = source_las.points[idx].copy()
    out.write(save_path)
    return True


def save_subset_las_by_indices(source_las, indices, save_path):
    if len(indices) == 0:
        print(f">> [WARN] 子集为空，未导出 / Empty subset, not exported: {save_path}")
        return False

    out = laspy.LasData(source_las.header.copy())
    out.points = source_las.points[indices].copy()
    out.write(save_path)
    return True


def get_class_display_name(class_id, legume_class=1, corn_class=2):
    if class_id == legume_class:
        return "Legume 豆科"
    elif class_id == corn_class:
        return "Corn 玉米"
    else:
        return f"Class {class_id} 类别{class_id}"


def evaluate_metrics_full(y_true, y_pred, legume_class=1, corn_class=2):
    """
    计算：
    1. OA
    2. Kappa
    3. 每个类别的 Precision / Recall / F1
    4. Macro / Weighted 平均
    5. 混淆矩阵
    """
    oa = accuracy_score(y_true, y_pred) * 100.0
    kappa = cohen_kappa_score(y_true, y_pred)

    label_order = sorted(np.unique(np.concatenate([y_true, y_pred])).astype(int))
    cm = confusion_matrix(y_true, y_pred, labels=label_order)

    per_class_metrics = []
    for c in label_order:
        class_name = get_class_display_name(c, legume_class, corn_class)

        precision_c = precision_score(y_true, y_pred, labels=[c], average='macro', zero_division=0) * 100.0
        recall_c = recall_score(y_true, y_pred, labels=[c], average='macro', zero_division=0) * 100.0
        f1_c = f1_score(y_true, y_pred, labels=[c], average='macro', zero_division=0)

        per_class_metrics.append({
            "Class ID 类别编码": int(c),
            "Class Name 类别名称": class_name,
            "Precision (%) 精确率(%)": precision_c,
            "Recall (%) 召回率(%)": recall_c,
            "F1 Score F1值": f1_c
        })

    macro_precision = precision_score(y_true, y_pred, average='macro', zero_division=0) * 100.0
    macro_recall = recall_score(y_true, y_pred, average='macro', zero_division=0) * 100.0
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

    weighted_precision = precision_score(y_true, y_pred, average='weighted', zero_division=0) * 100.0
    weighted_recall = recall_score(y_true, y_pred, average='weighted', zero_division=0) * 100.0
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    return {
        "oa": oa,
        "kappa": kappa,
        "per_class_metrics": per_class_metrics,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "cm": cm,
        "label_order": label_order
    }


def radius_outlier_filter_mask(xyz, radius=0.10, min_neighbors=4):
    """
    半径邻域离群点滤波
    返回保留点掩膜：True=保留，False=删除
    min_neighbors 含自身
    """
    n = len(xyz)
    if n == 0:
        return np.array([], dtype=bool)

    if n < min_neighbors:
        return np.ones(n, dtype=bool)

    tree = KDTree(xyz)
    ind_list = tree.query_radius(xyz, r=radius, count_only=False)
    keep_mask = np.array([len(ids) >= min_neighbors for ids in ind_list], dtype=bool)
    return keep_mask


def filter_las_points_by_radius(source_las, radius=0.10, min_neighbors=4):
    """
    对点云做半径邻域滤波，删除离散点
    使用真实坐标（缩放后的 xyz）
    """
    xyz = get_scaled_xyz(source_las)

    keep_mask = radius_outlier_filter_mask(
        xyz=xyz,
        radius=radius,
        min_neighbors=min_neighbors
    )
    kept_idx = np.where(keep_mask)[0]
    return keep_mask, kept_idx


def make_classifier(p):
    return RandomForestClassifier(
        n_estimators=p.rf_n_estimators,
        max_depth=p.rf_max_depth,
        min_samples_leaf=p.rf_min_samples_leaf,
        n_jobs=-1,
        random_state=p.rf_random_state,
        class_weight="balanced_subsample" if p.rf_use_balanced_weight else None,
    )


def read_area(path, las_crs):
    import geopandas as gpd

    areas = gpd.read_file(path)
    if areas.crs is None:
        raise ValueError(f"试验区边界缺少坐标系：{path}")
    if areas.empty or not areas.geometry.geom_type.isin(["Polygon", "MultiPolygon"]).all():
        raise ValueError(f"试验区边界须包含有效的面要素：{path}")
    if not areas.geometry.is_valid.all() or areas.geometry.is_empty.any():
        raise ValueError(f"试验区边界含有无效或空的面：{path}")
    return areas.to_crs(las_crs).dissolve().geometry.iloc[0]


def split_labeled_las(p, labeled):
    las_crs = labeled.header.parse_crs() or p.labeled_las_crs
    if not las_crs:
        raise ValueError("标注 LAS 缺少坐标系，请核实后填写 labeled_las_crs。")

    validate_file(p.train_area_shp, "磷平台边界")
    validate_file(p.test_area_shp, "氮平台边界")
    train_area = read_area(p.train_area_shp, las_crs)
    test_area = read_area(p.test_area_shp, las_crs)
    return split_by_areas(labeled, train_area, test_area)


def split_by_areas(labeled, train_area, test_area):
    from shapely import intersects_xy

    if any(area.is_empty or not area.is_valid or area.area <= 0 for area in (train_area, test_area)):
        raise ValueError("试验区边界应为闭合、无自交且有面积的多边形。")
    if train_area.intersection(test_area).area > 0:
        raise ValueError("两块试验区的边界有重叠，请在中间留出田间过道。")

    x = np.asarray(labeled.x, dtype=np.float64)
    y = np.asarray(labeled.y, dtype=np.float64)
    train_mask = intersects_xy(train_area, x, y)
    test_mask = intersects_xy(test_area, x, y)
    if np.any(train_mask & test_mask):
        raise ValueError("有标注点同时落在两个边界内，请检查试验区边界。")

    las_train = laspy.LasData(labeled.header.copy(), labeled.points[train_mask].copy())
    las_test = laspy.LasData(labeled.header.copy(), labeled.points[test_mask].copy())
    print(f">> 裁切后：磷平台 {len(las_train.points):,} 点，氮平台 {len(las_test.points):,} 点。")
    print(f">> 两块边界之外的点：{np.count_nonzero(~(train_mask | test_mask)):,}。")
    return las_train, las_test


def crop_from_saved_boundaries(p):
    from shapely.geometry import Polygon

    labeled = laspy.read(p.train_las)
    data = json.loads(Path(p.platform_boundary_json).read_text(encoding="utf-8"))
    las_crs = labeled.header.parse_crs() or p.labeled_las_crs
    if data["crs_wkt"] and las_crs:
        from pyproj import CRS

        if CRS.from_user_input(las_crs) != CRS.from_user_input(data["crs_wkt"]):
            raise ValueError("当前 LAS 与已保存边界的坐标系不同，请重新圈选或先统一坐标系。")
    elif data["crs_wkt"] or las_crs:
        print(">> 请确认当前 LAS 与保存边界时使用相同的坐标系和坐标单位。")
    return split_by_areas(labeled, Polygon(data["phosphorus"]), Polygon(data["nitrogen"]))


def load_labeled_datasets(p):
    validate_file(p.train_las, "磷平台人工标注 LAS 或合并人工标注 LAS")
    if p.platform_boundary_json:
        if p.train_area_shp or p.test_area_shp or p.test_las:
            raise ValueError("复用边界 JSON 时，请将 test_las 和两个 SHP 路径留空。")
        return crop_from_saved_boundaries(p)
    if p.train_area_shp or p.test_area_shp:
        if not (p.train_area_shp and p.test_area_shp) or p.test_las:
            raise ValueError("按 SHP 切分时，须填写两块边界路径并将 test_las 留空。")
        return split_labeled_las(p, laspy.read(p.train_las))

    validate_file(p.test_las, "氮平台人工标注 LAS")
    if os.path.samefile(p.train_las, p.test_las):
        raise ValueError("训练与测试指向同一份 LAS，请按试验区分开标注点。")
    return laspy.read(p.train_las), laspy.read(p.test_las)


def get_labeled_samples(las_obj, p, file_tag):
    labels = get_label_array(las_obj, p.label_field)
    class_mask = np.isin(labels, p.target_classes)
    selected_labels = labels[class_mask]
    classes, counts = np.unique(selected_labels, return_counts=True)
    if set(classes.tolist()) != set(p.target_classes):
        raise ValueError(f"{file_tag}须含两类人工标注点。当前类别：{classes.tolist()}。")
    print(f">> {file_tag}：{dict(zip(classes.tolist(), counts.tolist()))}；"
          f"忽略非目标类别点 {len(labels) - len(selected_labels):,} 个。")
    return class_mask, selected_labels


def choose_startup_mode(root):
    import tkinter as tk
    from tkinter import ttk

    root.title("玉米–豆科随机森林分类")
    box = ttk.Frame(root, padding=20)
    box.pack(fill="both", expand=True)
    ttk.Label(box, text="选择本次运行方式").pack(anchor="w", pady=(0, 12))
    mode = tk.StringVar(value="")
    for value, title in [
        ("draw", "手动圈选两平台，做独立验证"),
        ("files", "使用已有训练/测试 LAS 或边界"),
        ("full", "不划分平台，只做全区分类"),
    ]:
        ttk.Button(box, text=title, command=lambda item=value: mode.set(item)).pack(
            fill="x", pady=4
        )
    root.protocol("WM_DELETE_WINDOW", lambda: mode.set("cancel"))
    root.deiconify()
    root.wait_variable(mode)
    root.withdraw()
    return mode.get()


def ask_for_las(root, title):
    from tkinter import filedialog

    return filedialog.askopenfilename(
        parent=root, title=title, filetypes=[("LAS / LAZ", ("*.las", "*.laz")), ("所有文件", "*.*")]
    )


def choose_existing_partition(root, p):
    from tkinter import filedialog

    path = filedialog.askopenfilename(
        parent=root,
        title="选择氮平台标注 LAS、已保存的边界 JSON 或磷平台边界 SHP",
        filetypes=[
            ("标注文件或边界", ("*.las", "*.laz", "*.json", "*.shp")),
            ("所有文件", "*.*"),
        ],
    )
    if not path:
        return False
    suffix = Path(path).suffix.lower()
    if suffix == ".json":
        p.platform_boundary_json = path
    elif suffix == ".shp":
        p.train_area_shp = path
        p.test_area_shp = filedialog.askopenfilename(
            parent=root, title="选择氮平台边界 SHP", filetypes=[("SHP", "*.shp")]
        )
        return bool(p.test_area_shp)
    elif suffix in {".las", ".laz"}:
        p.test_las = path
    else:
        raise ValueError("请选择 LAS、LAZ、JSON 或 SHP 文件。")
    return True


def draw_platform_boundaries(root, p, labeled):
    import tkinter as tk
    from tkinter import messagebox, ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.figure import Figure
    from shapely.geometry import Polygon

    preview = laspy.read(p.pred_las) if p.pred_las else labeled
    if len(preview.points) == 0:
        raise ValueError("预览点云为空，请检查 LAS。")
    preview_crs = preview.header.parse_crs()
    labeled_crs = labeled.header.parse_crs() or p.labeled_las_crs
    if preview_crs and labeled_crs and not preview_crs.equals(labeled_crs):
        raise ValueError("预览 LAS 与人工标注 LAS 的坐标系不同，请使用相同坐标系的文件。")
    if p.pred_las:
        source = "全区 LAS"
    else:
        source = "人工标注 LAS"

    # 抽样仅用于预览。边界在原始 XY 坐标下记录，并作用于全部标注点。
    count = len(preview.points)
    if count > 100_000:
        indices = np.sort(np.random.default_rng(42).choice(count, 100_000, replace=False))
        xy_points = preview.points[indices]
    else:
        xy_points = preview.points
    xy = np.column_stack([xy_points.x, xy_points.y])
    origin = xy.min(axis=0)
    local_xy = xy - origin
    figure = Figure(figsize=(9.5, 6.0), dpi=100, layout="constrained")
    ax = figure.add_subplot()
    ax.scatter(local_xy[:, 0], local_xy[:, 1], s=1.2, c="#506775", alpha=0.52, linewidths=0)
    if p.pred_las:
        point_labels = get_label_array(labeled, p.label_field)
        labeled_idx = np.flatnonzero(np.isin(point_labels, p.target_classes))
        step = max(1, (len(labeled_idx) + 29_999) // 30_000)
        selected = labeled_idx[::step]
        ax.scatter(
            np.asarray(labeled.x[selected]) - origin[0],
            np.asarray(labeled.y[selected]) - origin[1],
            s=3, c="#35836f", alpha=0.56, linewidths=0,
        )
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.ticklabel_format(useOffset=False)
    ax.grid(alpha=0.17)

    window = tk.Toplevel(root)
    window.title("手动圈选试验平台")
    window.geometry("1100x760")
    window.minsize(700, 520)
    status = tk.StringVar(master=window)
    ttk.Label(window, textvariable=status, padding=(16, 10)).pack(fill="x")

    results = []
    areas = []
    vertices = []
    colors = ("#2864b3", "#d96530")
    names = ("磷平台（试验2，训练）", "氮平台（试验1，测试）")
    outline, = ax.plot([], [], color=colors[0], marker="o", markersize=4, linewidth=1.8)
    controls = ttk.Frame(window, padding=(12, 8))
    controls.pack(side="bottom", fill="x")
    canvas = FigureCanvasTkAgg(figure, master=window)
    toolbar = NavigationToolbar2Tk(canvas, window, pack_toolbar=False)
    toolbar.pack(side="bottom", fill="x")
    canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

    def update_outline():
        status.set(
            f"预览来源：{source}。请圈选{names[len(areas)]}。"
            f"沿边界点击，完成后确认本区。已选 {len(vertices)} 个顶点。"
        )
        outline.set_color(colors[len(areas)])
        outline.set_data(*zip(*vertices) if vertices else ([], []))
        canvas.draw_idle()

    def add_vertex(event):
        if event.inaxes is ax and event.button == 1 and not toolbar.mode:
            vertices.append((event.xdata, event.ydata))
            update_outline()

    def undo():
        if vertices:
            vertices.pop()
            update_outline()

    def reset():
        vertices.clear()
        while areas:
            areas.pop()
            ax.patches[-1].remove()
        update_outline()

    def confirm():
        from matplotlib.patches import Polygon as PlotPolygon

        if len(vertices) < 3:
            messagebox.showwarning("顶点不足", "至少点击三个顶点。", parent=window)
            return
        polygon = Polygon(np.asarray(vertices, dtype=np.float64) + origin)
        if polygon.is_empty or not polygon.is_valid or polygon.area <= 0:
            messagebox.showwarning("边界无效", "请沿边界顺序圈选，边界线不能自交。", parent=window)
            return
        if areas:
            try:
                las_train, las_test = split_by_areas(labeled, areas[0], polygon)
                get_labeled_samples(las_train, p, names[0])
                get_labeled_samples(las_test, p, names[1])
            except ValueError as exc:
                messagebox.showwarning("请调整圈选范围", str(exc), parent=window)
                return
            results.extend([las_train, las_test, areas[0], polygon])
            window.destroy()
            return
        ax.add_patch(PlotPolygon(vertices, closed=True, facecolor=colors[0],
                                 edgecolor=colors[0], alpha=0.26, linewidth=1.8))
        areas.append(polygon)
        vertices.clear()
        update_outline()

    ttk.Button(controls, text="撤销上一点", command=undo).pack(side="left", padx=4)
    ttk.Button(controls, text="重新圈选", command=reset).pack(side="left", padx=4)
    ttk.Button(controls, text="确认本区", command=confirm).pack(side="right", padx=4)
    ttk.Button(controls, text="取消", command=window.destroy).pack(side="right", padx=4)
    canvas.mpl_connect("button_press_event", add_vertex)
    update_outline()
    window.wait_window()
    return results


def save_platform_boundaries(path, p, labeled, train_area, test_area):
    las_crs = labeled.header.parse_crs() or p.labeled_las_crs
    data = {
        "source_las": str(p.train_las),
        "crs_wkt": las_crs.to_wkt() if hasattr(las_crs, "to_wkt") else str(las_crs or ""),
        "phosphorus": list(train_area.exterior.coords),
        "nitrogen": list(test_area.exterior.coords),
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_independent_validation(p, las_train, las_test, samples, out_dir, boundary_path=""):
    train_mask, y_train, test_mask, y_test = samples
    metric_rows = []
    confusion_rows = []
    importance_rows = []
    for scheme, fields in p.feature_sets.items():
        log(f">> {scheme}：磷平台训练，氮平台测试", p.verbose)
        X_train = build_feature_matrix(las_train, fields)[train_mask]
        X_test = build_feature_matrix(las_test, fields)[test_mask]

        model = make_classifier(p)
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        metrics = evaluate_metrics_full(y_test, prediction, p.legume_class, p.corn_class)
        print(f">> {scheme} 试验1测试 OA：{metrics['oa']:.2f}%；宏平均 F1：{metrics['macro_f1']:.4f}")

        info = {"输入点云": Path(p.train_las).name, "方案": scheme}
        for label, value in [
            ("总体精度 OA (%)", metrics["oa"]),
            ("Kappa", metrics["kappa"]),
            ("宏平均 Precision (%)", metrics["macro_precision"]),
            ("宏平均 Recall (%)", metrics["macro_recall"]),
            ("宏平均 F1 (0–1)", metrics["macro_f1"]),
            ("加权 Precision (%)", metrics["weighted_precision"]),
            ("加权 Recall (%)", metrics["weighted_recall"]),
            ("加权 F1 (0–1)", metrics["weighted_f1"]),
        ]:
            metric_rows.append({**info, "类别": "总体", "指标": label, "数值": value})
        for row in metrics["per_class_metrics"]:
            name = row["Class Name 类别名称"]
            for metric_name, key in [
                ("Precision (%)", "Precision (%) 精确率(%)"),
                ("Recall (%)", "Recall (%) 召回率(%)"),
                ("F1 (0–1)", "F1 Score F1值"),
            ]:
                metric_rows.append({**info, "类别": name, "指标": metric_name, "数值": row[key]})

        for i, actual_class in enumerate(metrics["label_order"]):
            for j, predicted_class in enumerate(metrics["label_order"]):
                confusion_rows.append({
                    **info, "真实类别编码": actual_class, "预测类别编码": predicted_class,
                    "点数": int(metrics["cm"][i, j]),
                })
        for name, importance in zip(fields, model.feature_importances_):
            importance_rows.append({**info, "特征": name, "重要性": importance})

    source_rows = []
    for role, platform, path, boundary, labels in [
        ("训练", "试验2（磷平台）", p.train_las, p.train_area_shp, y_train),
        ("测试", "试验1（氮平台）", p.test_las or p.train_las, p.test_area_shp, y_test),
    ]:
        source_rows.append({
            "用途": role, "试验区": platform, "标注LAS": str(path),
            "边界SHP": str(boundary), "边界JSON": str(boundary_path), "总点数": len(labels),
            "豆科点数": int(np.count_nonzero(labels == p.legume_class)),
            "玉米点数": int(np.count_nonzero(labels == p.corn_class)),
        })

    report_path = out_dir / p.validation_excel_name
    with pd.ExcelWriter(report_path, engine="openpyxl") as writer:
        pd.DataFrame(metric_rows).to_excel(writer, sheet_name="独立验证精度", index=False)
        pd.DataFrame(confusion_rows).to_excel(writer, sheet_name="混淆矩阵", index=False)
        pd.DataFrame(importance_rows).to_excel(writer, sheet_name="试验2模型特征重要性", index=False)
        pd.DataFrame(source_rows).to_excel(writer, sheet_name="训练与测试样本", index=False)
    print(f">> 独立验证报告：{report_path}")


def run_full_area_prediction(p, labeled_inputs, out_dir):
    t0 = time.time()
    feature_fields = p.feature_sets[p.full_map_scheme]
    validate_file(p.pred_las, "全区待分类 LAS")
    las_pred_full = laspy.read(p.pred_las)
    check_feature_fields(las_pred_full, feature_fields, "全区待分类 LAS")
    out_dir.mkdir(parents=True, exist_ok=True)

    # =====================================================
    # Step 0：分类前利用植被指数剔除土壤/非植被背景
    # =====================================================
    if p.apply_background_removal:

        print("\n========== 分类前植被指数背景剔除 ==========")

        (
            las_pred,
            _,
            background_threshold_used,
            background_stats
        ) = remove_background_by_vi(
            las_obj=las_pred_full,
            vi_field=p.background_vi_field,
            threshold_method=p.background_threshold_method,
            manual_threshold=p.background_vi_threshold,
            keep_rule=p.background_keep_rule,
            otsu_bins=p.background_otsu_bins,
            remove_nonfinite=p.background_remove_nonfinite
        )

        print(
            f">> VI: {p.background_vi_field}"
        )

        print(
            f">> Threshold method: "
            f"{p.background_threshold_method}"
        )

        print(
            f">> Threshold used: "
            f"{background_threshold_used:.6f}"
        )

        print(
            f">> Keep rule: "
            f"{p.background_vi_field} "
            f"{p.background_keep_rule} "
            f"{background_threshold_used:.6f}"
        )

        print(
            f">> Total points: "
            f"{background_stats['Total_points']:,}"
        )

        print(
            f">> Vegetation points: "
            f"{background_stats['Vegetation_points']:,} "
            f"({background_stats['Vegetation_ratio_percent']:.2f}%)"
        )

        print(
            f">> Background removed: "
            f"{background_stats['Background_removed_points']:,} "
            f"({background_stats['Background_removed_ratio_percent']:.2f}%)"
        )

    else:

        las_pred = las_pred_full

        background_threshold_used = np.nan

        background_stats = {
            "VI_field": p.background_vi_field,
            "Threshold_method": "disabled",
            "Threshold": np.nan,
            "Keep_rule": p.background_keep_rule,
            "Total_points": int(
                len(las_pred_full.points)
            ),
            "Vegetation_points": int(
                len(las_pred_full.points)
            ),
            "Background_removed_points": 0,
            "Vegetation_ratio_percent": 100.0,
            "Background_removed_ratio_percent": 0.0,
            "Nonfinite_VI_points": 0
        }

    if len(las_pred.points) == 0:
        raise ValueError(
            "背景剔除后没有剩余植被点。"
            "请检查VI阈值和保留规则。"
        )

    # -----------------------------------------------------
    # 导出“只剔除背景、尚未分类”的点云
    # -----------------------------------------------------
    vegetation_only_path = os.path.join(
        out_dir,
        p.out_name_vegetation_only
    )

    las_pred.write(
        vegetation_only_path
    )

    print(
        f">> [INFO] 已保存只剔除背景的点云: "
        f"{vegetation_only_path}"
    )

    print(">> [INFO] 背景剔除后预测点云字段 / Vegetation-only LAS dimensions:")
    print(list(las_pred.point_format.dimension_names))

    print(">> 用传入的全部目标类别人工标注点训练全区制图模型。")
    X_all = np.concatenate([
        build_feature_matrix(las, feature_fields)[mask] for las, mask, _ in labeled_inputs
    ])
    y_all = np.concatenate([labels for _, _, labels in labeled_inputs])
    clf_final = make_classifier(p)
    clf_final.fit(X_all, y_all)

    print(">> [INFO] 特征重要性 / Feature Importance:")
    for name, imp in zip(feature_fields, clf_final.feature_importances_):
        print(f"   {name:<20}: {imp:.4f}")

    log(">> 对全区植被点进行玉米/豆科分类 / Predicting Corn and Legume classes...", p.verbose)
    X_pred = build_feature_matrix(las_pred, feature_fields)
    y_pred = clf_final.predict(X_pred).astype(np.uint8)

    pred_unique, pred_counts = np.unique(y_pred, return_counts=True)
    print(">> [INFO] 预测类别统计 / Prediction class counts:")
    for c, ct in zip(pred_unique, pred_counts):
        print(f"   {get_class_display_name(int(c), p.legume_class, p.corn_class)}: {int(ct)} 个点")

    out_all = laspy.LasData(las_pred.header.copy())
    out_all.points = las_pred.points.copy()
    out_all.classification = y_pred

    save_path_all = os.path.join(out_dir, p.out_name_all)
    out_all.write(save_path_all)

    corn_mask = (y_pred == p.corn_class)
    legume_mask = (y_pred == p.legume_class)

    save_path_corn = os.path.join(out_dir, p.out_name_corn)
    save_path_legume = os.path.join(out_dir, p.out_name_legume)

    save_subset_las(out_all, corn_mask, save_path_corn)
    save_subset_las(out_all, legume_mask, save_path_legume)

    # ---------- 输出点云滤波 ----------
    log(">> 对全区输出点云进行离散点滤波 / Radius outlier filtering on output LAS...", p.verbose)

    save_path_corn_filtered = os.path.join(out_dir, p.out_name_corn_filtered)
    save_path_legume_filtered = os.path.join(out_dir, p.out_name_legume_filtered)

    corn_before = int(np.sum(corn_mask))
    legume_before = int(np.sum(legume_mask))

    corn_after = corn_before
    legume_after = legume_before

    # 玉米滤波
    if p.apply_output_filter and p.filter_on_corn and corn_before > 0:
        corn_idx = np.where(corn_mask)[0]
        corn_las = laspy.LasData(out_all.header.copy())
        corn_las.points = out_all.points[corn_idx].copy()

        _, corn_keep_idx = filter_las_points_by_radius(
            corn_las,
            radius=p.filter_radius,
            min_neighbors=p.filter_min_neighbors
        )
        corn_after = len(corn_keep_idx)

        print(f">> [INFO] Corn 玉米滤波前: {corn_before}, 滤波后: {corn_after}, 删除: {corn_before - corn_after}")

        if corn_after > 0:
            save_subset_las_by_indices(corn_las, corn_keep_idx, save_path_corn_filtered)
        else:
            print(">> [WARN] 玉米滤波后为空，已回退保存未滤波结果 / Corn became empty after filtering, fallback to unfiltered result.")
            corn_after = corn_before
            save_subset_las(out_all, corn_mask, save_path_corn_filtered)
    else:
        if corn_before > 0:
            save_subset_las(out_all, corn_mask, save_path_corn_filtered)

    # 豆科滤波
    if p.apply_output_filter and p.filter_on_legume and legume_before > 0:
        legume_idx = np.where(legume_mask)[0]
        legume_las = laspy.LasData(out_all.header.copy())
        legume_las.points = out_all.points[legume_idx].copy()

        _, legume_keep_idx = filter_las_points_by_radius(
            legume_las,
            radius=p.filter_radius,
            min_neighbors=p.filter_min_neighbors
        )
        legume_after = len(legume_keep_idx)

        print(f">> [INFO] Legume 豆科滤波前: {legume_before}, 滤波后: {legume_after}, 删除: {legume_before - legume_after}")

        if legume_after > 0:
            save_subset_las_by_indices(legume_las, legume_keep_idx, save_path_legume_filtered)
        else:
            print(">> [WARN] 豆科滤波后为空，已回退保存未滤波结果 / Legume became empty after filtering, fallback to unfiltered result.")
            legume_after = legume_before
            save_subset_las(out_all, legume_mask, save_path_legume_filtered)
    else:
        if legume_before > 0:
            save_subset_las(out_all, legume_mask, save_path_legume_filtered)

    feature_importance_df = pd.DataFrame({
        "Feature Name 特征名称": feature_fields,
        "Importance 重要性": clf_final.feature_importances_
    }).sort_values(by="Importance 重要性", ascending=False)

    # =========================
    # Excel表 3：预测统计
    # =========================
    pred_counts_rows = []
    for c, ct in zip(pred_unique.astype(int), pred_counts.astype(int)):
        pred_counts_rows.append([
            c,
            get_class_display_name(c, p.legume_class, p.corn_class),
            ct
        ])

    pred_counts_df = pd.DataFrame(
        pred_counts_rows,
        columns=["Class ID 类别编码", "Class Name 类别名称", "Point Count 点数"]
    )

    # =========================
    # Excel表 5：滤波统计
    # =========================
    filter_stats_rows = [
        [
            p.corn_class,
            get_class_display_name(p.corn_class, p.legume_class, p.corn_class),
            corn_before,
            corn_after,
            corn_before - corn_after,
            p.filter_radius,
            p.filter_min_neighbors
        ],
        [
            p.legume_class,
            get_class_display_name(p.legume_class, p.legume_class, p.corn_class),
            legume_before,
            legume_after,
            legume_before - legume_after,
            p.filter_radius,
            p.filter_min_neighbors
        ]
    ]

    filter_stats_df = pd.DataFrame(
        filter_stats_rows,
        columns=[
            "Class ID 类别编码",
            "Class Name 类别名称",
            "Point Count Before Filter 滤波前点数",
            "Point Count After Filter 滤波后点数",
            "Removed Point Count 删除点数",
            "Filter Radius 滤波半径",
            "Min Neighbors 最少邻居数"
        ]
    )

    # =========================
    # Excel表 6：分类前背景剔除统计
    # =========================
    background_stats_df = pd.DataFrame([
        {
            "Vegetation Index 植被指数": background_stats["VI_field"],
            "Threshold Method 阈值方法": background_stats["Threshold_method"],
            "Threshold Used 实际阈值": background_stats["Threshold"],
            "Keep Rule 保留规则": background_stats["Keep_rule"],
            "Total Points 原始总点数": background_stats["Total_points"],
            "Vegetation Points 保留植被点数": background_stats["Vegetation_points"],
            "Background Removed Points 剔除背景点数": background_stats["Background_removed_points"],
            "Vegetation Ratio (%) 植被点比例": background_stats["Vegetation_ratio_percent"],
            "Background Removed Ratio (%) 背景剔除比例": background_stats["Background_removed_ratio_percent"],
            "Nonfinite VI Points 无效指数点数": background_stats["Nonfinite_VI_points"]
        }
    ])

    excel_save_path = os.path.join(out_dir, p.out_excel_name)
    with pd.ExcelWriter(excel_save_path, engine="openpyxl") as writer:
        feature_importance_df.to_excel(writer, sheet_name="Feature Importance 特征重要性", index=False)
        pred_counts_df.to_excel(writer, sheet_name="Prediction Counts 预测统计", index=False)
        filter_stats_df.to_excel(writer, sheet_name="Filter Stats 滤波统计", index=False)
        background_stats_df.to_excel(writer, sheet_name="Background Removal 背景剔除", index=False)

    print(f"\n✅ 玉米/豆科分类完成！耗时: {(time.time() - t0)/60:.2f} 分钟")
    print(f"   Vegetation-only LAS 仅剔除背景: {vegetation_only_path}")
    print(f"   All result LAS 总分类结果: {save_path_all}")
    print(f"   Corn LAS 玉米点云: {save_path_corn}")
    print(f"   Legume LAS 豆科点云: {save_path_legume}")
    print(f"   Filtered Corn LAS 滤波后玉米: {save_path_corn_filtered}")
    print(f"   Filtered Legume LAS 滤波后豆科: {save_path_legume_filtered}")
    print(f"   Excel report 分类报告: {excel_save_path}")


def create_run_directory(p):
    output_root = Path(p.out_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    name = Path(p.train_las).stem
    folder = output_root / name
    copy_number = 1
    while True:
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            copy_number += 1
            folder = output_root / f"{name}_{copy_number}"


def run_crop_classification(p: ClassifyParams, mode="files", root=None):
    if mode == "full" or p.run_full_prediction:
        if p.full_map_scheme not in p.feature_sets:
            raise ValueError(f"全区制图方案须为：{list(p.feature_sets)}。")

    if mode == "full":
        inputs = []
        validate_file(p.train_las, "人工标注 LAS")
        paths = [p.train_las]
        if p.test_las:
            validate_file(p.test_las, "第二份人工标注 LAS")
            if os.path.samefile(p.train_las, p.test_las):
                raise ValueError("请仅填写一次同一份人工标注 LAS。")
            paths.append(p.test_las)
        for path in paths:
            las = laspy.read(path)
            check_feature_fields(las, p.feature_sets[p.full_map_scheme], str(path))
            labels = get_label_array(las, p.label_field)
            mask = np.isin(labels, p.target_classes)
            inputs.append((las, mask, labels[mask]))
        if set(np.unique(np.concatenate([labels for _, _, labels in inputs])).tolist()) != set(p.target_classes):
            raise ValueError("全区制图的人工标注需包含玉米和豆科两类。")
        map_dir = create_run_directory(p) / "全区分类_未划分" / p.full_map_scheme
        print(">> 本次未划分试验平台，仅输出全区分类结果。")
        run_full_area_prediction(p, inputs, map_dir)
        return

    boundary_path = p.platform_boundary_json
    if mode == "draw":
        if root is None:
            raise ValueError("手动圈选需要启动图形窗口。")
        validate_file(p.train_las, "合并人工标注 LAS")
        labeled = laspy.read(p.train_las)
        picked = draw_platform_boundaries(root, p, labeled)
        if not picked:
            print(">> 已取消圈选。")
            return
        las_train, las_test, train_area, test_area = picked
    elif mode == "files":
        las_train, las_test = load_labeled_datasets(p)
    else:
        raise ValueError("运行方式应为 draw、files 或 full。")

    train_mask, train_labels = get_labeled_samples(las_train, p, "试验2磷平台标注点")
    test_mask, test_labels = get_labeled_samples(las_test, p, "试验1氮平台标注点")
    samples = train_mask, train_labels, test_mask, test_labels

    required_fields = list(dict.fromkeys(
        name for fields in p.feature_sets.values() for name in fields
    ))
    check_feature_fields(las_train, required_fields, "试验2磷平台人工标注 LAS")
    check_feature_fields(las_test, required_fields, "试验1氮平台人工标注 LAS")
    run_dir = create_run_directory(p)
    if mode == "draw":
        boundary_path = run_dir / "试验平台边界.json"
        save_platform_boundaries(boundary_path, p, labeled, train_area, test_area)
        print(f">> 圈选边界已保存：{boundary_path}")
    run_independent_validation(p, las_train, las_test, samples, run_dir, boundary_path)

    if p.run_full_prediction:
        map_dir = run_dir / "全区分类" / p.full_map_scheme
        run_full_area_prediction(p, [
            (las_train, train_mask, train_labels),
            (las_test, test_mask, test_labels),
        ], map_dir)


def main(p):
    mode = p.startup_mode.strip().lower()
    if mode in {"files", "full"}:
        run_crop_classification(p, mode)
        return
    if mode not in {"ask", "draw"}:
        raise ValueError("startup_mode 支持 ask、draw、files 和 full。")

    import tkinter as tk

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(
            "无法打开图形窗口。请在桌面环境运行，或将 startup_mode 改为 files 或 full。"
        ) from exc
    root.withdraw()
    try:
        if mode == "ask":
            mode = choose_startup_mode(root)
        if mode == "cancel":
            print(">> 已取消运行。")
            return
        if mode == "draw":
            p.test_las = p.train_area_shp = p.test_area_shp = p.platform_boundary_json = ""
        if not p.train_las:
            title = "选择磷平台或两平台合并的人工标注 LAS" if mode == "files" else "选择合并的人工标注 LAS"
            p.train_las = ask_for_las(root, title)
            if not p.train_las:
                return
        if mode == "files" and not any((p.test_las, p.platform_boundary_json, p.train_area_shp, p.test_area_shp)):
            if not choose_existing_partition(root, p):
                return
        if not p.pred_las:
            needs_full_cloud = mode == "full" or p.run_full_prediction
            if needs_full_cloud:
                p.pred_las = ask_for_las(root, "选择待分类的全区 LAS")
            elif mode == "draw":
                p.pred_las = ask_for_las(root, "可选：选择全区 LAS 用于预览，取消则预览标注 LAS")
            if needs_full_cloud and not p.pred_las:
                return
        run_crop_classification(p, mode, root)
    finally:
        root.destroy()


if __name__ == "__main__":
    main(ClassifyParams())
