# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import laspy

# =========================================================
# 输入输出
# =========================================================
IN_LAS =r"outputs/plot_segmentation/小区分割结果.las"
OUT_EXCEL = r"outputs/plant_height/plant_height_percentiles.xlsx"

# =========================================================
# 字段名
# =========================================================
PLOT_FIELD = "SHP_Id"   # 小区编号
HEIGHT_FIELD = "HAG"             # 高度字段；如果没有则自动使用 Z

# =========================================================
# 参数
# =========================================================
PERCENTILES = [90,  95,  99, 99.5, 99.9, 100]
HEIGHT_MIN = 0                   # 低于这个高度的点不参与统计
MIN_POINTS_PER_PLOT = 10          # 每个小区至少多少个有效点才统计
SKIP_PLOT_ID_ZERO = True          # 是否跳过 plot_id=0

# =========================================================
# 工具函数
# =========================================================
def has_field(las: laspy.LasData, name: str) -> bool:
    """判断 LAS 中是否存在指定字段"""
    name_low = name.lower()
    dims = [d.lower() for d in las.point_format.dimension_names]
    extra = [d.lower() for d in las.point_format.extra_dimension_names]
    return (name_low in dims) or (name_low in extra)


def get_dim(las: laspy.LasData, name: str):
    """读取 LAS 字段"""
    try:
        return np.asarray(las.points[name])
    except Exception as e:
        raise KeyError(f"LAS 中找不到字段 '{name}'") from e


# =========================================================
# 主流程
# =========================================================
def main():
    # 读取 LAS
    las = laspy.read(IN_LAS)

    # 检查小区字段
    if not has_field(las, PLOT_FIELD):
        raise KeyError(f"LAS 中找不到小区字段 '{PLOT_FIELD}'")

    # 读取小区编号
    plot_id = get_dim(las, PLOT_FIELD).astype(np.int64)

    # 读取 Z 坐标
    z = np.asarray(las.z, dtype=np.float64)

    # 优先使用 HAG 字段作为株高
    if has_field(las, HEIGHT_FIELD):
        h = get_dim(las, HEIGHT_FIELD).astype(np.float64)
        print(f"[INFO] 使用高度字段: {HEIGHT_FIELD}")
    else:
        h = z.copy()
        print(f"[WARN] 找不到高度字段 '{HEIGHT_FIELD}'，改用 Z 作为高度")

    # 获取所有小区编号
    unique_plots = np.unique(plot_id)

    # 是否跳过小区编号 0
    if SKIP_PLOT_ID_ZERO:
        unique_plots = unique_plots[unique_plots != 0]

    print(f"[INFO] 小区数量: {len(unique_plots)}")
    print(f"[INFO] 百分位列表: {PERCENTILES}")

    plot_records = []

    # =====================================================
    # 按小区统计株高
    # =====================================================
    for pid in unique_plots:
        idx_plot = np.where(plot_id == pid)[0]

        # 当前小区高度
        h_plot = h[idx_plot]

        # 去除 NaN 和 Inf
        valid_mask = np.isfinite(h_plot)

        # 高度过滤
        valid_mask = valid_mask & (h_plot >= HEIGHT_MIN)

        h_valid = h_plot[valid_mask]

        plot_result = {
            "小区编号": int(pid),
            "原始点数": int(len(idx_plot)),
            "有效点数": int(len(h_valid))
        }

        # 有效点不足，不计算株高
        if len(h_valid) < MIN_POINTS_PER_PLOT:
            plot_result["状态"] = "有效点不足"

            for p in PERCENTILES:
                plot_result[f"P{p}株高"] = np.nan

            plot_records.append(plot_result)

            print(f"[Plot {pid}] 原始点数={len(idx_plot)}, 有效点数={len(h_valid)}, 状态=有效点不足")
            continue

        # 正常计算百分位株高
        plot_result["状态"] = "成功"

        for p in PERCENTILES:
            val = float(np.percentile(h_valid, p))
            plot_result[f"P{p}株高"] = val

        # 也可以额外输出平均值、最大值、最小值
        plot_result["平均株高"] = float(np.mean(h_valid))
        plot_result["最大株高"] = float(np.max(h_valid))
        plot_result["最小株高"] = float(np.min(h_valid))
        plot_result["株高标准差"] = float(np.std(h_valid, ddof=0))

        plot_records.append(plot_result)

        print(f"[Plot {pid}] 原始点数={len(idx_plot)}, 有效点数={len(h_valid)}, 状态=成功")

    # =====================================================
    # 输出 Excel
    # =====================================================
    df_plot = pd.DataFrame(plot_records)

    os.makedirs(os.path.dirname(OUT_EXCEL), exist_ok=True)

    with pd.ExcelWriter(OUT_EXCEL, engine="openpyxl") as writer:
        df_plot.to_excel(writer, sheet_name="按小区株高统计", index=False)

    print(f"\n完成，结果已保存到：{OUT_EXCEL}")


if __name__ == "__main__":
    main()