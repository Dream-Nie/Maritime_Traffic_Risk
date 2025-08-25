#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Maritime Traffic Risk Assessment - 修复版 (Fixed & Optimized)
修复主要问题：
1. None值处理错误
2. 内存优化和分步保存
3. 增强错误处理
4. 数据类型转换安全性

依赖：
pandas (>=2.0, 建议启用pyarrow引擎)
numpy, scikit-learn, pyproj, matplotlib
可选：polars, pyarrow

示例：
python maritime_risk_fixed.py --ais_file "./Output/merged_AIS.csv" --ship_info "Data/集装箱船信息.csv" --enrich_info "Output/Enrich_myship.csv" --output_dir "./results" --workers 4 --batch_mmsi 500
"""

import os
import sys
import gc
import argparse
import pickle
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

# 可用时优先使用 pyarrow 引擎
try:
    _HAVE_PA = True
    import pyarrow as pa
    import pyarrow.parquet as pq
except Exception:
    _HAVE_PA = False

# 并行/邻域搜索
from concurrent.futures import ProcessPoolExecutor, as_completed
from sklearn.neighbors import KDTree

# 坐标投影
import pyproj

# 可视化
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# 实用函数（顶层定义，确保可被多进程pickle）
# ------------------------------------------------------------
def _smooth_series_np(arr: np.ndarray, win: int = 5) -> np.ndarray:
    """NumPy数组平滑处理"""
    if arr.size < 3 or win <= 1:
        return arr
    k = np.ones(win, dtype=np.float32) / win
    pad = win // 2
    x = np.pad(arr.astype(np.float32), (pad, pad), mode="edge")
    y = np.convolve(x, k, mode="valid")
    return y


def _reconstruct_one_group(df_grp: pd.DataFrame) -> pd.DataFrame:
    """单个 MMSI 的轨迹重建和平滑（无外部依赖，便于并行）"""
    df_grp = df_grp.copy()
    if len(df_grp) < 3:
        return pd.DataFrame()

    # 断点（>2小时）
    td = df_grp["timestamp"].diff().dt.total_seconds().to_numpy()
    break_idx = np.where(td > 7200)[0]
    cuts = np.r_[0, break_idx + 1, len(df_grp)]

    outs = []
    for i in range(len(cuts) - 1):
        seg = df_grp.iloc[cuts[i]:cuts[i + 1]].copy()
        if len(seg) < 3:
            continue

        # 位置突跳剔除（相邻点球面距离MAD）
        lon = seg["longitude"].to_numpy()
        lat = seg["latitude"].to_numpy()
        dlon = np.radians(np.diff(lon))
        dlat = np.radians(np.diff(lat))
        a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat[:-1])) * np.cos(np.radians(lat[1:])) * np.sin(dlon / 2) ** 2
        dist_km = 12742 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))  # 地球直径*asin公式
        if dist_km.size:
            md = np.median(dist_km);
            mad = np.median(np.abs(dist_km - md))
            thr_km = max(md + 6 * mad, 0.05)  # >=50m
            mask = np.r_[True, dist_km <= thr_km]
            seg = seg.iloc[np.where(mask)[0]]

        # 速度与航向平滑
        sog = seg["sog_kn"].to_numpy()
        seg["sog_smooth"] = _smooth_series_np(sog, win=5).astype("float32")

        rad = np.radians(seg["cog_deg"].to_numpy())
        cx = _smooth_series_np(np.cos(rad), win=5)
        cy = _smooth_series_np(np.sin(rad), win=5)
        seg["cog_smooth"] = (np.degrees(np.arctan2(cy, cx)) % 360).astype("float32")

        outs.append(seg)

    if not outs:
        return pd.DataFrame()
    return pd.concat(outs, copy=False)


def _safe_float_convert(value, default=None):
    """安全的float转换，处理None值"""
    if value is None:
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def _calc_one_bin(task):
    """计算单个 (time_window, segment_id) 的各类指标，顶层函数便于并行"""
    try:
        (twin, seg_id), g, seg_lookup = task

        # 安全获取段宽度信息
        seg_width_info = {}
        if seg_lookup and (seg_id in seg_lookup):
            width_raw = seg_lookup[seg_id].get("width", None)
            seg_width_info["width"] = _safe_float_convert(width_raw, 4000.0)  # 默认4km
            cx = _safe_float_convert(seg_lookup[seg_id].get("center_x", 0), 0)
            cy = _safe_float_convert(seg_lookup[seg_id].get("center_y", 0), 0)
            g = g.copy()
            g["center_x"] = cx
            g["center_y"] = cy
        else:
            seg_width_info["width"] = 4000.0  # 默认宽度

        calc = RiskIndicatorCalculator()

        # 各项指标计算
        lane = calc.calculate_lane_discipline(g, seg_width_info)
        speed = calc.calculate_speed_indicators(g)
        dens = calc.calculate_vessel_density(g, seg_width_info, time_window_minutes=15)
        coll = calc.calculate_collision_risk_indicators(g, neighbor_radius_m=2500.0)
        capi = calc.calculate_capacity_imbalance_risk(g)

        def _score(lane_OI, speed_red, dens_area, coll_score):
            """安全的评分计算"""
            lane_v = np.clip(_safe_float_convert(lane_OI, 0.5), 0, 1)
            sp_v = np.clip(1 - _safe_float_convert(speed_red, 0.5), 0, 1)
            dens_v = np.clip(1 - (_safe_float_convert(dens_area, 0) / 200.0), 0, 1)
            coll_v = np.clip(1 - _safe_float_convert(coll_score, 0), 0, 1)
            return float(np.round((0.30 * lane_v + 0.25 * sp_v + 0.20 * dens_v + 0.25 * coll_v) * 100, 1))

        return {
            "time_window": twin, "segment_id": seg_id,
            "vessel_count": dens.get("vessel_count", 0),
            "lane_OI": lane.get("OI_composite"),
            "mean_speed": speed.get("mean_speed"),
            "speed_reduction": speed.get("speed_reduction"),
            "density_area": dens.get("static_density_area"),
            "temporal_density": dens.get("temporal_density"),
            "collision_risk_score": coll.get("collision_risk_score"),
            "encounter_intensity": coll.get("encounter_intensity"),
            "critical_encounters": coll.get("critical_encounters"),
            "capacity_imbalance": capi.get("overall_imbalance_risk"),
            "safety_score": _score(
                lane.get("OI_composite"),
                speed.get("speed_reduction"),
                dens.get("static_density_area", 0),
                coll.get("collision_risk_score", 0)
            ),
        }
    except Exception as e:
        print(f"[WARN] 计算bin失败: {e}")
        return None


# ------------------------------------------------------------
# 主模块
# ------------------------------------------------------------
class AISPreprocessor:
    def __init__(self, engine="pandas"):
        self.transformer = None
        self.shipping_lanes = {}
        self.engine = engine

    def load_and_clean_ais(self, ais_filepath, ship_info_filepath=None, enrich_info_filepath=None):
        """加载和清洗AIS数据，合并船舶信息"""
        print("正在加载AIS数据...")

        usecols_wanted = ["mmsi", "longitude", "latitude", "cog", "cog_deg",
                          "speed", "sog_kn", "acqtime", "timestamp"]
        dtype_map = {
            "mmsi": "int32",
            "longitude": "float32",
            "latitude": "float32",
            "cog": "float32",
            "cog_deg": "float32",
            "speed": "float32",
            "sog_kn": "float32",
            "acqtime": "int64",
        }

        # 读取AIS数据
        try:
            header_cols = pd.read_csv(ais_filepath, nrows=0).columns.tolist()
            cols = [c for c in usecols_wanted if c in header_cols]
            dtype_subset = {k: v for k, v in dtype_map.items() if k in cols}

            read_kwargs = dict(usecols=cols, dtype=dtype_subset)
            try:
                ais = pd.read_csv(ais_filepath, engine="pyarrow", **read_kwargs)
            except Exception:
                ais = pd.read_csv(ais_filepath, **read_kwargs)

            # timestamp 构造
            if "timestamp" not in ais.columns and "acqtime" in ais.columns:
                ais["timestamp"] = pd.to_datetime(ais["acqtime"], unit="s", utc=True)

        except Exception as e:
            raise ValueError(f"读取AIS数据失败: {e}")

        # 列标准化
        if "cog_deg" in ais.columns and ais["cog_deg"].notna().any():
            ais["cog_deg"] = (ais["cog_deg"].astype("float32")) % 360
        elif "cog" in ais.columns:
            ais["cog_deg"] = (ais["cog"].astype("float32") / 100.0) % 360
        else:
            raise ValueError("缺少航向列(cog 或 cog_deg)")

        if "sog_kn" not in ais.columns:
            if "speed" in ais.columns:
                ais["sog_kn"] = ais["speed"].astype("float32") / 10.0
            else:
                raise ValueError("缺少速度列(speed 或 sog_kn)")
        ais["sog_kn"] = ais["sog_kn"].astype("float32")

        # 合理性过滤
        ais = ais[(ais["sog_kn"] >= 0) & (ais["sog_kn"] <= 40)]
        ais = ais.dropna(subset=["timestamp"])
        ais = ais.sort_values(["mmsi", "timestamp"], kind="mergesort").reset_index(drop=True)

        print(f"AIS数据加载完成: {len(ais)} 行")

        # 合并船舶TEU信息
        if ship_info_filepath and os.path.exists(ship_info_filepath):
            print("正在合并TEU信息...")
            try:
                ship_info = pd.read_csv(ship_info_filepath)
                # 标准化列名
                if "ship_mmsi" in ship_info.columns:
                    ship_info = ship_info.rename(columns={"ship_mmsi": "mmsi"})
                if "ship_size" in ship_info.columns:
                    ship_info = ship_info.rename(columns={"ship_size": "teu"})

                ship_info["mmsi"] = ship_info["mmsi"].astype("int32")
                if "teu" in ship_info.columns:
                    ship_info["teu"] = pd.to_numeric(ship_info["teu"], errors="coerce").astype("float32")

                ais = ais.merge(ship_info[["mmsi", "teu"]], on="mmsi", how="left")
                print(f"TEU信息合并完成，匹配 {ais['teu'].notna().sum()} 条记录")
            except Exception as e:
                print(f"[WARN] TEU信息合并失败: {e}")
                ais["teu"] = np.nan
        else:
            ais["teu"] = np.nan

        # 合并船舶尺寸信息
        if enrich_info_filepath and os.path.exists(enrich_info_filepath):
            print("正在合并船舶尺寸信息...")
            try:
                enrich_info = pd.read_csv(enrich_info_filepath)
                # 选择需要的列
                enrich_cols = ["mmsi"]
                if "length_m_y" in enrich_info.columns:
                    enrich_cols.append("length_m_y")
                if "beam_m_y" in enrich_info.columns:
                    enrich_cols.append("beam_m_y")
                if "draught_m_y" in enrich_info.columns:
                    enrich_cols.append("draught_m_y")

                enrich_subset = enrich_info[enrich_cols].copy()
                enrich_subset["mmsi"] = enrich_subset["mmsi"].astype("int32")

                # 重命名列
                rename_dict = {
                    "length_m_y": "length",
                    "beam_m_y": "width",
                    "draught_m_y": "draught"
                }
                enrich_subset = enrich_subset.rename(columns=rename_dict)

                ais = ais.merge(enrich_subset, on="mmsi", how="left")
                print(f"尺寸信息合并完成，长度匹配 {ais.get('length', pd.Series()).notna().sum()} 条记录")
            except Exception as e:
                print(f"[WARN] 尺寸信息合并失败: {e}")

        # 默认值填充
        ais["teu"] = ais["teu"].fillna(1000.0).astype("float32")
        if "length" not in ais.columns:
            ais["length"] = np.float32(100.0)
        else:
            ais["length"] = ais["length"].fillna(100.0).astype("float32")
        if "width" not in ais.columns:
            ais["width"] = np.float32(20.0)
        else:
            ais["width"] = ais["width"].fillna(20.0).astype("float32")
        if "draught" not in ais.columns:
            ais["draught"] = np.float32(8.0)
        else:
            ais["draught"] = ais["draught"].fillna(8.0).astype("float32")

        ais["ship_type"] = pd.Series(["Container Ship"] * len(ais), dtype="category")

        print(f"数据预处理完成: {len(ais)} 行，包含 {ais['mmsi'].nunique()} 个唯一MMSI")
        return ais

    def trajectory_reconstruction(self, ais: pd.DataFrame, workers: int = 1, batch_mmsi: int = 500) -> pd.DataFrame:
        """轨迹重建和平滑"""
        print(f"轨迹重建：并行进程 {workers}，每批 {batch_mmsi} 个 MMSI")
        groups = [grp for _, grp in ais.groupby("mmsi", sort=False, observed=True)]

        if workers <= 1:
            res = []
            for i, g in enumerate(groups):
                if i % 1000 == 0:
                    print(f"  处理进度: {i}/{len(groups)}")
                res.append(_reconstruct_one_group(g))
        else:
            res = []
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = []
                for i in range(0, len(groups), batch_mmsi):
                    batch_groups = groups[i:i + batch_mmsi]
                    for g in batch_groups:
                        futs.append(ex.submit(_reconstruct_one_group, g))

                for i, f in enumerate(as_completed(futs)):
                    if i % 1000 == 0:
                        print(f"  完成进度: {i}/{len(futs)}")
                    try:
                        res.append(f.result())
                    except Exception as e:
                        print(f"[WARN] 分组重建失败，跳过：{e}")

        valid_results = [r for r in res if not r.empty]
        if not valid_results:
            return pd.DataFrame()

        out = pd.concat(valid_results, copy=False, ignore_index=True)
        print(f"轨迹重建完成: {len(out)} 行")
        return out

    def save_checkpoint(self, data: pd.DataFrame, filepath: str):
        """保存检查点数据"""
        try:
            if _HAVE_PA:
                pq.write_table(pa.Table.from_pandas(data, preserve_index=False),
                               filepath, compression="snappy")
            else:
                data.to_pickle(filepath)
            print(f"检查点已保存: {filepath}")
        except Exception as e:
            print(f"[WARN] 保存检查点失败: {e}")

    def load_checkpoint(self, filepath: str) -> pd.DataFrame:
        """加载检查点数据"""
        try:
            if filepath.endswith('.parquet') and _HAVE_PA:
                return pq.read_table(filepath).to_pandas()
            else:
                return pd.read_pickle(filepath)
        except Exception as e:
            print(f"[WARN] 加载检查点失败: {e}")
            return pd.DataFrame()

    def project_coordinates(self, ais: pd.DataFrame) -> pd.DataFrame:
        """坐标系投影"""
        print("正在进行坐标投影...")
        self.transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
        x, y = self.transformer.transform(ais["longitude"].values, ais["latitude"].values)
        ais["x_projected"] = x
        ais["y_projected"] = y
        print(f"坐标投影完成，范围: X=[{x.min():.0f},{x.max():.0f}]m, Y=[{y.min():.0f},{y.max():.0f}]m")
        return ais

    def extract_shipping_lanes(self, ais: pd.DataFrame, grid_m: int = 1000,
                               min_points: int = 200, density_quantile: float = 0.995,
                               speed_min_kn: float = 2.0):
        """基于栅格密度的稳健航道抽取"""
        print("正在提取航道中心线...")

        if len(ais) == 0:
            self.shipping_lanes = {}
            return {}

        # 只使用航行中的点
        df = ais[ais["sog_kn"] >= speed_min_kn].copy() if "sog_kn" in ais.columns else ais.copy()
        if df.empty:
            self.shipping_lanes = {}
            return {}

        # 栅格量化
        gx = np.floor((df["x_projected"].values - df["x_projected"].min()) / grid_m).astype(np.int32)
        gy = np.floor((df["y_projected"].values - df["y_projected"].min()) / grid_m).astype(np.int32)
        df = df.assign(_gx=gx, _gy=gy)

        # 统计每个栅格的点数
        counts = df.groupby(["_gx", "_gy"], sort=False, observed=True).size().rename("cnt").reset_index()
        if counts.empty:
            self.shipping_lanes = {}
            return {}

        # 设定密度阈值
        thr = max(int(counts["cnt"].quantile(density_quantile)), min_points)
        dense = counts[counts["cnt"] >= thr]
        if dense.empty:
            thr = max(int(counts["cnt"].quantile(0.99)), min_points)
            dense = counts[counts["cnt"] >= thr]
            if dense.empty:
                self.shipping_lanes = {}
                return {}

        # 连通域标记
        from scipy import ndimage
        from sklearn.decomposition import PCA

        gx_min, gx_max = counts["_gx"].min(), counts["_gx"].max()
        gy_min, gy_max = counts["_gy"].min(), counts["_gy"].max()
        H = (gx_max - gx_min + 1)
        W = (gy_max - gy_min + 1)
        mask = np.zeros((H, W), dtype=np.uint8)
        mask[(dense["_gx"].values - gx_min, dense["_gy"].values - gy_min)] = 1

        labeled, num = ndimage.label(mask, structure=np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1]], dtype=np.uint8))
        if num == 0:
            self.shipping_lanes = {}
            return {}

        # 为每个连通域估计宽度
        lanes = {}
        cid = 0
        lab_map = {}
        nonzero = np.argwhere(mask)
        for (ix, iy) in nonzero:
            lab = labeled[ix, iy]
            lab_map[(ix + gx_min, iy + gy_min)] = lab

        df["_lab"] = df[["_gx", "_gy"]].apply(lambda r: lab_map.get((int(r["_gx"]), int(r["_gy"])), 0), axis=1)

        for lab_id, sub in df[df["_lab"] > 0].groupby("_lab", sort=False):
            if len(sub) < min_points:
                continue

            # PCA估算宽度
            arr = sub[["x_projected", "y_projected"]].values
            if len(arr) < 3:
                continue

            try:
                p = PCA(n_components=2).fit(arr)
                proj_lat = p.transform(arr)[:, 1]
                width = float(max(np.percentile(proj_lat, 97.5) - np.percentile(proj_lat, 2.5), grid_m * 2))
            except:
                width = float(grid_m * 4)  # 默认宽度

            # 主方向估算
            if "cog_smooth" in sub.columns:
                cog = np.deg2rad(sub["cog_smooth"].values)
            else:
                cog = np.deg2rad(sub["cog_deg"].values)
            mdx, mdy = np.cos(cog).mean(), np.sin(cog).mean()
            main_dir = float(np.rad2deg(np.arctan2(mdy, mdx)) % 360)

            lanes[f"lane_{cid}"] = {
                "width": width,
                "direction": main_dir,
                "points": int(len(sub))
            }
            cid += 1

        self.shipping_lanes = lanes
        print(f"提取到 {len(lanes)} 条主要航道")
        return lanes

    def identify_major_corridors(self, ais: pd.DataFrame):
        """识别主要通道"""
        print("正在识别主要通道...")
        corridors = {}

        # 霍尔木兹海峡
        hormuz_bounds = {"lat_min": 26.0, "lat_max": 27.0, "lon_min": 56.0, "lon_max": 57.0}
        hdat = ais[
            (ais["latitude"].between(hormuz_bounds["lat_min"], hormuz_bounds["lat_max"])) &
            (ais["longitude"].between(hormuz_bounds["lon_min"], hormuz_bounds["lon_max"]))
            ]
        if len(hdat) > 100:
            corridors["hormuz"] = {"name": "Strait of Hormuz", "data": hdat, "bounds": hormuz_bounds}
            print(f"- 霍尔木兹海峡: {len(hdat)} 数据点")

        # 可以添加更多主要通道
        # 苏伊士运河
        suez_bounds = {"lat_min": 29.5, "lat_max": 31.5, "lon_min": 32.0, "lon_max": 33.0}
        sdat = ais[
            (ais["latitude"].between(suez_bounds["lat_min"], suez_bounds["lat_max"])) &
            (ais["longitude"].between(suez_bounds["lon_min"], suez_bounds["lon_max"]))
            ]
        if len(sdat) > 100:
            corridors["suez"] = {"name": "Suez Canal", "data": sdat, "bounds": suez_bounds}
            print(f"- 苏伊士运河: {len(sdat)} 数据点")

        # 马六甲海峡
        malacca_bounds = {"lat_min": 1.0, "lat_max": 6.0, "lon_min": 100.0, "lon_max": 105.0}
        mdat = ais[
            (ais["latitude"].between(malacca_bounds["lat_min"], malacca_bounds["lat_max"])) &
            (ais["longitude"].between(malacca_bounds["lon_min"], malacca_bounds["lon_max"]))
            ]
        if len(mdat) > 100:
            corridors["malacca"] = {"name": "Strait of Malacca", "data": mdat, "bounds": malacca_bounds}
            print(f"- 马六甲海峡: {len(mdat)} 数据点")

        return corridors

    def create_spatial_segments(self, corridor_data, segment_length=2000):
        """创建空间分段"""
        print("正在创建空间分段...")
        segs = {}
        for cname, cinfo in corridor_data.items():
            d = cinfo["data"]
            if len(d) < 100:
                continue

            x_min, x_max = d["x_projected"].min(), d["x_projected"].max()
            y_min, y_max = d["y_projected"].min(), d["y_projected"].max()

            lst = []
            if (x_max - x_min) > (y_max - y_min):  # 主要沿x方向
                total = x_max - x_min
                n = int(np.ceil(total / segment_length))
                for i in range(n):
                    xs = x_min + i * segment_length
                    xe = min(xs + segment_length, x_max)
                    lst.append({
                        "segment_id": i,
                        "x_range": (xs, xe),
                        "y_range": (y_min, y_max),
                        "center_x": (xs + xe) / 2,
                        "center_y": (y_min + y_max) / 2,
                        "width": (y_max - y_min)  # 添加宽度信息
                    })
            else:  # 主要沿y方向
                total = y_max - y_min
                n = int(np.ceil(total / segment_length))
                for i in range(n):
                    ys = y_min + i * segment_length
                    ye = min(ys + segment_length, y_max)
                    lst.append({
                        "segment_id": i,
                        "x_range": (x_min, x_max),
                        "y_range": (ys, ye),
                        "center_x": (x_min + x_max) / 2,
                        "center_y": (ys + ye) / 2,
                        "width": (x_max - x_min)  # 添加宽度信息
                    })

            segs[cname] = {
                "segments": lst,
                "total_length": total,
                "num_segments": len(lst)
            }
            print(f"  {cinfo['name']}: {len(lst)} 个分段")

        return segs

    def assign_vessels_to_segments(self, corridor_data, segments_info):
        """分配船舶到空间段"""
        print("正在分配船舶到空间段...")
        out = {}
        for cname in corridor_data.keys():
            if cname not in segments_info:
                continue

            d = corridor_data[cname]["data"].copy()
            segs = segments_info[cname]["segments"]
            d["segment_id"] = -1

            # 简单盒选（如需更快，可建R树）
            for idx, row in d.iterrows():
                x, y = row["x_projected"], row["y_projected"]
                for seg in segs:
                    xr, yr = seg["x_range"], seg["y_range"]
                    if (xr[0] <= x <= xr[1]) and (yr[0] <= y <= yr[1]):
                        d.at[idx, "segment_id"] = seg["segment_id"]
                        break

            d = d[d["segment_id"] >= 0]
            if len(d) > 0:
                d["direction_class"] = np.where(d.get("cog_smooth", d["cog_deg"]) < 180, "eastbound", "westbound")
            out[cname] = d
            print(f"  {corridor_data[cname]['name']}: {len(d)} 个点分配到段")

        return out

    def create_temporal_windows(self, assigned_data, window_size="15min"):
        """创建时间窗口"""
        print("正在创建时间窗口...")
        tmp = {}
        for cname, d in assigned_data.items():
            dd = d.copy()
            dd["time_window"] = dd["timestamp"].dt.floor(window_size)
            grp = dd.groupby(["time_window", "segment_id"])
            tmp[cname] = {"data": dd, "grouped": grp}
            print(f"  {cname}: {len(list(grp))} 个时间-空间窗口")
        return tmp


class RiskIndicatorCalculator:
    def __init__(self, neighbor_radius_m: float = 2500.0):
        self._neighbor_radius_m = neighbor_radius_m

    def calculate_lane_discipline(self, segment_data, centerline_info=None):
        """计算航道纪律指标"""
        if len(segment_data) < 10:
            return {"OI_std": np.nan, "OI_percentile": np.nan, "OI_composite": np.nan,
                    "lateral_std": np.nan, "sample_size": len(segment_data)}

        # 安全获取中心点
        if "center_x" in segment_data.columns and "center_y" in segment_data.columns:
            cx = _safe_float_convert(segment_data["center_x"].iloc[0], 0)
            cy = _safe_float_convert(segment_data["center_y"].iloc[0], 0)
        else:
            cx = _safe_float_convert(segment_data["x_projected"].mean(), 0)
            cy = _safe_float_convert(segment_data["y_projected"].mean(), 0)

        lateral = np.sqrt((segment_data["x_projected"] - cx) ** 2 + (segment_data["y_projected"] - cy) ** 2)

        # 安全获取航道宽度
        if centerline_info and "width" in centerline_info:
            lane_width = _safe_float_convert(centerline_info["width"], 4000.0)
        else:
            lane_width = max(np.percentile(lateral, 95) * 2, 2000)

        std_offset = float(np.std(lateral))
        OI_std = float(np.exp(-2 * std_offset / lane_width))

        q25, q75 = np.percentile(lateral, [25, 75])
        OI_percentile = float(np.exp(-(q75 - q25) / (lane_width * 0.25)))
        OI_composite = float(0.6 * OI_std + 0.4 * OI_percentile)

        return {
            "OI_std": OI_std,
            "OI_percentile": OI_percentile,
            "OI_composite": OI_composite,
            "lateral_std": std_offset,
            "lane_width": lane_width,
            "sample_size": len(segment_data)
        }

    def _detect_bimodal_distribution(self, speeds, bins=15):
        """检测双峰分布"""
        if len(speeds) < 10:
            return 0.0
        hist, _ = np.histogram(speeds, bins=bins, density=True)
        peaks = []
        for i in range(1, len(hist) - 1):
            if hist[i] > hist[i - 1] and hist[i] > hist[i + 1]:
                peaks.append((i, hist[i]))
        if len(peaks) >= 2:
            peaks.sort(key=lambda x: x[1], reverse=True)
            (p1, h1), (p2, h2) = peaks[0], peaks[1]
            lo, hi = sorted([p1, p2])
            valley = np.min(hist[lo: hi + 1])
            return max(0.0, (min(h1, h2) - valley) / max(h1, h2))
        return 0.0

    def calculate_speed_indicators(self, segment_data, historical_baseline=None):
        """计算速度指标"""
        speed_col = "sog_smooth" if "sog_smooth" in segment_data.columns else "sog_kn"
        speeds = segment_data[speed_col].values
        speeds = speeds[speeds > 0.5]

        if len(speeds) < 3:
            return {"mean_speed": np.nan, "speed_cv": np.nan, "low_speed_ratio": np.nan,
                    "speed_reduction": np.nan, "free_flow_speed": np.nan}

        mean_speed = float(np.mean(speeds))
        std_speed = float(np.std(speeds))
        speed_cv = std_speed / mean_speed if mean_speed > 0 else np.nan

        if historical_baseline and "free_flow_speed" in historical_baseline:
            ffs = float(historical_baseline["free_flow_speed"])
        else:
            ffs = float(np.percentile(speeds, 85))

        thr = ffs * 0.6
        low_speed_ratio = float((speeds < thr).sum() / len(speeds))
        speed_reduction = float(max(0.0, (ffs - mean_speed) / ffs) if ffs > 0 else 0.0)
        bimodal_indicator = float(self._detect_bimodal_distribution(speeds))

        return {
            "mean_speed": mean_speed,
            "std_speed": std_speed,
            "speed_cv": speed_cv,
            "low_speed_ratio": low_speed_ratio,
            "speed_reduction": speed_reduction,
            "free_flow_speed": ffs,
            "bimodal_indicator": bimodal_indicator,
            "sample_size": int(len(speeds))
        }

    def calculate_vessel_density(self, segment_data, segment_info=None, time_window_minutes=15):
        """计算船舶密度"""
        if len(segment_data) == 0:
            return {"static_density_linear": 0, "static_density_area": 0, "temporal_density": 0,
                    "weighted_density": 0, "directional_density": {"eastbound": 0, "westbound": 0},
                    "vessel_count": 0}

        seg_len = 2000.0  # 默认段长度2km

        # 安全获取段宽度
        if segment_info and "width" in segment_info:
            seg_wid = _safe_float_convert(segment_info["width"], 4000.0)
        else:
            seg_wid = 4000.0  # 默认4km

        seg_area = (seg_len * seg_wid) / 1e6  # km^2
        unique_v = int(segment_data["mmsi"].nunique())

        static_linear = unique_v / (seg_len / 1000.0)
        static_area = unique_v / seg_area

        # 方向性密度
        dir_den = {}
        for d in ["eastbound", "westbound"]:
            if "direction_class" in segment_data.columns:
                c = int(segment_data[segment_data["direction_class"] == d]["mmsi"].nunique())
            else:
                c = unique_v // 2  # 简单分配
            dir_den[d] = c / (seg_len / 1000.0)

        # 加权密度（基于TEU）
        if "teu" in segment_data.columns:
            total_teu = float(segment_data.groupby("mmsi")["teu"].first().sum())
            weighted = total_teu / seg_area
        else:
            weighted = static_area

        time_hours = time_window_minutes / 60.0
        temporal = unique_v / time_hours

        return {
            "static_density_linear": static_linear,
            "static_density_area": static_area,
            "temporal_density": temporal,
            "weighted_density": weighted,
            "directional_density": dir_den,
            "vessel_count": unique_v,
            "segment_area": seg_area
        }

    def _classify_encounter_type(self, v1, v2):
        """分类遭遇类型"""
        a1 = np.arctan2(v1[1], v1[0])
        a2 = np.arctan2(v2[1], v2[0])
        d = abs(a1 - a2)
        d = min(d, 2 * np.pi - d)
        if d > 2 * np.pi / 3:
            return "head_on"
        elif d < np.pi / 3:
            return "overtaking"
        else:
            return "crossing"

    def _assess_risk_level(self, dcpa, tcpa, etype):
        """评估风险等级"""
        if dcpa < 200:
            dr = 1.0
        elif dcpa < 500:
            dr = 0.8
        elif dcpa < 1000:
            dr = 0.5
        else:
            dr = 0.2

        if 0 < tcpa < 300:
            tr = 1.0
        elif 0 < tcpa < 900:
            tr = 0.7
        elif 0 < tcpa < 1800:
            tr = 0.4
        else:
            tr = 0.1

        type_risk = {"head_on": 1.0, "crossing": 0.7, "overtaking": 0.4, "static": 0.2}
        er = type_risk.get(etype, 0.5)

        score = 0.4 * dr + 0.4 * tr + 0.2 * er
        if score > 0.8:
            return "critical"
        elif score > 0.6:
            return "high"
        elif score > 0.4:
            return "medium"
        else:
            return "low"

    def _calculate_cpa_tcpa(self, v1, v2, horizon):
        """计算CPA和TCPA"""
        try:
            r1 = np.array([v1["x_projected"], v1["y_projected"]])
            r2 = np.array([v2["x_projected"], v2["y_projected"]])

            speed_col = "sog_smooth" if "sog_smooth" in v1 else "sog_kn"
            cog_col = "cog_smooth" if "cog_smooth" in v1 else "cog_deg"

            v1_ms = _safe_float_convert(v1[speed_col], 5.0) * 0.514444
            v2_ms = _safe_float_convert(v2[speed_col], 5.0) * 0.514444
            h1 = np.deg2rad(_safe_float_convert(v1[cog_col], 0))
            h2 = np.deg2rad(_safe_float_convert(v2[cog_col], 0))

            vv1 = np.array([v1_ms * np.cos(h1), v1_ms * np.sin(h1)])
            vv2 = np.array([v2_ms * np.cos(h2), v2_ms * np.sin(h2)])

            dr = r1 - r2
            dv = vv1 - vv2

            if np.linalg.norm(dv) < 0.1:
                return {"dcpa": np.linalg.norm(dr), "tcpa": np.inf, "encounter_type": "static", "risk_level": "low"}

            tcpa = -np.dot(dr, dv) / np.dot(dv, dv)
            dcpa = np.linalg.norm(dr + tcpa * dv) if tcpa > 0 else np.linalg.norm(dr)

            et = self._classify_encounter_type(vv1, vv2)
            rl = self._assess_risk_level(dcpa, tcpa, et)

            return {"dcpa": float(dcpa), "tcpa": float(tcpa), "encounter_type": et, "risk_level": rl}
        except:
            return {"dcpa": 1000.0, "tcpa": 3600.0, "encounter_type": "static", "risk_level": "low"}

    def _calculate_encounter_intensity(self, df):
        """计算遭遇强度"""
        if len(df) == 0:
            return 0.0
        type_w = {"head_on": 1.0, "crossing": 0.7, "overtaking": 0.4, "static": 0.1}
        s = 0.0
        for _, r in df.iterrows():
            w = type_w.get(r.get("encounter_type", "crossing"), 0.5)
            dw = np.exp(-_safe_float_convert(r.get("dcpa", 1000), 1000) / 1000)
            t = _safe_float_convert(r.get("tcpa", 3600), 3600)
            tw = np.exp(-t / 600) if 0 < t < 3600 else 0.1
            s += w * dw * tw
        return float(s / len(df))

    def _calculate_collision_risk_score(self, df):
        """计算碰撞风险得分"""
        if len(df) == 0:
            return 0.0
        weights = {"critical": 1.0, "high": 0.7, "medium": 0.4, "low": 0.1}
        counts = df["risk_level"].value_counts()
        tot = len(df)
        score = 0.0
        for k, c in counts.items():
            score += (c / tot) * weights.get(k, 0.1)
        density_factor = min(2.0, np.sqrt(tot / 10.0))
        return float(min(1.0, score * density_factor))

    def calculate_collision_risk_indicators(self, segment_data, time_horizon=1800,
                                            dcpa_threshold=926, neighbor_radius_m=None):
        """计算碰撞风险指标"""
        if len(segment_data) < 2:
            return {"cpa_encounter_rate": 0, "tcpa_violation_rate": 0, "encounter_intensity": 0,
                    "collision_risk_score": 0, "total_encounters": 0, "critical_encounters": 0}

        # 聚合每个MMSI的平均位置和参数
        agg_dict = {
            "x_projected": "mean",
            "y_projected": "mean",
            "timestamp": "mean"
        }

        # 安全添加可能存在的列
        if "sog_smooth" in segment_data.columns:
            agg_dict["sog_smooth"] = "mean"
        if "sog_kn" in segment_data.columns:
            agg_dict["sog_kn"] = "mean"
        if "cog_smooth" in segment_data.columns:
            agg_dict["cog_smooth"] = "mean"
        if "cog_deg" in segment_data.columns:
            agg_dict["cog_deg"] = "mean"
        if "teu" in segment_data.columns:
            agg_dict["teu"] = "first"

        vessels = segment_data.groupby("mmsi").agg(agg_dict).reset_index()

        if len(vessels) < 2:
            return {"cpa_encounter_rate": 0, "tcpa_violation_rate": 0, "encounter_intensity": 0,
                    "collision_risk_score": 0, "total_encounters": 0, "critical_encounters": 0}

        # KDTree近邻搜索
        X = vessels[["x_projected", "y_projected"]].to_numpy()
        tree = KDTree(X, metric="euclidean")
        r = float(neighbor_radius_m if neighbor_radius_m is not None else self._neighbor_radius_m)
        idxs = tree.query_radius(X, r=r, return_distance=False)

        enc = []
        for i, nbrs in enumerate(idxs):
            for j in nbrs:
                if j <= i:
                    continue
                rcp = self._calculate_cpa_tcpa(vessels.iloc[i], vessels.iloc[j], time_horizon)
                if rcp is not None:
                    enc.append(rcp)

        if not enc:
            return {"cpa_encounter_rate": 0, "tcpa_violation_rate": 0, "encounter_intensity": 0,
                    "collision_risk_score": 0, "total_encounters": 0, "critical_encounters": 0}

        df = pd.DataFrame(enc)
        tot = len(df)
        cpa_viol = df[df["dcpa"] < dcpa_threshold]
        tcpa_viol = df[(df["tcpa"] > 0) & (df["tcpa"] < time_horizon)]
        intensity = self._calculate_encounter_intensity(df)
        score = self._calculate_collision_risk_score(df)
        critical = len(df[(df["dcpa"] < dcpa_threshold) & (df["tcpa"] > 0) & (df["tcpa"] < time_horizon)])

        return {
            "cpa_encounter_rate": float(len(cpa_viol) / tot),
            "tcpa_violation_rate": float(len(tcpa_viol) / tot),
            "encounter_intensity": float(intensity),
            "collision_risk_score": float(score),
            "total_encounters": int(tot),
            "critical_encounters": int(critical)
        }

    def calculate_capacity_imbalance_risk(self, segment_data):
        """计算通行能力失衡风险"""
        if len(segment_data) == 0:
            return {"overall_imbalance_risk": 0.0}

        if "direction_class" in segment_data.columns:
            dir_counts = segment_data["direction_class"].value_counts()
            if len(dir_counts) >= 2:
                total = dir_counts.sum()
                imbalance = abs(dir_counts.iloc[0] - dir_counts.iloc[1]) / total
                return {"overall_imbalance_risk": float(min(1.0, imbalance * 2))}

        return {"overall_imbalance_risk": 0.0}


class RiskAssessmentSystem:
    def __init__(self, neighbor_radius_m: float = 2500.0):
        self.calc = RiskIndicatorCalculator(neighbor_radius_m=neighbor_radius_m)

    def assess_corridor_risk(self, temporal_data_dict: dict, corridor_name: str,
                             segments_info: dict = None, workers: int = 1):
        """评估通道风险"""
        if corridor_name not in temporal_data_dict:
            return pd.DataFrame()

        tpack = temporal_data_dict[corridor_name]
        grouped = tpack["grouped"]

        # 构建段信息查找表
        seg_lookup = {}
        if segments_info and corridor_name in segments_info:
            for seg in segments_info[corridor_name]["segments"]:
                seg_lookup[seg["segment_id"]] = seg

        tasks = []
        for key, g in grouped:
            if len(g) == 0:
                continue
            tasks.append((key, g, seg_lookup))

        if not tasks:
            return pd.DataFrame()

        print(f"  开始评估 {len(tasks)} 个时空窗口...")

        if workers <= 1:
            rows = []
            for i, t in enumerate(tasks):
                if i % 100 == 0:
                    print(f"    进度: {i}/{len(tasks)}")
                result = _calc_one_bin(t)
                if result is not None:
                    rows.append(result)
        else:
            rows = []
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futures = [ex.submit(_calc_one_bin, t) for t in tasks]
                for i, f in enumerate(as_completed(futures)):
                    if i % 100 == 0:
                        print(f"    进度: {i}/{len(futures)}")
                    try:
                        result = f.result()
                        if result is not None:
                            rows.append(result)
                    except Exception as e:
                        print(f"    [WARN] 计算失败: {e}")

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows).sort_values(["time_window", "segment_id"]).reset_index(drop=True)
        print(f"  完成评估，得到 {len(df)} 条风险记录")
        return df

    def generate_risk_summary(self, risk_df: pd.DataFrame):
        """生成风险摘要"""
        if risk_df.empty:
            return {
                "summary": "No sufficient data.",
                "statistics": {"total_assessments": 0, "average_safety_score": np.nan,
                               "safety_level_distribution": {}},
                "high_risk_periods": [],
                "recommendations": []
            }

        total = len(risk_df)
        avg = float(risk_df["safety_score"].mean())

        def level(s):
            if s >= 85:
                return "Low"
            elif s >= 70:
                return "Medium"
            elif s >= 55:
                return "High"
            else:
                return "Critical"

        risk_df = risk_df.copy()
        risk_df["safety_level"] = risk_df["safety_score"].apply(level)
        dist = risk_df["safety_level"].value_counts().to_dict()

        hi = (risk_df[risk_df["safety_score"] < 55][["time_window", "segment_id", "safety_score"]]
              .sort_values("safety_score").head(20).to_dict("records"))

        recs = []
        if avg < 70:
            recs.append({
                "type": "Traffic Management",
                "priority": "High",
                "description": "Apply speed advisory and VTS alerts in peak periods."
            })
        if (risk_df["collision_risk_score"] > 0.6).mean() > 0.1:
            recs.append({
                "type": "COLREG Enforcement",
                "priority": "High",
                "description": "Increase patrols for head-on/crossing encounters."
            })

        if avg >= 85:
            text = "Overall safety level is good."
        elif avg >= 70:
            text = "Overall safety level is moderate."
        else:
            text = "Elevated risk level detected."

        return {
            "summary": text,
            "statistics": {"total_assessments": total, "average_safety_score": avg,
                           "safety_level_distribution": dist},
            "high_risk_periods": hi,
            "recommendations": recs
        }

    def export_assessment_report(self, risk_df: pd.DataFrame, summary: dict,
                                 corridor_display_name: str, outfile: str):
        """导出评估报告"""
        try:
            with pd.ExcelWriter(outfile, engine="xlsxwriter") as writer:
                risk_df.to_excel(writer, sheet_name="RiskByWindow", index=False)

                s = {
                    "Metric": ["Total Assessments", "Average Safety Score"],
                    "Value": [summary["statistics"]["total_assessments"],
                              summary["statistics"]["average_safety_score"]]
                }
                pd.DataFrame(s).to_excel(writer, sheet_name="Summary", index=False)

                if summary["high_risk_periods"]:
                    pd.DataFrame(summary["high_risk_periods"]).to_excel(
                        writer, sheet_name="HighRiskTop20", index=False)

                if summary["recommendations"]:
                    pd.DataFrame(summary["recommendations"]).to_excel(
                        writer, sheet_name="Recommendations", index=False)

            print(f"    导出Excel报告: {outfile}")
        except Exception as e:
            print(f"    [WARN] Excel导出失败: {e}")
        return outfile

    def visualize_risk_trends(self, risk_df: pd.DataFrame, corridor_display_name: str, outfile: str):
        """可视化风险趋势"""
        try:
            fig, ax = plt.subplots(figsize=(12, 6))
            tmp = risk_df.groupby("time_window")["safety_score"].mean()
            ax.plot(tmp.index, tmp.values, color="#1f77b4", lw=2, marker='o', markersize=3)
            ax.set_title(f"Safety Score Trend - {corridor_display_name}", fontsize=14)
            ax.set_ylabel("Safety Score (0-100)")
            ax.set_xlabel("Time Window")
            ax.grid(True, ls="--", alpha=0.4)
            ax.set_ylim(0, 100)

            # 添加风险等级分界线
            ax.axhline(y=85, color='green', linestyle='--', alpha=0.7, label='Low Risk')
            ax.axhline(y=70, color='orange', linestyle='--', alpha=0.7, label='Medium Risk')
            ax.axhline(y=55, color='red', linestyle='--', alpha=0.7, label='High Risk')
            ax.legend()

            fig.autofmt_xdate()
            fig.tight_layout()

            os.makedirs(os.path.dirname(outfile), exist_ok=True)
            fig.savefig(outfile, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"    导出趋势图: {outfile}")
        except Exception as e:
            print(f"    [WARN] 可视化失败: {e}")
        return outfile


# ------------------------------------------------------------
# 管道 & CLI
# ------------------------------------------------------------
def setup_directories(output_dir):
    """设置输出目录"""
    subdirs = ["reports", "visualizations", "data", "checkpoints"]
    for subdir in subdirs:
        path = os.path.join(output_dir, subdir)
        os.makedirs(path, exist_ok=True)


def validate_input_files(ais_file, ship_info_file, enrich_info_file):
    """验证输入文件"""
    if not os.path.exists(ais_file):
        raise FileNotFoundError(f"AIS数据文件不存在: {ais_file}")

    if ship_info_file and not os.path.exists(ship_info_file):
        print(f"[WARN] 船舶TEU信息文件不存在: {ship_info_file}")
        ship_info_file = None

    if enrich_info_file and not os.path.exists(enrich_info_file):
        print(f"[WARN] 船舶尺寸信息文件不存在: {enrich_info_file}")
        enrich_info_file = None

    return ais_file, ship_info_file, enrich_info_file


def print_system_info():
    """打印系统信息"""
    print("=" * 70)
    print("海上通道风险评估系统 - 修复优化版")
    print("Maritime Traffic Risk Assessment (Fixed & Optimized)")
    print("=" * 70)
    print(f"系统时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Python版本: {sys.version.split()[0]}")
    print(f"工作目录: {os.getcwd()}")
    print(f"PyArrow支持: {'是' if _HAVE_PA else '否'}")
    print("=" * 70)


def run_preprocessing(ais_file, ship_info_file, enrich_info_file, output_dir,
                      engine="pandas", workers=1, batch_mmsi=500,
                      use_checkpoints=True):
    """运行预处理步骤"""
    print("\n[步骤 1/3] 数据预处理")
    pre = AISPreprocessor(engine=engine)

    # 检查点文件路径
    ais_clean_cp = os.path.join(output_dir, "checkpoints", "ais_clean.parquet")
    ais_smooth_cp = os.path.join(output_dir, "checkpoints", "ais_smooth.parquet")
    ais_proj_cp = os.path.join(output_dir, "checkpoints", "ais_projected.parquet")

    # 1.1 数据加载与清洗
    if use_checkpoints and os.path.exists(ais_clean_cp):
        print("1.1 从检查点加载已清洗数据...")
        ais_clean = pre.load_checkpoint(ais_clean_cp)
    else:
        print("1.1 数据加载与清洗...")
        ais_clean = pre.load_and_clean_ais(ais_file, ship_info_file, enrich_info_file)
        if use_checkpoints:
            pre.save_checkpoint(ais_clean, ais_clean_cp)

    if ais_clean.empty:
        raise ValueError("无法加载有效的AIS数据")

    # 1.2 轨迹重建与平滑
    if use_checkpoints and os.path.exists(ais_smooth_cp):
        print("1.2 从检查点加载轨迹重建数据...")
        ais_smooth = pre.load_checkpoint(ais_smooth_cp)
    else:
        print("1.2 轨迹重建与平滑...")
        ais_smooth = pre.trajectory_reconstruction(ais_clean, workers=workers, batch_mmsi=batch_mmsi)
        if use_checkpoints:
            pre.save_checkpoint(ais_smooth, ais_smooth_cp)

    del ais_clean;
    gc.collect()

    # 1.3 坐标系投影
    if use_checkpoints and os.path.exists(ais_proj_cp):
        print("1.3 从检查点加载投影数据...")
        ais_proj = pre.load_checkpoint(ais_proj_cp)
        # 重新设置transformer
        pre.transformer = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    else:
        print("1.3 坐标系投影...")
        ais_proj = pre.project_coordinates(ais_smooth)
        if use_checkpoints:
            pre.save_checkpoint(ais_proj, ais_proj_cp)

    del ais_smooth;
    gc.collect()

    print("1.4 航道中心线提取...")
    lanes = pre.extract_shipping_lanes(ais_proj)

    print("1.5 识别主要通道...")
    corridors = pre.identify_major_corridors(ais_proj)

    print("1.6 空间分段创建...")
    seg_info = pre.create_spatial_segments(corridors)

    print("1.7 轨迹点分配到空间段...")
    assigned = pre.assign_vessels_to_segments(corridors, seg_info)

    print("1.8 时间窗口聚合...")
    temporal = pre.create_temporal_windows(assigned)

    # 保存中间结果
    if use_checkpoints:
        for cname, cinfo in corridors.items():
            corridor_cp = os.path.join(output_dir, "checkpoints", f"{cname}_corridor.parquet")
            pre.save_checkpoint(cinfo["data"], corridor_cp)

    return {
        "preprocessor": pre,
        "assigned_data": assigned,
        "segments_info": seg_info,
        "temporal_data": temporal,
        "corridors": corridors
    }


def run_risk_assessment(preprocess_result, output_dir, workers=1, neighbor_radius_m=2500.0):
    """运行风险评估步骤"""
    print("\n[步骤 2/3] 风险评估")
    sysm = RiskAssessmentSystem(neighbor_radius_m=neighbor_radius_m)
    temporal = preprocess_result["temporal_data"]
    corridors = preprocess_result["corridors"]
    seg_info = preprocess_result["segments_info"]
    all_res = {}

    for idx, (cname, cinfo) in enumerate(corridors.items(), start=1):
        print(f"\n2.{idx} 评估通道: {cinfo['name']}")

        # 检查检查点
        risk_cp = os.path.join(output_dir, "checkpoints", f"{cname}_risk_results.csv")
        if os.path.exists(risk_cp):
            print(f"    从检查点加载风险评估结果...")
            try:
                df = pd.read_csv(risk_cp, parse_dates=["time_window"])
                summary = sysm.generate_risk_summary(df)
                all_res[cname] = {"results": df, "summary": summary, "info": cinfo}
                print(f"    检查点加载完成: {len(df)} 条记录")
                continue
            except Exception as e:
                print(f"    [WARN] 检查点加载失败: {e}，重新计算")

        # 进行风险评估
        df = sysm.assess_corridor_risk(temporal, cname, seg_info, workers=workers)
        if df.empty:
            print(f"    通道 {cinfo['name']} 无足够数据进行评估")
            continue

        summary = sysm.generate_risk_summary(df)
        print(f"    总评: {summary['summary']}")
        print(f"    评估时段数: {summary['statistics']['total_assessments']}")
        print(f"    平均安全评分: {summary['statistics']['average_safety_score']:.1f}")

        # 保存结果
        df.to_csv(risk_cp, index=False, encoding="utf-8-sig")
        all_res[cname] = {"results": df, "summary": summary, "info": cinfo}

    return all_res


def generate_reports(assessment_results, output_dir):
    """生成报告"""
    print("\n[步骤 3/3] 生成报告")
    sysm = RiskAssessmentSystem()
    rep_dir = os.path.join(output_dir, "reports")
    viz_dir = os.path.join(output_dir, "visualizations")

    for i, (cname, rdat) in enumerate(assessment_results.items(), start=1):
        df = rdat["results"]
        sm = rdat["summary"]
        info = rdat["info"]

        print(f"3.{i} 生成 {info['name']} 报告...")

        # Excel报告
        xlsx = os.path.join(rep_dir, f"{cname}_assessment_report.xlsx")
        sysm.export_assessment_report(df, sm, info["name"], xlsx)

        # 趋势图
        png = os.path.join(viz_dir, f"{cname}_risk_trends.png")
        sysm.visualize_risk_trends(df, info["name"], png)

    # 综合摘要
    generate_comprehensive_summary(assessment_results, output_dir)


def generate_comprehensive_summary(assessment_results, output_dir):
    """生成综合摘要报告"""
    fpath = os.path.join(output_dir, "reports", "comprehensive_summary.txt")

    with open(fpath, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("海上通道风险评估综合报告\n")
        f.write("Maritime Traffic Risk Assessment Summary Report\n")
        f.write("=" * 70 + "\n")
        f.write(f"报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("1. 评估概况\n" + "-" * 40 + "\n")
        f.write(f"评估通道数量: {len(assessment_results)}\n")

        total_assess = sum(d["summary"]["statistics"]["total_assessments"]
                           for d in assessment_results.values())
        f.write(f"总评估时段数: {total_assess}\n")

        avgs = [d["summary"]["statistics"]["average_safety_score"]
                for d in assessment_results.values()]
        overall = np.mean(avgs) if avgs else np.nan
        f.write(f"整体平均安全评分: {overall:.2f}\n\n")

        f.write("2. 分通道评估结果\n" + "-" * 40 + "\n")
        for cname, d in assessment_results.items():
            sm = d["summary"]
            info = d["info"]
            f.write(f"\n通道名称: {info['name']}\n")
            f.write(f"  评估摘要: {sm['summary']}\n")
            f.write(f"  评估时段: {sm['statistics']['total_assessments']}\n")
            f.write(f"  平均安全评分: {sm['statistics']['average_safety_score']:.1f}\n")
            f.write(f"  安全等级分布: {sm['statistics']['safety_level_distribution']}\n")

            if sm["high_risk_periods"]:
                f.write("  高风险时段Top5:\n")
                for i, period in enumerate(sm["high_risk_periods"][:5], 1):
                    f.write(f"    {i}. 时间窗口: {period['time_window']}, "
                            f"段ID: {period['segment_id']}, "
                            f"安全评分: {period['safety_score']:.1f}\n")

            if sm["recommendations"]:
                f.write("  管理建议:\n")
                for rec in sm["recommendations"]:
                    f.write(f"    - {rec['type']} ({rec['priority']}): {rec['description']}\n")

        f.write("\n3. 总体建议\n" + "-" * 40 + "\n")
        if not np.isnan(overall):
            if overall >= 85:
                f.write("整体风险水平较低，建议维持现有管理措施，持续监控。\n")
            elif overall >= 70:
                f.write("整体风险水平适中，建议加强重点时段与区域监控。\n")
            elif overall >= 55:
                f.write("整体风险水平偏高，建议实施更严格的交通管制措施。\n")
            else:
                f.write("整体风险水平很高，建议立即采取紧急管制措施。\n")

        f.write(f"\n报告结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    print(f"    综合摘要报告: {fpath}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="海上通道风险评估系统（修复优化版）")
    parser.add_argument("--ais_file", type=str, default="./Output/merged_AIS.csv",
                        help="AIS数据文件路径")
    parser.add_argument("--ship_info", type=str, default="Data/集装箱船信息.csv",
                        help="船舶TEU信息文件路径（可选）")
    parser.add_argument("--enrich_info", type=str, default="Output/Enrich_myship.csv",
                        help="船舶尺寸信息文件路径（可选）")
    parser.add_argument("--output_dir", type=str, default="./results",
                        help="输出目录路径")
    parser.add_argument("--no_viz", action="store_true",
                        help="跳过可视化生成")
    parser.add_argument("--no_checkpoints", action="store_true",
                        help="禁用检查点功能")

    # 性能参数
    parser.add_argument("--engine", type=str, default="pandas",
                        choices=["pandas", "polars"], help="数据处理引擎")
    parser.add_argument("--workers", type=int, default=4,
                        help="进程数（轨迹重建/评估并行）")
    parser.add_argument("--batch_mmsi", type=int, default=500,
                        help="每批提交的MMSI分组数")
    parser.add_argument("--neighbor_radius_m", type=float, default=2500.0,
                        help="CPA近邻半径（米）")

    args = parser.parse_args()

    print_system_info()

    try:
        # 验证输入文件
        ais_file, ship_info_file, enrich_info_file = validate_input_files(
            args.ais_file, args.ship_info, args.enrich_info)

        # 设置输出目录
        setup_directories(args.output_dir)

        # 预处理
        preprocess_result = run_preprocessing(
            ais_file, ship_info_file, enrich_info_file, args.output_dir,
            engine=args.engine, workers=args.workers, batch_mmsi=args.batch_mmsi,
            use_checkpoints=not args.no_checkpoints
        )

        # 风险评估
        assessment_results = run_risk_assessment(
            preprocess_result, args.output_dir,
            workers=args.workers, neighbor_radius_m=args.neighbor_radius_m
        )

        if not assessment_results:
            print("❌ 风险评估失败或无可评估通道，程序退出")
            return 1

        # 生成报告
        if not args.no_viz:
            generate_reports(assessment_results, args.output_dir)

        # 输出结果摘要
        print("\n" + "=" * 70)
        print("✅ 风险评估完成！")
        print("=" * 70)
        print(f"输出目录: {args.output_dir}")
        print(f"评估通道数: {len(assessment_results)}")

        for cname, d in assessment_results.items():
            avg = d["summary"]["statistics"]["average_safety_score"]
            name = d["info"]["name"]
            print(f"- {name}: 平均安全评分 {avg:.1f}")

        print(f"\n报告文件位于: {os.path.join(args.output_dir, 'reports')}")
        print(f"可视化图表位于: {os.path.join(args.output_dir, 'visualizations')}")
        print(f"检查点文件位于: {os.path.join(args.output_dir, 'checkpoints')}")

        return 0

    except KeyboardInterrupt:
        print("\n⚠️ 用户中断程序执行")
        return 1
    except Exception as e:
        print(f"\n❌ 程序执行错误: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())