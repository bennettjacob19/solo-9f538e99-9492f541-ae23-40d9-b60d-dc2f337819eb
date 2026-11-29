"""换工况试车标定：采样段留存、双额度受理、撤销与现场试推理。

设备换工况后，巡检员一次上传最多 MAX_FILES 个试车 CSV，每个文件是一段
1~128 行的 8 路读数（限 ±10，无标签）。每段可选择两种留存形式：

  raw   原始读数：留存 (n, 8) 的 float64 数组，重算标定统计需重读 n 行；
  stats 标定统计：只留存一阶/二阶充分统计 sum(x) 与 sum(x xᵀ)（float64），
        任意权重下都能解析地重算首层输出统计，无需重读原始行。

两项额度在上传时设置，整组原子受理（两项都放得下才启用新组，否则沿用原组）：

  留存额度     按 float64 数组实际字节计（raw 段 n*8*8 字节；stats 段 576 字节）；
  重算额度     重算一次标定统计按重读的原始行计（raw 段计 n 行，stats 段计 0 行）。

任一段可撤销，余段继续生效；全部撤销后提示重新标定。现场试推理以受理时的
有效采样段与最新提交权重为准：合并各段得到首层输出的均值与总体方差作为
BatchNorm 统计做预测；该合并结果与"把有效读数拼在一起现算"在浮点误差内
一致（stats 段的解析式与逐行计算在实数域严格相等，仅有 float64 累加顺序
带来的 ULP 级差异）。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, replace

import numpy as np

from . import engine

MAX_FILES = 6
MIN_ROWS = 1
MAX_ROWS = 128
N_FEATURES = 8
ABS_LIMIT = 10.0
KINDS = ("raw", "stats")


class CalibrationError(ValueError):
    """试车标定相关错误（解析、校验、额度、撤销、推理）。"""

    def __init__(self, message: str, detail: dict | None = None):
        super().__init__(message)
        self.detail = detail or {}


def parse_csv_text(name: str, text: str) -> np.ndarray:
    """解析并校验一段试车 CSV，返回 (n, 8) 的 float64 数组。"""
    rows: list[list[float]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != N_FEATURES:
            raise CalibrationError(
                f"{name} 第 {lineno} 行应为 {N_FEATURES} 列八路读数"
                f"（无需标签），实得 {len(parts)} 列")
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            raise CalibrationError(f"{name} 第 {lineno} 行含非数值内容")
        rows.append(vals)
    if not (MIN_ROWS <= len(rows) <= MAX_ROWS):
        raise CalibrationError(
            f"{name} 行数 {len(rows)} 不在 {MIN_ROWS}~{MAX_ROWS} 之间")
    arr = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise CalibrationError(f"{name} 含非有限数值（NaN/Inf）")
    if float(np.abs(arr).max()) > ABS_LIMIT:
        raise CalibrationError(f"{name} 读数超出 ±{ABS_LIMIT:g} 范围")
    return arr


@dataclass(frozen=True)
class Segment:
    """一段试车采样（创建后不原地修改；撤销以墓碑副本替换，保证在途
    推理持有的快照不受并发撤销影响）。"""
    seg_id: int
    name: str
    rows: int
    kind: str                      # "raw" | "stats"
    raw: np.ndarray | None         # kind=raw 时为 (n, 8) float64
    sum_x: np.ndarray | None       # kind=stats 时为 (8,) 一阶和
    sum_xx: np.ndarray | None      # kind=stats 时为 (8, 8) 二阶和
    valid: bool = True

    def retained_bytes(self) -> int:
        """留存按 float64 数组实际字节计；已撤销段已释放，计 0。"""
        if not self.valid:
            return 0
        if self.kind == "raw":
            return int(self.raw.nbytes)
        return int(self.sum_x.nbytes + self.sum_xx.nbytes)

    def recompute_rows(self) -> int:
        """重算一次标定统计需重读的原始行数（stats 段解析重算，计 0）。"""
        if not self.valid or self.kind != "raw":
            return 0
        return self.rows

    def mean_row(self) -> np.ndarray:
        """本段读数均值（两种留存形式都可得，用作缺省推理输入）。"""
        if self.kind == "raw":
            return self.raw.mean(axis=0)
        return self.sum_x / self.rows


def merged_bn_statistics(params: engine.Params, segments: list[Segment]):
    """合并各有效段，得到首层输出 z1 在这套权重下的均值与总体方差。

    返回 (mu, var, rows_reread, n_rows)。与把有效读数拼接后调用
    engine.bn_statistics 的结果在浮点误差内一致。
    """
    n_hidden = params.W1.shape[1]
    sum_z = np.zeros(n_hidden)
    sum_z2 = np.zeros(n_hidden)
    n_total = 0
    rows_reread = 0
    W1, b1 = params.W1, params.b1
    for seg in segments:
        n = seg.rows
        if seg.kind == "raw":
            z1 = seg.raw @ W1 + b1            # 重读原始行
            sum_z += z1.sum(axis=0)
            sum_z2 += (z1 * z1).sum(axis=0)
            rows_reread += n
        else:
            # 由留存的充分统计随权重解析重算，不重读原始行：
            #   Σ z1      = Σx·W1 + n·b1
            #   Σ z1⊙z1   = diag(W1ᵀ Σxxᵀ W1) + 2·b1⊙(Σx·W1) + n·b1⊙b1
            sx_w = seg.sum_x @ W1
            sum_z += sx_w + n * b1
            sxx_w = seg.sum_xx @ W1
            sum_z2 += ((W1 * sxx_w).sum(axis=0)
                       + 2.0 * b1 * sx_w + n * b1 * b1)
        n_total += n
    mu = sum_z / n_total
    var = sum_z2 / n_total - mu * mu          # 总体（有偏 1/N）方差
    return mu, var, rows_reread, n_total


class CalibrationStore:
    """当前生效的试车采样段组及其两项额度（线程安全）。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._segments: list[Segment] = []
        self._next_id = 1
        self.retention_limit_bytes = 0
        self.recompute_limit_rows = 0
        self.last_infer: dict | None = None

    # -------------------------------------------------------- 上传受理
    def accept_group(self, files: list[tuple[str, np.ndarray]],
                     kinds: list[str], retention_limit_bytes: int,
                     recompute_limit_rows: int) -> dict:
        """整组原子受理：两项额度内能接纳才启用新组，否则沿用原组。"""
        if not (1 <= len(files) <= MAX_FILES):
            raise CalibrationError(
                f"一次上传 1~{MAX_FILES} 个试车 CSV，实得 {len(files)} 个")
        if len(kinds) != len(files):
            raise CalibrationError("留存形式数量与文件数量不一致")
        for k in kinds:
            if k not in KINDS:
                raise CalibrationError(f"未知留存形式 {k!r}，应为 raw/stats")
        if retention_limit_bytes < 0 or recompute_limit_rows < 0:
            raise CalibrationError("两项额度都不能为负")

        segments: list[Segment] = []
        with self._lock:
            for (name, arr), kind in zip(files, kinds):
                if kind == "raw":
                    seg = Segment(self._next_id, name, int(arr.shape[0]),
                                  "raw", raw=arr, sum_x=None, sum_xx=None)
                else:
                    seg = Segment(self._next_id, name, int(arr.shape[0]),
                                  "stats", raw=None, sum_x=arr.sum(axis=0),
                                  sum_xx=arr.T @ arr)
                self._next_id += 1
                segments.append(seg)

            need_bytes = sum(s.retained_bytes() for s in segments)
            need_rows = sum(s.recompute_rows() for s in segments)
            if (need_bytes > retention_limit_bytes
                    or need_rows > recompute_limit_rows):
                raise CalibrationError(
                    "整组超出额度，未启用新组、沿用原组",
                    detail={"retained_bytes": need_bytes,
                            "retention_limit_bytes": retention_limit_bytes,
                            "recompute_rows": need_rows,
                            "recompute_limit_rows": recompute_limit_rows})
            self._segments = segments
            self.retention_limit_bytes = retention_limit_bytes
            self.recompute_limit_rows = recompute_limit_rows
            self.last_infer = None
        return self.status()

    # ------------------------------------------------------------ 撤销
    def revoke(self, seg_id: int) -> dict:
        """撤销一段：释放其留存数组（以墓碑副本替换），余段继续生效。"""
        with self._lock:
            idx = next((i for i, s in enumerate(self._segments)
                        if s.seg_id == seg_id), None)
            if idx is None:
                raise CalibrationError(f"采样段 {seg_id} 不存在")
            if not self._segments[idx].valid:
                raise CalibrationError(f"采样段 {seg_id} 已撤销")
            tomb = replace(self._segments[idx], valid=False,
                           raw=None, sum_x=None, sum_xx=None)
            self._segments = [tomb if i == idx else s
                              for i, s in enumerate(self._segments)]
        return self.status()

    def valid_segments(self) -> list[Segment]:
        with self._lock:
            return [s for s in self._segments if s.valid]

    # -------------------------------------------------------- 现场试推理
    def infer(self, params: engine.Params, step: int, digest: str,
              features: np.ndarray | None = None) -> dict:
        """以受理时的有效采样段与最新提交权重做现场试推理。

        BN 统计取有效读数在这套权重下的首层输出均值与总体方差；
        无需等待训练结束（调用方传入的是提交态快照）。
        """
        segs = self.valid_segments()
        if not segs:
            raise CalibrationError(
                "无有效采样段（全部已撤销或尚未上传），请重新上传试车 "
                "CSV 完成标定")
        mu, var, rows_reread, n_rows = merged_bn_statistics(params, segs)
        if features is None:
            x = np.stack([s.mean_row() for s in segs])
            input_desc = "各有效段均值行"
        else:
            x = features
            input_desc = "调用方特征行"
        pred = engine.predict_with_bn(params, x, mu, var)
        retained = sum(s.retained_bytes() for s in segs)
        result = {
            "step_used": step,
            "committed_digest": digest,
            "bn_source": "calibration",
            "n_valid_segments": len(segs),
            "n_valid_rows": n_rows,
            "retained_bytes": retained,
            "rows_reread": rows_reread,
            "recompute_limit_rows": self.recompute_limit_rows,
            "input_desc": input_desc,
            "bn_mean": mu.tolist(),
            "bn_var": var.tolist(),
            "input": x.tolist(),
            "prediction": pred.tolist(),
        }
        with self._lock:
            self.last_infer = {
                "step_used": step,
                "n_valid_segments": len(segs),
                "n_valid_rows": n_rows,
                "retained_bytes": retained,
                "rows_reread": rows_reread,
                "input_desc": input_desc,
                "n_input_rows": int(x.shape[0]),
            }
        return result

    # ------------------------------------------------------------ 状态
    def status(self) -> dict:
        with self._lock:
            segs = list(self._segments)
            valid = [s for s in segs if s.valid]
            return {
                "segments": [{
                    "seg_id": s.seg_id,
                    "name": s.name,
                    "rows": s.rows,
                    "kind": s.kind,
                    "valid": s.valid,
                    "retained_bytes": s.retained_bytes(),
                    "recompute_rows": s.recompute_rows(),
                } for s in segs],
                "n_segments": len(segs),
                "n_valid": len(valid),
                "retained_bytes": sum(s.retained_bytes() for s in valid),
                "retention_limit_bytes": self.retention_limit_bytes,
                "recompute_rows": sum(s.recompute_rows() for s in valid),
                "recompute_limit_rows": self.recompute_limit_rows,
                "needs_recalibration": len(valid) == 0,
                "last_infer": self.last_infer,
            }
