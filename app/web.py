"""Flask 训练页：提交训练配置、暂停/继续、网页试推理、整批对照、试车标定。"""
from __future__ import annotations

import copy

import numpy as np
from flask import Flask, jsonify, render_template, request

from . import engine
from .calibration import (MAX_FILES, N_FEATURES, CalibrationError,
                          parse_csv_text)
from .data import X, Y
from .state import RunConfig, manager

app = Flask(__name__)


def _int_field(name: str, default=None, minimum=None, maximum=None):
    raw = request.json.get(name, default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError("%s 必须是整数" % name)
    if minimum is not None and value < minimum:
        raise ValueError("%s 不能小于 %s" % (name, minimum))
    if maximum is not None and value > maximum:
        raise ValueError("%s 不能大于 %s" % (name, maximum))
    return value


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    snap = manager.snapshot()
    snap["dataset_preview"] = {
        "x_head": X[:3].round(3).tolist(),
        "y_head": Y[:3].round(3).tolist(),
    }
    return jsonify(snap)


@app.post("/api/train/start")
def train_start():
    try:
        cfg = RunConfig(
            mb_size=_int_field("mb_size", minimum=1, maximum=X.shape[0]),
            lr=float(request.json.get("lr", 0.05)),
            steps=_int_field("steps", default=1, minimum=1, maximum=500),
            mem_budget=_int_field("mem_budget", minimum=0,
                                  maximum=X.shape[0]),
            disk_budget=_int_field("disk_budget", minimum=0,
                                   maximum=10 * X.shape[0]),
            recompute_budget=_int_field("recompute_budget", minimum=0,
                                        maximum=10 * X.shape[0]),
            fail_next_write=bool(request.json.get("fail_next_write", False)),
            fail_next_read=bool(request.json.get("fail_next_read", False)),
        )
        manager.start(cfg)
    except (ValueError, RuntimeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "status": manager.snapshot()})


@app.post("/api/train/pause")
def train_pause():
    manager.request_pause()
    return jsonify({"ok": True, "status": manager.snapshot()})


@app.post("/api/train/resume")
def train_resume():
    manager.resume()
    return jsonify({"ok": True, "status": manager.snapshot()})


@app.post("/api/train/stop")
def train_stop():
    manager.stop()
    return jsonify({"ok": True, "status": manager.snapshot()})


@app.post("/api/fault")
def inject_fault():
    if not manager.running:
        return jsonify({"ok": False,
                        "error": "训练未运行，无法注入暂存故障"}), 400
    payload = request.json or {}
    manager.arm_fault(bool(payload.get("fail_next_write", False)),
                      bool(payload.get("fail_next_read", False)))
    return jsonify({"ok": True})


@app.post("/api/infer")
def infer():
    payload = request.json or {}
    if "features" in payload:
        try:
            rows = np.asarray(payload["features"], dtype=np.float64)
        except Exception as exc:  # noqa: BLE001
            return jsonify({"ok": False, "error": str(exc)}), 400
        if rows.ndim == 1:
            rows = rows[None, :]
        if rows.shape[1] != X.shape[1]:
            return jsonify({"ok": False,
                            "error": "特征维度应为 %d" % X.shape[1]}), 400
    else:
        # 默认用数据集中的前 3 行
        rows = X[:3].copy()
    pred, step = manager.infer(rows)
    return jsonify({
        "ok": True,
        "step_used": step,
        "input": rows.round(4).tolist(),
        "prediction": pred.round(6).tolist(),
    })


@app.post("/api/reference/full_batch")
def full_batch_reference():
    """在当前提交态的独立副本上跑一次整批 SGD，作为对照基准（不改变提交态）。"""
    if manager.running:
        return jsonify({"ok": False,
                        "error": "训练进行中，请暂停或停止后再运行对照"}), 400
    lr = float((request.json or {}).get("lr", 0.05))
    ref = manager.committed.clone()
    before_digest = manager.committed.digest()
    usage = engine.full_batch_step(ref, X, Y, lr)
    return jsonify({
        "ok": True,
        "loss": usage.loss,
        "reference_digest": ref.digest(),
        "committed_digest": before_digest,
        "params": ref.as_dict(),
        "mem_peak_rows": usage.mem_peak_rows,
    })


@app.post("/api/reset")
def reset():
    if manager.running:
        return jsonify({"ok": False, "error": "训练进行中，无法重置"}), 400
    manager.committed = engine.Params.init(X.shape[1], 16, Y.shape[1])
    manager.step = 0
    manager.history.clear()
    manager.loss_log.clear()
    manager.last_usage = None
    manager.last_error = None
    manager.last_failed_usage = None
    manager.phase = "idle"
    manager.progress = "已重置为初始权重"
    return jsonify({"ok": True, "status": manager.snapshot()})


# ---------------------------------------------------------- 试车标定
@app.post("/api/calibration/upload")
def calibration_upload():
    """一次上传 1~6 个试车 CSV（multipart），两项额度内整组原子受理。"""
    files = request.files.getlist("files")
    if not files:
        return jsonify({"ok": False, "error": "未收到试车 CSV 文件"}), 400
    if len(files) > MAX_FILES:
        return jsonify({"ok": False,
                        "error": f"一次最多上传 {MAX_FILES} 个试车 CSV"}), 400
    modes = [m.strip() for m in
             str(request.form.get("modes", "raw")).split(",") if m.strip()]
    if len(modes) == 1 and len(files) > 1:
        modes = modes * len(files)
    try:
        retention_limit = int(request.form.get("retention_limit_bytes", ""))
        recompute_limit = int(request.form.get("recompute_limit_rows", ""))
    except ValueError:
        return jsonify({"ok": False,
                        "error": "留存/重算两项额度必须是整数"}), 400
    if not (0 <= retention_limit <= 1 << 24):
        return jsonify({"ok": False, "error": "留存额度超出允许范围"}), 400
    if not (0 <= recompute_limit <= 1 << 20):
        return jsonify({"ok": False, "error": "重算额度超出允许范围"}), 400
    parsed = []
    try:
        for i, f in enumerate(files):
            name = f.filename or f"file{i}.csv"
            text = f.read().decode("utf-8-sig")
            parsed.append((name, parse_csv_text(name, text)))
        st = manager.calibration.accept_group(
            parsed, modes, retention_limit, recompute_limit)
    except CalibrationError as exc:
        return jsonify({"ok": False, "error": str(exc),
                        "detail": exc.detail}), 400
    return jsonify({"ok": True, "calibration": st})


@app.post("/api/calibration/revoke")
def calibration_revoke():
    try:
        seg_id = int((request.json or {}).get("seg_id"))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "seg_id 必须是整数"}), 400
    try:
        st = manager.calibration.revoke(seg_id)
    except CalibrationError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "calibration": st})


@app.post("/api/calibration/infer")
def calibration_infer():
    """现场试推理：有效采样段的标定统计作 BN + 最新提交权重。

    无需等待训练结束；普通试推理（/api/infer）仍用训练运行统计。
    """
    payload = request.json or {}
    features = None
    if payload.get("features") is not None:
        try:
            rows = np.asarray(payload["features"], dtype=np.float64)
        except Exception as exc:  # noqa: BLE001
            return jsonify({"ok": False, "error": str(exc)}), 400
        if rows.ndim == 1:
            rows = rows[None, :]
        if rows.ndim != 2 or rows.shape[1] != N_FEATURES:
            return jsonify({"ok": False,
                            "error": "特征维度应为 %d" % N_FEATURES}), 400
        if rows.shape[0] < 1:
            return jsonify({"ok": False, "error": "至少需要 1 行特征"}), 400
        features = rows
    snap, step, digest = manager.committed_snapshot()
    try:
        result = manager.calibration.infer(snap, step, digest, features)
    except CalibrationError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, **result})


def main() -> None:
    app.run(host="0.0.0.0", port=8000, threaded=True)


if __name__ == "__main__":
    main()
