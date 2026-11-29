"""端到端核对脚本（不依赖网络服务，直接调用引擎与 Flask test client）。

覆盖：
  1. 样例核对：数据集形状、确定性、单步前向可复现；
  2. 整批对照：多种微批切分/策略下，更新后权重与 BN 运行统计与整批
     SGD 在浮点误差内一致（逐张量 allclose + 最大相对/绝对误差）；
  3. 暂停期间推理：暂停在微批边界，推理始终使用最近完整提交的权重；
  4. 预算超限回滚：权重、运行统计、步数保持原样；
  5. 模拟暂存读/写失败回滚：同上；
  6. HTTP 层冒烟：Flask test client 跑通提交/暂停/继续/推理/对照；
  7. 试车 CSV 解析与校验（行数/列数/±10/非数值/文件数/留存形式）；
  8. 双额度原子受理：两项额度内启用新组，超额沿用原组；
  9. 标定统计等价：混合留存组的合并 BN 统计与"拼接现算"浮点一致；
 10. 撤段：余段继续生效，全部撤销后提示重新标定；
 11. 撤段后换权重：训练提交/重置后，现场推理仍与拼接现算一致；
 12. 现场试推理无需等训练结束；
 13. 试车标定 HTTP 层冒烟（multipart 上传/撤销/现场推理）。
"""
from __future__ import annotations

import io
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import engine  # noqa: E402
from app.calibration import (CalibrationError, CalibrationStore,  # noqa: E402
                             merged_bn_statistics, parse_csv_text)
from app.data import X, Y  # noqa: E402
from app.scratch import ScratchDisk  # noqa: E402
from app.state import RunConfig, TrainingManager  # noqa: E402
from app.web import app  # noqa: E402

RTOL, ATOL = 1e-9, 1e-12
PASS, FAIL = "✅ PASS", "❌ FAIL"
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"{PASS if ok else FAIL}  {name}" + (f"  — {detail}" if detail else ""))


def wait_idle(mgr, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline and mgr.running:
        time.sleep(0.02)


def compare_params(tag: str, a: engine.Params, b: engine.Params) -> bool:
    ok_all = True
    for key in ("W1", "b1", "gamma", "beta", "W2", "b2",
                "running_mean", "running_var"):
        va, vb = getattr(a, key), getattr(b, key)
        close = np.allclose(va, vb, rtol=RTOL, atol=ATOL)
        max_abs = float(np.max(np.abs(va - vb)))
        denom = np.maximum(np.abs(vb), 1e-30)
        max_rel = float(np.max(np.abs(va - vb) / denom))
        ok_all &= close
        print(f"    {tag}.{key:13s} allclose={close} "
              f"max_abs={max_abs:.3e} max_rel={max_rel:.3e}")
    return ok_all


# ----------------------------------------------------------- 1. 样例核对
def test_dataset():
    print("\n== 1. 内置传感器回归数据样例核对 ==")
    check("数据集形状 X=(128,8), Y=(128,2)",
          X.shape == (128, 8) and Y.shape == (128, 2), str(X.shape + Y.shape))
    from app.data import make_dataset
    x2, y2 = make_dataset()
    check("数据集确定性生成（同种子完全一致）",
          np.array_equal(X, x2) and np.array_equal(Y, y2))
    check("数据无 NaN/Inf",
          np.isfinite(X).all() and np.isfinite(Y).all())
    p = engine.Params.init(8, 16, 2)
    mu, var = engine.bn_statistics(X @ p.W1 + p.b1)
    pred1, _ = engine.forward(p, X[:5], mu, var)
    pred2, _ = engine.forward(p, X[:5], mu, var)
    check("同参数前向可复现", np.array_equal(pred1, pred2))
    check("推理输出形状", engine.inference(p, X[:3]).shape == (3, 2))


# ---------------------------------------------------- 2. 微批 vs 整批对照
def run_engine_step(mb_sizes, mem_b, disk_b, recomp_b,
                    faults=(False, False)):
    p = engine.Params.init(8, 16, 2)
    scratch = ScratchDisk()
    scratch.fail_next_write, scratch.fail_next_read = faults
    usage = engine.run_microbatch_step(
        p, X, Y, mb_sizes, lr=0.05,
        mem_budget=mem_b, disk_budget=disk_b,
        recompute_budget=recomp_b, scratch=scratch)
    return p, usage


def test_equivalence():
    print("\n== 2. 整批对照：微批累积 vs 整批 SGD ==")
    ref = engine.Params.init(8, 16, 2)
    ref_usage = engine.full_batch_step(ref, X, Y, lr=0.05)
    cases = [
        ("全内存 (mb=16, mem=128)", [16] * 8, 128, 0, 0),
        ("全内存 (mb=32, mem=128)", [32] * 4, 128, 0, 0),
        ("全写盘 (mb=16, disk=128)", [16] * 8, 0, 128, 0),
        ("全重算 (mb=16, recomp=128)", [16] * 8, 0, 0, 128),
        ("混合 (16/16/... , mem=48 disk=48 recomp=32)",
         [16] * 8, 48, 48, 32),
        ("不等分微批 (40,40,48) 全内存", [40, 40, 48], 128, 0, 0),
        ("单微批=整批", [128], 128, 0, 0),
        ("小微批 mb=7（含尾批 2 行）", engine.split_minibatches(128, 7),
         128, 0, 0),
    ]
    for tag, sizes, mem_b, disk_b, recomp_b in cases:
        p, usage = run_engine_step(sizes, mem_b, disk_b, recomp_b)
        ok = compare_params(tag, p, ref)
        check(f"数值一致：{tag}", ok,
              f"loss 引擎={usage.loss:.10e} 整批={ref_usage.loss:.10e} "
              f"(差 {abs(usage.loss-ref_usage.loss):.2e})")

    # 连续多步：每步都与整批路径逐步对照
    print("\n  -- 连续 5 步更新对照（mb=16，混合策略）--")
    pe = engine.Params.init(8, 16, 2)
    pr = engine.Params.init(8, 16, 2)
    multi_ok = True
    for k in range(5):
        sc = ScratchDisk()
        ue = engine.run_microbatch_step(pe, X, Y, [16] * 8, 0.05,
                                        32, 48, 48, sc)
        ur = engine.full_batch_step(pr, X, Y, 0.05)
        step_ok = all(np.allclose(getattr(pe, k_), getattr(pr, k_),
                                  rtol=RTOL, atol=ATOL)
                      for k_ in ("W1", "b1", "gamma", "beta", "W2", "b2",
                                 "running_mean", "running_var"))
        multi_ok &= step_ok
        print(f"    step {k+1}: allclose={step_ok} "
              f"loss 引擎={ue.loss:.6e} 整批={ur.loss:.6e}")
    check("连续 5 步权重与运行统计始终一致", multi_ok)


def test_usage_metering():
    print("\n== 2b. 实际用量计量核对（按样本行）==")
    _, u = run_engine_step([16] * 8, 128, 0, 0)
    check("全内存：峰值128/写盘0/重算0",
          (u.mem_peak_rows, u.scratch_write_rows,
           u.recompute_rows) == (128, 0, 0),
          f"({u.mem_peak_rows},{u.scratch_write_rows},{u.recompute_rows})")
    _, u = run_engine_step([16] * 8, 0, 128, 0)
    check("全写盘：峰值16/写盘128/读盘128/重算0",
          (u.mem_peak_rows, u.scratch_write_rows,
           u.scratch_read_rows, u.recompute_rows) == (16, 128, 128, 0),
          f"({u.mem_peak_rows},{u.scratch_write_rows},"
          f"{u.scratch_read_rows},{u.recompute_rows})")
    _, u = run_engine_step([16] * 8, 0, 0, 128)
    check("全重算：峰值16/写盘0/重算128",
          (u.mem_peak_rows, u.scratch_write_rows,
           u.recompute_rows) == (16, 0, 128),
          f"({u.mem_peak_rows},{u.scratch_write_rows},{u.recompute_rows})")
    _, u = run_engine_step([16] * 8, 48, 48, 32)
    counts = u.strategy_counts
    check("混合：策略计数 3/3/2 且写盘48、重算32",
          counts == {"memory": 3, "disk": 3, "recompute": 2}
          and u.scratch_write_rows == 48 and u.recompute_rows == 32
          and u.mem_peak_rows == 48, str(counts))


# ----------------------------------------------------- 3. 预算超限回滚
def test_budget_rollback():
    print("\n== 3. 预算超限 -> 权重/统计/步数保持原样 ==")
    mgr = TrainingManager()
    before = mgr.committed.clone()
    before_step = mgr.step
    cfg = RunConfig(mb_size=16, lr=0.05, steps=1,
                    mem_budget=40, disk_budget=40, recompute_budget=40)
    mgr.start(cfg)
    wait_idle(mgr)
    check("预算不足时线程结束且标记失败",
          mgr.last_error is not None and "预算" in mgr.last_error,
          mgr.last_error or "")
    unchanged = all(np.array_equal(getattr(mgr.committed, k),
                                   getattr(before, k))
                    for k in before.__dict__)
    check("提交态逐字节未变", unchanged)
    check("步数保持 %d" % before_step, mgr.step == before_step)

    # 预算恰好够用 -> 成功且实际用量不超过预算
    cfg2 = RunConfig(mb_size=16, lr=0.05, steps=1,
                     mem_budget=48, disk_budget=48, recompute_budget=32)
    mgr.start(cfg2)
    wait_idle(mgr)
    u = mgr.last_usage
    check("同配置放宽预算后成功提交，步数+1",
          mgr.step == 1 and u is not None and mgr.last_error is None)
    check("实际用量均在预算内",
          u["mem_peak_rows"] <= 48 and u["scratch_write_rows"] <= 48
          and u["recompute_rows"] <= 32, str(u))


# ------------------------------------------------ 4. 暂存故障注入回滚
def test_scratch_faults():
    print("\n== 4. 模拟暂存读/写失败 -> 回滚 ==")
    for kind, faults in (("写失败", (True, False)), ("读失败", (False, True))):
        mgr = TrainingManager()
        before = mgr.committed.clone()
        cfg = RunConfig(mb_size=16, lr=0.05, steps=1,
                        mem_budget=0, disk_budget=128, recompute_budget=0,
                        fail_next_write=faults[0],
                        fail_next_read=faults[1])
        mgr.start(cfg)
        wait_idle(mgr)
        unchanged = all(np.array_equal(getattr(mgr.committed, k),
                                       getattr(before, k))
                        for k in before.__dict__)
        check(f"{kind}：报错且提交态不变、步数为0",
              mgr.last_error is not None and unchanged and mgr.step == 0,
                  mgr.last_error or "")
        # 故障是一次性的：清除后同样配置可正常完成
        cfg2 = RunConfig(mb_size=16, lr=0.05, steps=1,
                         mem_budget=0, disk_budget=128, recompute_budget=0)
        mgr2 = TrainingManager()
        mgr2.start(cfg2)
        wait_idle(mgr2)
        check(f"{kind}后无新故障时训练正常提交",
              mgr2.step == 1 and mgr2.last_error is None)


# --------------------------------------------- 5. 暂停/继续 + 暂停期推理
def test_pause_inference():
    print("\n== 5. 暂停期间推理只使用最近完整提交的权重 ==")
    mgr = TrainingManager()
    # 小微批 -> 微批边界多；配合节流，暂停请求可稳定落在步执行期间
    cfg = RunConfig(mb_size=4, lr=0.05, steps=3,
                    mem_budget=128, disk_budget=0, recompute_budget=0)
    mgr.start(cfg)
    mgr.request_pause()
    deadline = time.time() + 5
    while time.time() < deadline and not mgr.paused:
        time.sleep(0.01)
    check("训练进入暂停态", mgr.running and mgr.paused)

    digest_before = mgr.committed.digest()
    step_before = mgr.step
    preds, step_used = mgr.infer(X[:4])
    check("暂停期推理可用且使用提交步数 0",
          step_used == 0 and preds.shape == (4, 2))
    # 用提交态直接算一遍，确认推理结果确实来自提交权重
    expect = engine.inference(mgr.committed, X[:4])
    check("推理结果与提交权重直接计算逐元素相等",
          np.array_equal(preds, expect))
    time.sleep(0.3)
    check("暂停期间步数与权重摘要不变",
          mgr.step == step_before
          and mgr.committed.digest() == digest_before)

    mgr.resume()
    deadline = time.time() + 10
    while time.time() < deadline and mgr.running:
        # 再次暂停在第 2 步执行期间（step 已为 1、新步尚未提交）
        if mgr.step == 1 and not mgr.paused and mgr.phase != "committed":
            mgr.request_pause()
            pause_deadline = time.time() + 3
            while time.time() < pause_deadline and not mgr.paused:
                time.sleep(0.005)
            if mgr.paused:
                break
        time.sleep(0.005)
    check("可在第 2 步边界再次暂停", mgr.paused and mgr.step == 1)
    check("可在第 2 步边界再次暂停", mgr.paused and mgr.step == 1)
    preds2, step_used2 = mgr.infer(X[:4])
    check("再次暂停时推理使用第 1 次提交的权重",
          step_used2 == 1
          and np.array_equal(preds2, engine.inference(mgr.committed, X[:4])))
    mgr.resume()
    wait_idle(mgr)
    check("继续后 3 步全部提交", mgr.step == 3 and not mgr.running)
    preds3, step_used3 = mgr.infer(X[:4])
    check("完成后推理使用第 3 次提交的权重", step_used3 == 3)


# ------------------------------------------------------------- 6. HTTP

def test_http():
    print("\n== 6. Flask HTTP 层冒烟（test client）==")
    mgr = TrainingManager()
    from app.web import manager as web_mgr
    # 直接复用同一单例做断言
    client = app.test_client()
    r = client.get("/api/status")
    check("GET /api/status 200", r.status_code == 200
          and r.get_json()["n_samples"] == 128)
    r = client.post("/api/train/start", json={
        "mb_size": 16, "lr": 0.05, "steps": 1,
        "mem_budget": 48, "disk_budget": 48, "recompute_budget": 32})
    check("POST 启动训练", r.status_code == 200 and r.get_json()["ok"])
    client.post("/api/train/pause")
    time.sleep(0.2)
    r = client.post("/api/infer", json={})
    body = r.get_json()
    check("暂停期 HTTP 推理返回 3 行预测且标注提交步数",
          r.status_code == 200 and body["ok"]
          and len(body["prediction"]) == 3 and "step_used" in body)
    client.post("/api/train/resume")
    wait_idle(web_mgr)
    check("HTTP 训练完成并提交 1 步", web_mgr.step == 1)
    r = client.post("/api/reference/full_batch", json={"lr": 0.05})
    ref_body = r.get_json()
    check("整批参照接口可用且不改提交态",
          ref_body["ok"]
          and ref_body["committed_digest"] == web_mgr.committed.digest())
    r = client.post("/api/train/start", json={
        "mb_size": 16, "mem_budget": 1, "disk_budget": 1,
        "recompute_budget": 1, "lr": 0.05, "steps": 1})
    check("超预算请求被接受但异步失败回滚", r.get_json()["ok"])
    wait_idle(web_mgr)
    check("HTTP 回滚后步数仍为 1",
          web_mgr.step == 1 and web_mgr.last_error is not None)
    r = client.post("/api/reset")
    check("重置接口恢复初始状态",
          r.get_json()["ok"] and web_mgr.step == 0)


# ------------------------------------------------- 7~13. 试车标定（换工况）
def make_csv(rng: np.random.Generator, n: int, scale: float = 2.0):
    """生成一段确定性试车 CSV；返回 (解析回读数组, 文本)。"""
    arr = np.clip(rng.normal(0.0, scale, size=(n, 8)), -9.5, 9.5)
    text = "\n".join(",".join(f"{v:.6f}" for v in row) for row in arr)
    parsed = np.array([[float(x) for x in line.split(",")]
                       for line in text.splitlines()], dtype=np.float64)
    return parsed, text


def reference_calibration(params: engine.Params, arrays: list[np.ndarray],
                          feats: np.ndarray):
    """把有效读数拼在一起现算 BN 统计并预测（对照基准）。"""
    xcat = np.concatenate(arrays, axis=0)
    z1 = xcat @ params.W1 + params.b1
    mu = z1.mean(axis=0)
    var = (z1 * z1).mean(axis=0) - mu * mu
    pred = engine.predict_with_bn(params, feats, mu, var)
    return mu, var, pred


def test_csv_validation():
    print("\n== 7. 试车 CSV 解析与校验 ==")
    rng = np.random.default_rng(2026)
    arr, text = make_csv(rng, 40)
    got = parse_csv_text("ok.csv", text)
    check("合法 CSV 解析为 (40,8) float64",
          got.shape == (40, 8) and got.dtype == np.float64
          and np.array_equal(got, arr))
    edge = "\n".join([",".join(["10"] + ["0"] * 7),
                      ",".join(["-10"] + ["0"] * 7)])
    check("边界读数 ±10 可受理", parse_csv_text("edge.csv", edge).shape == (2, 8))
    bad_cases = [
        ("空文件（0 行）", "", "行数"),
        ("129 行", "\n".join(",".join(["0"] * 8) for _ in range(129)), "行数"),
        ("7 列", ",".join(["0"] * 7), "列"),
        ("9 列（带标签）", ",".join(["0"] * 9), "列"),
        ("读数 10.5 超限", ",".join(["10.5"] + ["0"] * 7), "±10"),
        ("非数值", ",".join(["abc"] + ["0"] * 7), "非数值"),
        ("NaN", ",".join(["nan"] + ["0"] * 7), "非有限"),
    ]
    for tag, content, kw in bad_cases:
        try:
            parse_csv_text("bad.csv", content)
            check(f"拒绝{tag}", False, "未报错")
        except CalibrationError as exc:
            check(f"拒绝{tag}", kw in str(exc), str(exc))
    # 文件数量与留存形式校验
    files = [("f%d.csv" % i, arr) for i in range(7)]
    try:
        CalibrationStore().accept_group(files, ["raw"] * 7, 10**9, 10**9)
        check("拒绝一次 7 个文件", False)
    except CalibrationError as exc:
        check("拒绝一次 7 个文件", "1~6" in str(exc), str(exc))
    try:
        CalibrationStore().accept_group([("a.csv", arr)], ["zip"], 10**9, 10**9)
        check("拒绝未知留存形式", False)
    except CalibrationError as exc:
        check("拒绝未知留存形式", "raw/stats" in str(exc), str(exc))


def test_quota_acceptance():
    print("\n== 8. 双额度原子受理（启用新组 / 沿用原组）==")
    rng = np.random.default_rng(7)
    store = CalibrationStore()
    check("初始状态提示需要标定", store.status()["needs_recalibration"])
    a, _ = make_csv(rng, 40)
    b, _ = make_csv(rng, 60)
    c, _ = make_csv(rng, 30)
    need_bytes = 40 * 64 + 576 + 30 * 64      # raw 40 行 + stats + raw 30 行
    need_rows = 70                             # 仅 raw 段计重读行
    st = store.accept_group([("a.csv", a), ("b.csv", b), ("c.csv", c)],
                            ["raw", "stats", "raw"], need_bytes, need_rows)
    ids_a = [s["seg_id"] for s in st["segments"]]
    check("恰好装满两项额度可受理", st["n_valid"] == 3
          and st["retained_bytes"] == need_bytes
          and st["recompute_rows"] == need_rows,
          f"留存 {st['retained_bytes']}B / 重读 {st['recompute_rows']} 行")
    check("stats 段留存恰为 576 字节（72 个 float64）",
          st["segments"][1]["retained_bytes"] == 576)

    d, _ = make_csv(rng, 50)
    e, _ = make_csv(rng, 50)
    try:
        store.accept_group([("d.csv", d), ("e.csv", e)], ["raw", "raw"],
                           6400 - 1, 100)      # 留存差 1 字节
        check("留存差 1 字节被拒", False)
    except CalibrationError as exc:
        st2 = store.status()
        check("留存差 1 字节被拒且沿用原组",
              "沿用原组" in str(exc)
              and [s["seg_id"] for s in st2["segments"]] == ids_a
              and st2["retained_bytes"] == need_bytes,
              str(exc.detail))
    try:
        store.accept_group([("d.csv", d), ("e.csv", e)], ["raw", "raw"],
                           6400, 99)           # 重算差 1 行
        check("重算差 1 行被拒", False)
    except CalibrationError as exc:
        check("重算差 1 行被拒且沿用原组",
              "沿用原组" in str(exc)
              and [s["seg_id"] for s in store.status()["segments"]] == ids_a)
    st3 = store.accept_group([("d.csv", d), ("e.csv", e)], ["raw", "raw"],
                             6400, 100)
    check("额度足够时整组替换为新组",
          st3["n_valid"] == 2
          and [s["seg_id"] for s in st3["segments"]] != ids_a
          and st3["retained_bytes"] == 6400)


def test_stats_equivalence():
    print("\n== 9. 标定统计与拼接现算一致（混合留存）==")
    rng = np.random.default_rng(11)
    arrays = [make_csv(rng, n)[0] for n in (45, 37, 50, 20)]
    kinds = ["raw", "stats", "stats", "raw"]
    store = CalibrationStore()
    store.accept_group([("s%d.csv" % i, a) for i, a in enumerate(arrays)],
                       kinds, 10**9, 10**9)
    params = engine.Params.init(8, 16, 2)
    engine.full_batch_step(params, X, Y, 0.05)   # 非平凡权重
    mu, var, reread, n_rows = merged_bn_statistics(
        params, store.valid_segments())
    feats = np.concatenate(arrays, axis=0)
    mu_ref, var_ref, pred_ref = reference_calibration(params, arrays, feats)
    check("合并均值与拼接现算一致", np.allclose(mu, mu_ref, rtol=RTOL, atol=ATOL),
          f"max_abs={float(np.max(np.abs(mu - mu_ref))):.3e}")
    check("合并总体方差与拼接现算一致",
          np.allclose(var, var_ref, rtol=RTOL, atol=ATOL),
          f"max_abs={float(np.max(np.abs(var - var_ref))):.3e}")
    check("重读行数=raw 段行数合计（45+20）", reread == 65 and n_rows == 152,
          f"reread={reread} n={n_rows}")
    res = store.infer(params, 7, "digest", feats)
    check("现场推理预测与拼接现算一致",
          np.allclose(np.array(res["prediction"]), pred_ref,
                      rtol=RTOL, atol=ATOL),
          f"max_abs={float(np.max(np.abs(np.array(res['prediction']) - pred_ref))):.3e}")
    check("现场推理回传的 BN 统计与拼接现算一致",
          np.allclose(res["bn_mean"], mu_ref, rtol=RTOL, atol=ATOL)
          and np.allclose(res["bn_var"], var_ref, rtol=RTOL, atol=ATOL))
    check("现场推理计量：留存字节/重读行/步数",
          res["retained_bytes"] == 45 * 64 + 576 * 2 + 20 * 64
          and res["rows_reread"] == 65 and res["step_used"] == 7)

    # 全 stats 组：重读 0 行仍与拼接现算一致
    store2 = CalibrationStore()
    store2.accept_group([("s%d.csv" % i, a) for i, a in enumerate(arrays)],
                        ["stats"] * 4, 10**9, 10**9)
    mu2, var2, reread2, _ = merged_bn_statistics(
        params, store2.valid_segments())
    check("全标定统计组：重读 0 行且统计一致",
          reread2 == 0
          and np.allclose(mu2, mu_ref, rtol=RTOL, atol=ATOL)
          and np.allclose(var2, var_ref, rtol=RTOL, atol=ATOL))


def test_revoke():
    print("\n== 10. 撤段：余段生效，全部撤销提示重新标定 ==")
    rng = np.random.default_rng(13)
    arrays = [make_csv(rng, n)[0] for n in (30, 40, 25)]
    store = CalibrationStore()
    st = store.accept_group([("r%d.csv" % i, a) for i, a in enumerate(arrays)],
                            ["raw", "stats", "raw"], 10**9, 10**9)
    ids = [s["seg_id"] for s in st["segments"]]
    params = engine.Params.init(8, 16, 2)

    st = store.revoke(ids[1])       # 撤销 stats 段
    check("撤销 stats 段后余 2 段生效",
          st["n_valid"] == 2 and not st["segments"][1]["valid"])
    check("撤销后留存字节与重读行同步释放",
          st["retained_bytes"] == 30 * 64 + 25 * 64
          and st["recompute_rows"] == 55, str(st["retained_bytes"]))
    mu, var, reread, _ = merged_bn_statistics(params, store.valid_segments())
    mu_ref, var_ref, _ = reference_calibration(
        params, [arrays[0], arrays[2]], arrays[0])
    check("余段统计与余段拼接现算一致",
          np.allclose(mu, mu_ref, rtol=RTOL, atol=ATOL)
          and np.allclose(var, var_ref, rtol=RTOL, atol=ATOL) and reread == 55)
    try:
        store.revoke(ids[1])
        check("重复撤销被拒", False)
    except CalibrationError as exc:
        check("重复撤销被拒", "已撤销" in str(exc))
    try:
        store.revoke(99999)
        check("撤销不存在段被拒", False)
    except CalibrationError as exc:
        check("撤销不存在段被拒", "不存在" in str(exc))
    store.revoke(ids[0])
    st = store.revoke(ids[2])
    check("全部撤销后提示重新标定", st["needs_recalibration"])
    try:
        store.infer(params, 0, "d")
        check("全部撤销后现场推理报重新标定", False)
    except CalibrationError as exc:
        check("全部撤销后现场推理报重新标定", "标定" in str(exc), str(exc))


def test_revoke_then_reweight():
    print("\n== 11. 撤段后换权重：训练提交/重置后仍与拼接现算一致 ==")
    rng = np.random.default_rng(17)
    arrays = [make_csv(rng, n)[0] for n in (32, 48, 24, 40)]
    kinds = ["raw", "stats", "raw", "stats"]
    mgr = TrainingManager()
    st = mgr.calibration.accept_group(
        [("w%d.csv" % i, a) for i, a in enumerate(arrays)], kinds, 10**9, 10**9)
    ids = [s["seg_id"] for s in st["segments"]]
    feats = np.concatenate(arrays, axis=0)[:12]   # 预测输入取前 12 行

    snap, step0, digest0 = mgr.committed_snapshot()
    res0 = mgr.calibration.infer(snap, step0, digest0, feats)
    _, _, pred_ref0 = reference_calibration(snap, arrays, feats)
    check("初始权重下与 4 段拼接现算一致",
          np.allclose(np.array(res0["prediction"]), pred_ref0,
                      rtol=RTOL, atol=ATOL))

    mgr.calibration.revoke(ids[0])                # 撤销一个 raw 段
    mgr.calibration.revoke(ids[3])                # 撤销一个 stats 段
    remain = [arrays[1], arrays[2]]
    cfg = RunConfig(mb_size=16, lr=0.05, steps=1,
                    mem_budget=128, disk_budget=0, recompute_budget=0)
    mgr.start(cfg)
    wait_idle(mgr)
    check("训练提交 1 步（换权重）", mgr.step == 1 and mgr.last_error is None)
    snap1, step1, digest1 = mgr.committed_snapshot()
    check("提交后权重摘要确实改变", digest1 != digest0)
    res1 = mgr.calibration.infer(snap1, step1, digest1, feats)
    _, _, pred_ref1 = reference_calibration(snap1, remain, feats)
    check("撤段+换权重后与余段拼接现算一致",
          np.allclose(np.array(res1["prediction"]), pred_ref1,
                      rtol=RTOL, atol=ATOL),
          f"max_abs={float(np.max(np.abs(np.array(res1['prediction']) - pred_ref1))):.3e}")
    check("换权重后预测确实不同于换权重前",
          not np.array_equal(np.array(res1["prediction"]),
                             np.array(res0["prediction"])))
    check("撤段后重读行=余下 raw 段行数（24）",
          res1["rows_reread"] == 24 and res1["n_valid_rows"] == 72)

    # 重置为初始权重（标定组保留），仍须与拼接现算一致
    mgr.committed = engine.Params.init(X.shape[1], 16, Y.shape[1])
    mgr.step = 0
    snap2, step2, _ = mgr.committed_snapshot()
    res2 = mgr.calibration.infer(snap2, step2, "reset", feats)
    _, _, pred_ref2 = reference_calibration(snap2, remain, feats)
    check("重置权重后仍与余段拼接现算一致",
          np.allclose(np.array(res2["prediction"]), pred_ref2,
                      rtol=RTOL, atol=ATOL))


def test_infer_during_training():
    print("\n== 12. 现场试推理无需等训练结束 ==")
    rng = np.random.default_rng(19)
    arrays = [make_csv(rng, n)[0] for n in (50, 60)]
    mgr = TrainingManager()
    mgr.calibration.accept_group(
        [("d0.csv", arrays[0]), ("d1.csv", arrays[1])],
        ["raw", "stats"], 10**9, 10**9)
    feats = arrays[0][:4]
    cfg = RunConfig(mb_size=4, lr=0.05, steps=30,
                    mem_budget=128, disk_budget=0, recompute_budget=0)
    mgr.start(cfg)
    deadline = time.time() + 5
    while time.time() < deadline and not mgr.running:
        time.sleep(0.005)
    # 训练进行中（未暂停）直接现场推理
    snap, step, digest = mgr.committed_snapshot()
    res = mgr.calibration.infer(snap, step, digest, feats)
    check("训练运行中现场推理可用", mgr.running and res["step_used"] == step)
    mgr.request_pause()
    deadline = time.time() + 5
    while time.time() < deadline and not mgr.paused:
        time.sleep(0.01)
    snap, step, digest = mgr.committed_snapshot()
    res = mgr.calibration.infer(snap, step, digest, feats)
    _, _, pred_ref = reference_calibration(snap, arrays, feats)
    check("暂停中现场推理与拼接现算一致（训练未结束）",
          mgr.running and mgr.paused
          and np.allclose(np.array(res["prediction"]), pred_ref,
                          rtol=RTOL, atol=ATOL))
    mgr.stop()
    wait_idle(mgr)


def test_calibration_http():
    print("\n== 13. 试车标定 HTTP 层冒烟（multipart）==")
    from app.web import manager as web_mgr
    client = app.test_client()
    client.post("/api/reset")
    rng = np.random.default_rng(23)
    a, ta = make_csv(rng, 36)
    b, tb = make_csv(rng, 64)
    c, tc = make_csv(rng, 20)

    def upload(files, modes, ret_b, rec_r):
        data = {"files": [(io.BytesIO(t.encode()), name) for name, t in files],
                "modes": modes,
                "retention_limit_bytes": str(ret_b),
                "recompute_limit_rows": str(rec_r)}
        return client.post("/api/calibration/upload", data=data,
                           content_type="multipart/form-data")

    r = upload([("a.csv", ta), ("b.csv", tb), ("c.csv", tc)],
               "raw,stats,raw", 10**6, 10**6)
    body = r.get_json()
    check("multipart 上传混合组受理",
          r.status_code == 200 and body["ok"]
          and body["calibration"]["n_valid"] == 3
          and body["calibration"]["retained_bytes"] == 36 * 64 + 576 + 20 * 64)
    r = client.get("/api/status")
    cal = r.get_json()["calibration"]
    check("状态页携带标定信息", cal["n_valid"] == 3
          and cal["recompute_rows"] == 56 and not cal["needs_recalibration"])

    r = client.post("/api/calibration/infer", json={})
    body = r.get_json()
    check("现场推理（缺省输入=各有效段均值行）",
          body["ok"] and len(body["prediction"]) == 3
          and body["rows_reread"] == 56
          and body["retained_bytes"] == 36 * 64 + 576 + 20 * 64
          and body["bn_source"] == "calibration")
    snap, step, digest = web_mgr.committed_snapshot()
    _, _, pred_ref = reference_calibration(snap, [a, b, c],
                                           np.array(body["input"]))
    check("HTTP 现场推理与拼接现算一致",
          np.allclose(np.array(body["prediction"]), pred_ref,
                      rtol=RTOL, atol=ATOL))
    r = client.post("/api/calibration/infer",
                    json={"features": a[:2].tolist()})
    body = r.get_json()
    check("现场推理（显式特征行）",
          body["ok"] and len(body["prediction"]) == 2)

    r = upload([("a.csv", ta)], "raw", 36 * 64 - 1, 10**6)
    body = r.get_json()
    check("超额上传被拒且沿用原组",
          r.status_code == 400 and not body["ok"]
          and "沿用原组" in body["error"]
          and body["detail"]["retained_bytes"] == 36 * 64)
    cal = client.get("/api/status").get_json()["calibration"]
    check("被拒后原组 3 段仍在", cal["n_valid"] == 3)

    ids = [s["seg_id"] for s in cal["segments"]]
    r = client.post("/api/calibration/revoke", json={"seg_id": ids[0]})
    check("HTTP 撤销一段", r.get_json()["ok"]
          and r.get_json()["calibration"]["n_valid"] == 2)
    client.post("/api/calibration/revoke", json={"seg_id": ids[1]})
    r = client.post("/api/calibration/revoke", json={"seg_id": ids[2]})
    check("全部撤销后状态提示重新标定",
          r.get_json()["calibration"]["needs_recalibration"])
    r = client.post("/api/calibration/infer", json={})
    check("全部撤销后现场推理提示重新标定",
          r.status_code == 400 and "标定" in r.get_json()["error"])
    r = client.post("/api/infer", json={})
    check("普通试推理（训练运行统计）不受撤段影响",
          r.status_code == 200 and r.get_json()["ok"])


def main() -> int:
    test_dataset()
    test_equivalence()
    test_usage_metering()
    test_budget_rollback()
    test_scratch_faults()
    test_pause_inference()
    test_http()
    test_csv_validation()
    test_quota_acceptance()
    test_stats_equivalence()
    test_revoke()
    test_revoke_then_reweight()
    test_infer_during_training()
    test_calibration_http()
    print("\n" + "=" * 68)
    total = len(results)
    passed = sum(1 for _, ok, _ in results if ok)
    for name, ok, detail in results:
        if not ok:
            print(f"{FAIL}  {name}  {detail}")
    print(f"合计 {passed}/{total} 项通过")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
