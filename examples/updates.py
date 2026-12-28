"""同一进程串行提交完整快照。只有第二次故意造错。"""
import pandas as pd
from batchforecast import Naive, SeasonalNaive, SelectForecastSession

ROSTER = {"A", "B"}  # 来自排期名单，不能从待查表反推


def check_and_update(session, snapshot):
    """核名单后执行 session.update，返回含 success 与 failures 的批次结果（可逐店交付）。"""
    actual = set(snapshot.unique_id)
    if actual != ROSTER:
        raise ValueError(f"名单不符：缺 {ROSTER - actual}，多 {actual - ROSTER}")
    batch = session.update(snapshot)
    for error in batch.failures:
        print("暂停该店", error.entity_id, error.stage, error.code, error.context)
    if batch.success is None:
        print("全部失败，本批无交付")
        return batch
    print("本批可用店：")
    print(batch.success.selected.to_string(index=False))
    if batch.success.selected_intervals is not None:
        print("本批可用店区间（前 2 行示意）：")
        print(batch.success.selected_intervals.head(2).to_string(index=False))
    return batch


def submit(session, snapshot):
    """整批提交：仅当名单齐且零失败时返回 batch.success，否则报错阻止整批交付。"""
    batch = check_and_update(session, snapshot)
    if batch.failures or batch.success is None:
        raise RuntimeError("本批不完整，请修复后重新提交完整快照")
    return batch.success


def make_session(expected_cutoff):
    return SelectForecastSession(
        models={"last": Naive(), "cycle": SeasonalNaive(2)},
        freq=1, expected_cutoff=expected_cutoff, h=3, levels=[90],
        backtest_h=2, n_windows=2, step_size=2, metric="mae",
    )


def main():
    session = make_session(expected_cutoff=8)
    complete = pd.DataFrame({
        "unique_id": ["A"] * 8 + ["B"] * 8,
        "ds": list(range(1, 9)) * 2,
        "y": [2, 8] * 4 + list(range(1, 9)),
    })
    print("1 首批（整批 submit）")
    submit(session, complete)

    print("2 故意撤掉 B 第 3 期；逐店检查 success/failures，不沿用旧 B")
    broken = complete.loc[~((complete.unique_id == "B") & (complete.ds == 3))]
    # 仅为演示已知故障，在这里直接检查部分结果，不把它当作完整交付。
    partial = check_and_update(session, broken)
    if ([(e.entity_id, e.stage, e.code, e.context.get("time")) for e in partial.failures]
            != [("B", "timeline", "missing_time", 3)]
            or partial.success is None or set(partial.success.selected.unique_id) != {"A"}):
        raise RuntimeError("不是预期的 B 店缺期，停止演示")

    print("3 从原始记录核实并恢复 B 第 3 期（整批 submit）")
    submit(session, complete)
    print("4 B 第 8 期从 8 修订为 9，仍传两店全历史（A 未变复用，B 重算）")
    revised = complete.copy()
    revised.loc[(revised.unique_id == "B") & (revised.ds == 8), "y"] = 9
    submit(session, revised)

    print("5 全店推进共同截止到第 9 期：新建 expected_cutoff=9 的会话并 submit 完整表")
    advanced = pd.concat(
        [revised, pd.DataFrame({"unique_id": ["A", "B"], "ds": [9, 9], "y": [2, 10]})],
        ignore_index=True,
    )
    next_session = make_session(expected_cutoff=9)
    submit(next_session, advanced)


if __name__ == "__main__":
    main()
