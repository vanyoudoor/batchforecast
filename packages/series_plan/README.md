# `batchforecast_series_plan`：序列整理与时间规划

发行名：`batchforecast-series-plan`。

独立于 `batchforecast` 与 `pandas` 的时间规划模块，仅依赖 Python 标准库与 `numpy`。

## 职责与边界

- 将混排、乱序的带键观测整理为按实体升序、按时间升序的连续单序列历史。
- 按各实体自身的末时刻生成未来时间网格，并在生成前做范围溢出预检。
- 从各实体末尾倒推扩展回测窗口的起止切片位置（仅返回下标与只读视图，不复制每窗历史数组）。
- 不理解预测模型，不计算预测值，不导入项目或其他业务包。
- 返回的 `times`、`values`、`future_times`、`target_times` 均为只读 `numpy.ndarray`。

## 快速示例

```python
from batchforecast_series_plan import plan_backtest, plan_future, prepare_series

prepared = prepare_series(
    entity_ids=["B", "A", "A", "B", "A", "B", "A", "B", "A", "B", "A", "B"],
    times=[1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],
    values=[1, 2, 8, 2, 2, 3, 8, 4, 2, 5, 8, 6],
    freq=1,
)
horizons = plan_future(prepared, freq=1, h=2)
# A、B 各自得到 future_times = array([7, 8])

plans = plan_backtest(prepared, h=2, n_windows=2, step_size=1)
# 每店两窗：train_end=3 (cutoff=3, target_times=[4, 5]) 与 train_end=4 (cutoff=4, target_times=[5, 6])
# 调模型时只传 series.values[:win.train_end]
```

## 公开接口

| 函数 / 类型 | 签名与返回值 | 说明 |
|---|---|---|
| `validate_freq` | `validate_freq(freq) -> int \| str` | 校验并返回规范化频率；仅接受 `1` / `"1"`（统一归一为 `1`）或表内字符串 |
| `normalize_int_times` | `normalize_int_times(times) -> np.ndarray` | 校验一维 `int64` 整数期（保原序、重复和间隔），返回只读 `int64` 数组 |
| `prepare_series` | `prepare_series(entity_ids, times, values, *, freq) -> tuple[PreparedSeries, ...]` | 分组、排序并检查连续性，返回按 `entity_id` 升序排列的只读序列元组 |
| `validate_last_time` | `validate_last_time(last_time, *, freq) -> int \| np.datetime64` | 校验单个末期的类型、锚点与范围，不要求下一期可表示 |
| `make_future_times` | `make_future_times(last_time, *, freq, h: int) -> np.ndarray` | 单序列末时刻向前推进 `h` 步，生成前做无溢出范围预检 |
| `plan_future` | `plan_future(series, *, freq, h: int) -> tuple[FutureHorizon, ...]` | 整批按各自末时刻推进 `h` 步，全部实体先过范围预检 |
| `window_span` | `window_span(*, h: int, n_windows: int, step_size: int = 1) -> int` | 返回最短训练前缀之后的预留长度 `h + (n_windows - 1) * step_size` |
| `plan_windows` | `plan_windows(length: int, *, h: int, n_windows: int, step_size: int = 1) -> tuple[WindowBounds, ...]` | 仅按可见长度排窗，按起报升序返回不可变下标 |
| `plan_backtest` | `plan_backtest(series, *, h: int, n_windows: int, step_size: int = 1) -> tuple[EntityBacktestPlan, ...]` | 按各实体末尾倒推扩展回测窗口；不推进未来时刻，不受未来溢出影响 |

### 返回数据结构

所有返回类型均为冻结 dataclass：

| 类型 | 字段 |
|---|---|
| `PreparedSeries` | `entity_id`、`times`（只读，保留输入 `datetime64` 单位）、`values`（只读 `float64`） |
| `FutureHorizon` | `entity_id`、`future_times`（只读） |
| `WindowBounds` | `train_end`、`target_start`、`target_end`（训练取 `[:train_end]`，目标取 `[target_start:target_end]`） |
| `BacktestWindow` | `train_end`、`target_start`、`target_end`、`cutoff`、`target_times`（只读视图） |
| `EntityBacktestPlan` | `entity_id`、`windows`（按起报升序）、只读属性 `min_train_len`（等于 `windows[0].train_end`） |

## 支持的频率与输入约束

- **支持频率**：整数 `1` 或精确字符串 `"1"`（统一归一化为整数 `1`；不含 `" 1"`、`"01"`、`"+1"`、`"1.0"`、`bool`、`np.bool_`、`np.timedelta64`、浮点或复数），或字符串 `"D"`、`"h"`、`"ME"`、`"W-MON"` 至 `"W-SUN"`（严格大写七种）。**整数期号不等于日历日期**：日频日期请用 `"D"`，不擅自猜测频率。
- **等长一维输入**：`prepare_series` 要求 `entity_ids`、`times`、`values` 为非空、等长的一维序列或数组；`values` 须为数值型（不含布尔）。
- **整数期 (`freq=1` 或 `"1"`)**：接受有符号 `int64` 范围内的整数；拒绝布尔、时长、`uint64` 越界、日期类型与非法元素（传入日期会提示改用日历频率）。`normalize_int_times` 不修改输入及其写标志，返回的只读数组可能与输入共享内存（源数组后续修改可能可见，如需快照请自行复制）。
- **日频 (`freq="D"`)**：接受步长为 1、单位在 `D/h/m/s/ms/us/ns` 内的无时区午夜 `datetime64` 数组，或纯 `datetime.date`（非 `datetime`）序列；拒绝 `NaT`、非午夜及非法单位。
- **整点 / 月末 / 周锚频 (`"h"`、`"ME"`、`"W-MON"`..`"W-SUN"`)**：
  - 分别对应无时区整点（每小时一步）、公历月末午夜（每月一步）、对应星期锚日午夜（每 7 日一步）。
  - 仅接受步长为 1、单位为 `s/ms/us/ns` 的 `datetime64` 数组，或同单位 `np.datetime64` 标量序列（不接受字符串、Python `datetime` 或混合精度）。
  - 年份限 `1..9999` 且须在输入单位可表示范围内；按原始 tick 检查，按小时、公历月或 7 日推算，不以固定天数近似月份。
  - 转换成 NumPy 前请先核查原始时区与范围；已丢失的时区或发生的回绕无法识别。
- **单末期校验**：`validate_last_time` 对新频率（`"h"`、`"ME"`、`"W-MON"`..`"W-SUN"`）仅接受 `np.datetime64`。
- **窗口参数**：`window_span`、`plan_windows`、`plan_backtest` 的 `length`、`h`、`n_windows`、`step_size` 均须为正整数（不含布尔、时长）；`plan_windows(8, h=2, n_windows=3, step_size=2)` 得到的训练末端依次为 `2, 4, 6`，最后目标为 `[6:8]`。
- **长序列公式**：对长为 `T` 的序列，`plan_backtest` 第 `j` 窗（`0..n_windows-1`）的训练末端为 `T - h - (n_windows - 1 - j) * step_size`。

## 失败语义

结构化异常 `SeriesPlanError(ValueError)` 提供稳定的 `.code` 与 `.context` 字典：

| `code` | `context` 字段 | 触发条件 |
|---|---|---|
| `invalid_option` | `{"parameter": "freq"}` | 非法 `freq` |
| `invalid_data` | `field`（`"times"` 或 `"last_time"`），可定位元素时附 0 起 `position`（`int`） | 维度、类型、`NaT`、非锚点或越界 |
| `duplicate_time` | `{"entity_id": ..., "time": ...}` | 同一实体出现重复时刻 |
| `missing_time` | `{"entity_id": ..., "time": ...}` | 同一实体首个缺失时刻 |
| `time_overflow` | `plan_future` 含 `entity_id` 与 `last_time`；`make_future_times` 仅含 `last_time` | 未来推进超出单位或日历范围 |

- 时刻字段类型：`freq=1` 为 Python `int`；日期频率为保留输入单位的 `np.datetime64`。
- 即使 `h` 超过 Python 整数十进制打印上限，`time_overflow` 仍保留定位信息。
- 空输入、维度或长度不齐、非数值 `values`、非正整数窗口参数或训练不足 1 点，抛出普通 `ValueError`。

## 当前限制

- 仅支持上述十一种规范频率（`1` / `"1"`、`"D"`、`"h"`、`"ME"` 与大写 `"W-MON"`..`"W-SUN"`）；不含 `"W"`、小写或倍数周频等其他语法。
- 回测仅支持从各实体末尾倒推的扩展窗，不含统一业务截止日或滑动窗口。
- `plan_backtest` 仅保证每窗至少 1 个训练点；具体模型需要更长历史时，由调用方比较 `EntityBacktestPlan.min_train_len`。
- 不校验观测值非有限/`±2^53`、混合实体键类型或模型历史不足原因码（这些由上层表格入口负责）。
