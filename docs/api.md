# `batchforecast`：批量时间序列预测与自动选模

面向 `pandas.DataFrame` 面板数据的预测入口，协调 `batchforecast_series_plan`、`batchforecast_baselines`、`batchforecast_calibration`、`batchforecast_eval` 四个基础模块。

- **基础版直接导出**：`Naive`、`SeasonalNaive`、`WindowAverage`、`CrostonClassic`、`CrostonSBA`、`TSB`。后四者仅支持点预测或显式历史误差校准区间（不支持原生区间）；后三者要求非负观测。
- 本版不含 AutoARIMA 和 AutoETS，无需编译扩展。

- **无状态与兼容**：默认通配导入保留旧函数入口；`Forecaster`、`ForecastError`、`Prediction`、`Evaluation`、`Selection`、`friendly_errors` 须显式导入。

## 快速示例

### 使用 Forecaster 选模（最简自带数据）

```python
from batchforecast import Forecaster, Naive, SeasonalNaive, WindowAverage
from batchforecast.datasets import sales

df = sales.copy()  # 重复实验修改表前先复制，避免就地改动内置表
fc = Forecaster(models=[Naive(), SeasonalNaive(7), WindowAverage(14)], freq="D")
sel = fc.select_forecast(df, h=7)
# 默认 4 窗、不重叠（step_size=7）、逐点 MAE
# sel.status  -> "ok"
# sel.summary -> 3 行 (unique_id, model, total)：A=WindowAverage (140.0), B=SeasonalNaive (121.0), C=Naive (455.0)
# sel.points  -> 21 行 (unique_id, ds, model, y_hat)
```

`from batchforecast.datasets import sales` 仅在显式导入子模块时加载，不污染 `batchforecast` 顶层命名空间，不联网、不读取用户文件、无随机依赖；内含 3 家店（`"A"`、`"B"`、`"C"`）各 56 天连续日销量（`2026-01-05` 至 `2026-03-01`，`unique_id` 为 `str`、`ds` 为 `datetime64[us]`、`y` 为 `float64`）。若需多法比较并加校准区间，需传 `levels` 与 `calibration_windows>=2`（例如 `levels=[90], calibration_windows=2` 正好用满 56 天）。

另有 `from batchforecast.datasets import weekly_sales`：两种商品各 7 周的模拟销量，使用 `freq="W-MON"`。

### 函数入口：`select_forecast`

```python
import pandas as pd
from batchforecast import Naive, SeasonalNaive, select_forecast

df = pd.DataFrame({
    "unique_id": ["A", "B"] * 6,
    "ds": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],
    "y": [2, 1, 8, 2, 2, 3, 8, 4, 2, 5, 8, 6],
})
models = {"last": Naive(), "cycle": SeasonalNaive(season_length=2)}

res = select_forecast(df, models=models, freq=1, h=2, n_windows=2, step_size=1, levels=[95, 80])
# res.history            -> 8 行 (unique_id, cutoff, ds, step, y, last, cycle)
# res.scores             -> 4 行 (unique_id, model, n, mae, selected)：A 选 cycle (0.0)，B 选 last (1.5)
# res.future             -> 4 行 (unique_id, ds, last, cycle)
# res.selected           -> 4 行 (unique_id, ds, model, y_hat)
# res.history_intervals  -> 32 行长表
# res.future_intervals   -> 16 行长表（未来 cutoff 为本店最后实测时刻 6）
# res.selected_intervals -> 8 行长表
```

## 推荐入口：`Forecaster`

`Forecaster(*, models, freq)` 保存只读的配置快照，无拟合状态、不跨批保留数据：

- `models`：非空 `dict`、`(name, spec)` 二元组 `list` 或内置模型实例 `list`（如 `[Naive(), SeasonalNaive(7), WindowAverage(14)]`）。实例列表按类名自动取名，重复类名报错并提示改用显式别名（`dict` 或二元组列表）；拒绝混合写法、空容器、模型类及非内置对象。按传入顺序复制规格（同分取先传入者），可选模型仍按需懒加载。`dict` 在调用前已被覆盖的重复键无法查重。
- `freq`：规范化后的频率（`1` / `"1"` 均归一为整数 `1`；日历频率为 `"D"`、`"h"`、`"ME"`、`"W-MON"`..`"W-SUN"`）。整数期号不等于日历日期，不放宽浮点/布尔/前后空格/前导零，也不擅自猜测频率。
- `.models` 属性：分离的只读映射（修改返回对象不会影响 `Forecaster`）。

### 方法签名

| 方法 | 签名（均为关键字参数，除 `df` / `path`） | 返回类型 |
|---|---|---|
| `read_csv` | `read_csv(path)` | `pd.DataFrame`（标准三列） |
| `forecast` | `forecast(df, *, h, levels=None, calibration_windows=None)` | `Prediction` |
| `backtest` | `backtest(df, *, h, n_windows=<default>, step_size=<default>, metric="mae", levels=None, calibration_windows=None, score_unit="point")` | `Evaluation` |
| `select_forecast` | `select_forecast(df, *, h, n_windows=<default>, step_size=<default>, backtest_h=None, metric="mae", levels=None, calibration_windows=None, expected_cutoff=None, errors="raise", expected_ids=None, score_unit="point")` | `Selection` |
| `session` | `session(*, h, n_windows=<default>, step_size=<default>, backtest_h=None, metric="mae", levels=None, calibration_windows=None, expected_cutoff=None, expected_ids=None, score_unit="point")` | 固定隔离会话（`update(df) -> Selection`） |

`n_windows` 与 `step_size` 默认规则（适用于 `Forecaster` 的 `backtest`、`select_forecast`、`session`）：
- **均省略**：默认 `n_windows=4`、`step_size=backtest_h`（`backtest_h` 默认同 `h`），不重叠、仍逐点 `MAE`。
- **只省 `n_windows`、显式传 `step_size`**：`n_windows=4`，`step_size` 按传入值。
- **兼容性**：显式传 `n_windows` 且省略 `step_size` 时，`step_size` 仍为 `1`（可能重叠）。
- **非法显式值**：显式传入 `None`、布尔、非正数等仍报 `invalid_option`；历史不足时不静默缩窗，报错明确提示减少 `n_windows` 或补数据。

### `fc.read_csv(path)`（本地三列 CSV 入口）

按 `fc.freq` 读取本地 UTF-8（含可选 BOM）标准三列 CSV，支持 `str`、`pathlib.Path` 与 `~`：

- 表头必须恰好为唯一的 `unique_id`、`ds`、`y`（顺序任意），至少一行数据；按 `unique_id, ds, y` 返回。
- `unique_id` 原样保留为字符串（含 `"001"`、`"NA"`、`"null"`、`"None"` 等），不转为数字或缺失值；拒绝空字符串。
- `ds`：整数频率（`1` / `"1"`）要求严格十进制 `int64` 整数；日历频率解析无时区 ISO 日期或日期时间（`YYYY-MM-DD` 或 `YYYY-MM-DD[T ]HH:MM(:SS(.frac)?)?`），输出 `datetime64[us]`（覆盖 `1..9999` 年）；拒绝带时区后缀、无效日期及非零亚微秒小数（不静默舍入）。
- `y`：严格有限实数（拒绝空值、空格、`NaN`、`inf`、文本、布尔、超出 `±2^53` 的整数以及上溢/下溢到 `0.0` 的值）。
- 不吞掉多余字段、不跳过空行、不填零或四舍五入；文件不存在、权限、目录、IO、编码与坏行错误均抛 `ForecastError`（尽量给出 `file`、`field`、`record`、`position`，不回显整行或私有父目录路径）。
- **与纯表预测的分工**：`read_csv` 只负责文件、编码、结构与单元格级解析；**不检查**缺期、重复期、锚点对齐、截止、名单或历史长度。这些检查仍在 `forecast` / `backtest` / `select_forecast` / `session` 执行，避免绕开逐店隔离（`errors="isolate"`）与 `expected_ids` 名单契约。

### `friendly_errors()`（脚本友好报错）

```python
from batchforecast import Forecaster, Naive, friendly_errors

with friendly_errors():
    fc = Forecaster(models={"last": Naive()}, freq="D")
    df = fc.read_csv("sales.csv")
    res = fc.select_forecast(df, h=7, n_windows=4, step_size=7)
```

- 仅在显式 `with friendly_errors():` 块内将 `ForecastError` 转为一条简洁、带调整建议的非零 `SystemExit`（无堆栈）；大名单 `roster_mismatch` 会折叠摘要（如仅展示前 5 项及剩余数量），不破坏库调用时的完整 `e.context`。
- 不安装全局 `sys.excepthook`，不拦截任意 pandas 或未知异常；普通库调用仍抛出结构化 `ForecastError`，保留 `code`、`stage`、`context` 与 `__cause__`。

### 返回对象字段

| 类型 | 主要字段 |
|---|---|
| `Prediction` | `mode`（单法 `"single"`，多法 `"candidates"`）、`points`、`intervals`、`future`、`future_intervals`、`status`（`"ok"`）、`failures`（`()`）。单法时 `points` 列为 `unique_id, ds, model, y_hat`，`intervals` 与 `future_intervals` 同源；多法时 `points` 与 `intervals` 均为 `None` |
| `Evaluation` | `status`、`failures`、`history`、`history_intervals`、`scores`、`metric`、`score_unit`、`backtest_h`、`n_windows`、`step_size`、只读属性 `overlap`（`n_windows > 1 and step_size < backtest_h`） |
| `Selection` | 继承 `Evaluation` 全部字段，另加 `mode="selected"`、`points`（同 `selected`）、`intervals`（同 `selected_intervals`）、`future`、`future_intervals`、`summary`（`unique_id, model, total`，按 ID 升序每成功店一行，`total` 为采用的未来 `h` 点之和 `float64`，不含合计区间） |

- `status`：成功为 `"ok"`（`failures == ()`）；仅显式隔离（`errors="isolate"`）或 `session` 可返回 `"partial"` 或 `"failed"`（`failures` 为按 ID 升序的 `EntityFailure` 元组）。全失败时所有请求的表保留列名与类型但零行。未请求的区间表始终为 `None`。
- 返回表按只读使用，修改输出不影响后续调用。

### `expected_ids`（预期实体名单）

仅 `Forecaster.select_forecast` 与 `Forecaster.session` 支持 `expected_ids`（默认 `None`，不检查整店漏报）：

- 须为非空一维有序序列（支持 `list`、`tuple`、一维 `ndarray`、`Index`、`Series`，拒绝字符串本身、字节容器、`memoryview` 或集合）。
- 全为非空 `str` 或全为 `int64` 范围整数；拒绝重复、布尔、缺失、浮点与混型。参数非法报 `invalid_option`（`parameter="expected_ids"`）。
- 先校配置、表结构与输入 ID，再按集合核对；类型不同（如整数与字符串）视为不相等。
- 不一致一律全局抛 `ForecastError(code="roster_mismatch", stage="roster")`，`context` 含升序 `missing` 与 `extra` 列表；三列齐全但零行时报告全缺（未声明 `expected_ids` 时仍拒空表）。核对不依赖 `expected_cutoff`。

### `score_unit`（评分口径）与合计

仅 `Forecaster` 的 `backtest`、`select_forecast` 与 `session` 支持 `score_unit`：

- `"point"`（默认）：每店每法按 `(cutoff, ds)` 计分，样本数 `n = backtest_h * n_windows`。
- `"window_total"`：每窗按起报前缀预测，分别对各法预测与实况求和后按 `cutoff` 计分，样本数 `n = n_windows`；择优时 `backtest_h` 必须等于 `h`（默认），否则报 `invalid_option`（`parameter="backtest_h"`）。
- 重叠窗口不去重、不自动对齐日历周。两种口径均保留原始逐点历史与区间，评分不改变校准方式。
- 所有合计按时间顺序对 `float64` 值用 `math.fsum` 计算（减少抵消误差，不保证精确实数）；预测与实况各自舍入后才作差。中间溢出也拒绝（如 `[1e308, 1e308, -1e308]`）。未来只求胜者合计，在隔离提交前检查。

### `ForecastError`

`Forecaster` 与其会话把预期业务拒绝统一包装为 `ForecastError`（保留 `__cause__`），提供 `.code`、`.stage`、`.context`。常见 `stage` 映射：

| `code` | `stage` |
|---|---|
| `invalid_option` | `"options"` |
| `invalid_data` | `"input"` |
| `file_not_found` / `permission_denied` / `invalid_path` / `io_error` / `encoding_error` | `"input"`（`read_csv`） |
| `roster_mismatch` | `"roster"` |
| `cutoff_mismatch` | `"cutoff"` |
| `duplicate_time` / `missing_time` | `"timeline"` |
| `time_overflow` | `"future"` |
| `insufficient_history` / `negative_observation` | `"history"` |
| `computation_failed` | 具体计算阶段名（见下文“失败语义”） |

`errors` 非法报 `invalid_option`（`parameter="errors"`）。`ForecastError` 对计算异常与逐店隔离使用同一原因链过滤规则：仅捕获预期计算失败，未知程序异常原样抛出。

## 函数入口

保留的三项严格入口（遇任一错误整批拒绝，均仅逐点评分、不求合计、不接受 `expected_ids` 或 `score_unit`）：

| 函数 | 签名 | 返回值 |
|---|---|---|
| `forecast` | `forecast(df, *, models, freq, h, levels=None, calibration_windows=None)` | 省略 `levels` 时直接返回 `future` DataFrame；传入 `levels` 返回 `ForecastResult(future, future_intervals)` |
| `backtest` | `backtest(df, *, models, freq, h, n_windows, step_size=1, levels=None, calibration_windows=None, metric="mae")` | `BacktestResult(history, scores, history_intervals)` |
| `select_forecast` | `select_forecast(df, *, models, freq, h, n_windows, step_size=1, levels=None, calibration_windows=None, backtest_h=None, metric="mae", expected_cutoff=None)` | `SelectForecastResult(history, scores, future, selected, history_intervals, future_intervals, selected_intervals)` |

- `select_forecast` 复用同一份预处理结果，回测与未来预测各执行一次，不重复计算；在任何模型调用前对整批执行未来时间溢出预检（单独 `backtest` 不规划未来，不受未来溢出影响）。
- `backtest_h` 默认 `None`（跟随 `h`，可短可长）；单独 `backtest` 始终以 `h` 为窗长。
- 未请求的区间表字段为 `None`。

## 公共输入契约与输出表

### 输入表 `df`

- 须为非空 `pandas.DataFrame`（声明 `expected_ids` 时允许三列齐全的零行表以触发全缺），忽略行索引、不修改原表。
- 列名唯一且恰为 `unique_id`、`ds`、`y`（顺序任意，拒绝缺失、额外或重复列）。
- `unique_id`：全为非空字符串（Unicode 码点序，保留原值）或全为 `int64` 范围整数（数值序）；允许无缺失的 nullable 整数列；拒绝混型、布尔、类别型、缺失与越界整数。
- `ds`：
  - `freq=1`（或 `"1"`）：有符号 `int64` 范围整数（含无缺失 nullable 整数列及纯整 `object` 列）。传入字符串或日期列时会提示解析日期并改用日历频率（如 `freq='D'`）。
  - `freq="D"`：无时区午夜 `datetime64`，步长 1，单位 `D/h/m/s/ms/us/ns`，保留输入单位。
  - `freq="h"`（整点）、`"ME"`（月末午夜）、`"W-MON"`..`"W-SUN"`（严格大写七种，锚日午夜、每 7 日）：无时区 `datetime64`，步长 1，单位 `s/ms/us/ns`，公历年 `1..9999`，输入与未来目标均须在原单位范围内。
  - 拒绝 `NaT`、非锚点时刻（含错日与非零点）、带时区列、字符串、`datetime.date` 对象列、`period`、`timedelta64`、布尔、类别型、浮点、缺失及越界整数。
  - 在 `y` 前先检查 `ds` 列表示：整数列先报缺失再查范围；`object` 列按原行顺序报首个非法元素（缺失元素补充缺失提示）。日期锚点与 `NaT`、重复与缺期在 `y` 后检查。
- `y`：有限实数（整数或浮点，含无缺失 nullable 整数/浮点列）；拒绝布尔、空值、`NaN`、`±inf`、类别型、字符串、超出 `±2^53` 的整数（保留精确 `±2^53`）以及转 `float64` 溢出的扩展精度浮点。

### 选项约束

- **候选名限制**：函数入口仅接受非空 `dict`；拒绝非字符串、空字符串及与固定输出列冲突的名称：`unique_id`、`ds`、`cutoff`、`step`、`y`、`model`、`n`、`mae`、`selected`、`y_hat`（`mse` 允许，位于不同表）。
- **整数选项**：`h`、`backtest_h`、`n_windows`、`step_size` 为正整数；接受 Python 与 NumPy 整数，拒绝布尔、时长与 `NaT`。
- **`metric`**：`"mae"`（默认，等权平均绝对误差）或 `"mse"`（等权平均平方误差）；未舍入最小者胜，完全相等按传入顺序取先。`scores` 仅含所选指标同名列。
- **`levels`**：`None` 或非空、无重复的 `1..99` 整数百分数一维序列。
- **`calibration_windows`**：`None`（默认原生区间）或整数 `K >= 2`（不含布尔，且必须同时提供 `levels`）。启用时所有候选、所有起报统一改用 `conformal_distribution` 历史误差校准：按当前起报可见长度 `T`（预测长度 `L`）取内层 `T-KL, …, T-L` 共 `K` 窗仅算点预测，将绝对误差交 `batchforecast_calibration` 生成区间，不调用原生路径、不泄漏外层真值、不缩窗。
- **`expected_cutoff`**：默认 `None`（各店自行截止）。`freq=1` 须为 `int64` 范围 Python/NumPy 整数（不含布尔和时长）；日期频率仅接受无时区 `pd.Timestamp`（拒绝字符串、Python `datetime`、`np.datetime64`、`NaT`），且须符合锚点并能无损转为输入列单位。不推断、不补齐、不截历史。
- **选项校验顺序**：`models`（逐项按序）→ `h` → `backtest_h` → `metric` → `n_windows` → `step_size` → `levels` → `calibration_windows` → 候选原生区间支持（含 `WindowAverage`/`CrostonClassic`/`CrostonSBA`/`TSB` 且指定 `levels` 未给 `calibration_windows`）→ `freq` → `expected_cutoff` → `expected_ids`（适用时）→ 输入表。仅报首个错误。

### 输出表列序与排序

| 表名 | 列序 | 说明 |
|---|---|---|
| `history` | `unique_id, cutoff, ds, step, y, <候选1>, <候选2>, ...` | 按实体、起报、目标排序 |
| `scores` | `unique_id, model, n, mae`（或 `mse`）, `selected` | 按实体、候选传入序 |
| `future` | `unique_id, ds, <候选1>, <候选2>, ...` | 按实体、目标排序 |
| `selected`（`points`） | `unique_id, ds, model, y_hat` | 每店胜者未来路径 |
| `summary`（仅 `Forecaster`） | `unique_id, model, total` | 每成功店一行，未来 `h` 点之和 |
| `*_intervals` | `unique_id, cutoff, ds, step, model, level, lower, upper` | 按点预测行序、候选传入序、水平升序；保留重叠窗口不同起报；未来 `cutoff` 为本店末实测时刻；不裁负值 |

## 失败语义

函数入口抛出对应异常（`Forecaster` 统一包装为 `ForecastError`）：

| `code` | 原异常基类 | `context` 字段 | 说明 |
|---|---|---|---|
| `invalid_option` | `ValueError` | `parameter`；候选或原生区间不支持时另带原键 `model` | 构造模型时仅给 `parameter`；非法 `freq`、`levels`、`expected_cutoff`、`expected_ids`、`errors` 等 |
| `invalid_data`（`InvalidDataError`） | `ValueError` | `field`（`"df"`、`"unique_id"`、`"ds"` 或 `"y"`），可定位坏行时附 0 起 `position` | `position` 为原表位置（非索引标签） |
| `duplicate_time` | `ValueError` | `entity_id`、`time`（隔离模式另附 `positions`） | 时刻字段：`freq=1` 为 `int`，日期为输入单位 `np.datetime64` |
| `missing_time` | `ValueError` | `entity_id`、`time` | 首个缺失时刻 |
| `cutoff_mismatch` | `ValueError` | `entity_id`、`actual_cutoff`、`expected_cutoff` | 任一在场实体末期不等于 `expected_cutoff` |
| `time_overflow` | `ValueError` | `entity_id`、`last_time` | `forecast` / `select_forecast` 在模型调用前整批检查 |
| `insufficient_history` | `ValueError` | `entity_id`、`model`、`required`、`actual`（总点数） | `model` 取最低训练要求最高者（并列首个）。先查整批是否连首窗 1 点都留不出，再查完整门槛 |
| `negative_observation` | `ValueError` | `entity_id`、`model`、`time` | 仅在含 `CrostonClassic`/`CrostonSBA`/`TSB` 时启用；模型调用前检查整店历史（含末期回测实况与内窗，`-0.0` 视为非负） |
| `roster_mismatch` | `ForecastError` | `missing`、`extra`（升序列表） | 仅 `Forecaster.select_forecast` / `session` 声明 `expected_ids` 时触发 |
| `computation_failed` | `RuntimeError` | `entity_id`、`model`、`stage` 及适用时刻（见下） | 模型、区间、合计或评分失败；`__cause__` 保留原异常（检出非有限结果时为 `FloatingPointError`） |

历史门槛计算：设 `M` 为候选中最低训练要求最高者，`K` 为校准窗数（未启用记 `0`），`B` 为回测窗长，`W` 为窗数，`S` 为步长。未来预留 `K * h`；回测预留 `B + (W - 1) * S + K * B`；择优取两者较大值，再加 `M`。达到门槛不保证自动模型拟合成功。

### `computation_failed` 的 `stage` 与时刻字段

| `stage` | 时刻字段 | 触发场景 |
|---|---|---|
| `point` | `cutoff` | 外层单独点预测（含校准前） |
| `native` | `cutoff` | 外层原生点与区间联合调用 |
| `calibration` | `cutoff` | 汇总内窗误差生成校准界 |
| `inner_point` | `cutoff`、`outer_cutoff` | 校准内层点预测（如 1..12、`h=3`、`K=2` 首内窗报 `cutoff=6, outer_cutoff=12`） |
| `absolute_error` | `cutoff`、`outer_cutoff` | 校准内层绝对误差计算 |
| `actual_total` / `prediction_total` / `future_total` | `cutoff`（`actual_total` 的 `model=None`） | `Forecaster` 合计非有限或中间溢出 |
| `score_absolute_error` / `score_squared_error` | `cutoff`、逐点时另带 `target` | 单样本误差或平方非有限（源自 `batchforecast_eval`） |
| `score_mae` / `score_mse` | 无时刻字段 | 汇总求和溢出或均值非有限（源自 `batchforecast_eval`） |

## 逐店隔离

显式调用 `select_forecast_batch`（参数与 `select_forecast` 完全相同）或 `Forecaster.select_forecast(..., errors="isolate")` 才会启用逐店隔离；默认严格入口行为不变。

`select_forecast_batch` 返回 `SelectForecastBatchResult(success, failures)`：
- `success`：成功店的 `SelectForecastResult`（全失败为 `None`）。
- `failures`：按 ID 升序排列的 `EntityFailure(entity_id, stage, code, reason, context)` 元组，每店仅首错一项（全成功为 `()`）；`entity_id` 保留原 Python `int` 或 `str`。
- 成败两组 ID 互斥且完备。即使某店在未来最后一个候选才失败，也不保留其任何表，不改选、不缩窗；修复后重跑重新计算，不保留旧结果。
- 全局校验（参数与候选、表结构、全列 ID、`ds` 与 `y` 列类型、空表、混型 ID、`expected_ids` 名单）仍直接抛错；允许的 `object` 列逐值检查（例如整数期 `object` 列中单行字符串只影响所属店）。
- 不同店之间不保证先完成全部数据检查再开始拟合。

| `stage` | `code` | `context` 定位 |
|---|---|---|
| `input` | `invalid_data` | `field`、`position`（原表 0 起位置，非索引标签） |
| `timeline` | `duplicate_time` / `missing_time` | `time`；重复时 `positions` 列出该时刻所有原行位置 |
| `cutoff` | `cutoff_mismatch` | `actual_cutoff`、`expected_cutoff` |
| `future` | `time_overflow` | `last_time` |
| `history` | `insufficient_history` / `negative_observation` | `model`、`required`、`actual` 或 `model`、`time` |
| 与严格版计算阶段同名 | `computation_failed` | `model` 及适用时刻；`reason` 给出直接原因 |

**已知计算错误边界**：仅隔离已知预期计算错误——评分仅认 `batchforecast_eval` 导出的 6 类计算异常；模型与区间计算认 `RuntimeError`（拟合失败）、`FloatingPointError`、`OverflowError`、`ZeroDivisionError`、`np.linalg.LinAlgError`，以及自动模型 `RuntimeError` 包装的 `ValueError` 和短历史 `NotImplementedError`。`KeyError`、`AssertionError`、`MemoryError` 等意外错误直接中止并抛出，不交付部分批次。底层仅抛普通 `RuntimeError` 而无进一步原因时，无法区分相同类型的内部缺陷。

## 完整快照会话

`SelectForecastSession` 构造参数为 `select_forecast_batch` 除 `df` 外的全部关键字参数；`Forecaster.session` 同样固定全部选项（含候选顺序、`levels`、`expected_cutoff`、`expected_ids`、`score_unit`）。每次 `session.update(df)` 须提交完整表，返回与同参数冷算一致的结果（`SelectForecastBatchResult` 或 `Selection`）。

- **复用粒度**：仅对上一批成功的同 ID 店比较整理后的时间类型（含日期单位）、全部时间与 `float64` 观测字节（行重排和索引变化不影响命中；正负零有别）。命中则复用该店全部结果列且不调用模型；新增、修订、追加或时间变化整店重算，不复用单个窗口或拟合。
- **全量替换与隔离**：每次全表校验、分组并按 ID 合并后，复制输出并一次性替换上一批状态。调用后修改输入表、配置容器、返回表或失败上下文不影响下次。未提交或失败的店即刻清除（全失败也替换）；全局拒绝和意外异常不替换状态。
- **使用限制**：仅支持同进程、串行、不可重入、不可复制或序列化。要求运行环境与实现固定——每次更新前后校验已加载模块与函数对象绑定，若被替换或消失则抛 `RuntimeError`。
- 该校验不监控磁盘文件、第三方库内部、全局数据、闭包状态或数值环境设置。配置变更（含推进 `expected_cutoff` 或更换 `score_unit`）请新建会话；升级依赖或实现请重启进程并新建会话。发布与撤旧由调用方应用负责。

## 当前限制

- 仅支持 `Naive`、`SeasonalNaive`、`WindowAverage`、`CrostonClassic`、`CrostonSBA`、`TSB`；不含自定义搜索参数、外生变量、Box-Cox、`conformal_error`、覆盖率打分或持久化缓存。
- **最短历史零宽区间**：`Naive` 仅 1 点或 `SeasonalNaive(p)` 仅 `p` 点时，原生区间因无滞后差分返回零宽区间，不代表预测没有风险。
- **校准失败不降级**：启用 `calibration_windows=K` 时，任一起报历史不足或任一内层拟合失败均直接报错（或按店隔离），不缩窗或回退原生区间。短样本下多个水平可能同宽，不承诺实际覆盖率。
- 区间为双侧名义水平，不裁负值。
