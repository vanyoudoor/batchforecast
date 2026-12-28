# `batchforecast_baselines`：基准与间歇需求预测

发行名：`batchforecast-baselines`。

独立于 `batchforecast` 与 `pandas` 的单序列与等长二维批量预测模块，仅依赖 Python 标准库（含 `statistics.NormalDist`）与 `numpy`，不引入 `scipy` 等重量依赖。

## 职责与边界

- 给定一维数值历史、方法规格与步数 `h`，输出 `h` 个有序 `float64` 点预测值；`Naive`、`SeasonalNaive` 可选同时返回原生双侧正态预测区间。
- `forecast_batch` 提供纯 NumPy 等长二维 `(n_series, n_time) -> (n_series, h)` 批量点预测（不支持原生区间）。
- 不认识表格、实体键、时间戳、起报日期或输出列名；不导入项目或其他业务包。
- 所有规格对象不可变且无训练状态残留；预测函数不修改输入数组。

## 支持的模型规格

| 规格（含参数与默认值） | 预测规则 | 最短历史 | 原生区间 | 观测约束 |
|---|---|---|---|---|
| `Naive()` | 重复最后一个观测值 | `1` | 支持 | 单序列不拦非有限值；批量拒非有限值 |
| `SeasonalNaive(season_length: int)` | 从最后 `season_length` 个点的首个循环输出 | `season_length` | 支持 | 单序列不拦非有限值；批量拒非有限值 |
| `WindowAverage(window_size: int)` | 重复最后 `window_size` 个点的算术平均 | `window_size` | 不支持 | 有限实数（允许负值） |
| `CrostonClassic()` | 经典 Croston（1972），固定平滑系数 `0.1` | `1` | 不支持 | 有限非负（`-0.0` 视为 `+0.0`） |
| `CrostonSBA()` | Syntetos-Boylan 近似，`0.95 * CrostonClassic` | `1` | 不支持 | 有限非负（`-0.0` 视为 `+0.0`） |
| `TSB(alpha_d: float, alpha_p: float)` | Teunter-Syntetos-Babai（2011）间歇需求法 | `1` | 不支持 | 有限非负（`-0.0` 视为 `+0.0`） |

间歇需求法口径说明：
- `CrostonClassic`：独立平滑正需求量与正需求间隔（首个间隔从第 1 期计至首个正需求，尾零不更新状态），预测值为两平滑水平之比；全零序列预测 `+0.0`。
- `CrostonSBA`：复用 `CrostonClassic` 的校验、状态更新与全零处理，非全零预测值乘以 `0.95`。
- `TSB`：`alpha_d` 平滑正需求量（前导、中间、尾零均不更新需求水平），`alpha_p` 对全期出现指示 `1[y > 0]` 做 SES 平滑（尾零会衰减需求概率）；预测值为 `prob_level * demand_level`，全零序列预测 `+0.0`。`alpha` 取 `[0, 1]` 闭区间：`0` 冻结初值，`1` 取末值。

## 快速示例

```python
from batchforecast_baselines import (
    CrostonSBA,
    Naive,
    SeasonalNaive,
    TSB,
    WindowAverage,
    forecast_batch,
    forecast_naive,
    forecast_seasonal_naive,
    forecast_series,
    forecast_window_average,
    forecast_with_intervals,
    required_history,
)

y = [2, 8, 2, 8, 2, 8]
forecast_naive(y, h=2)                            # array([8., 8.])
forecast_seasonal_naive(y, h=2, season_length=2)  # array([2., 8.])
forecast_window_average(y, h=2, window_size=3)    # array([6., 6.])

spec = SeasonalNaive(season_length=2)
required_history(spec)                            # 2
forecast_series([2, 8, 4, 6], spec, h=5)          # array([4., 6., 4., 6., 4.])

res = forecast_with_intervals([2, 8, 4, 6], spec, h=5, levels=[95, 80])
# res.levels -> (80, 95)
# res.mean, res.lower[80], res.upper[80], res.lower[95], res.upper[95]（均为只读数组）

# 等长二维批量点预测：(n_series, n_time) -> (n_series, h)
batch_out = forecast_batch([[2, 8, 4, 6], [1, 3, 5, 7]], SeasonalNaive(2), h=3)
# array([[4., 6., 4.], [5., 7., 5.]])

# 间歇需求示例
forecast_series([0, 2, 0, 0, 4, 0], CrostonSBA(), h=2)
forecast_series([0, 2, 0, 0, 4, 0], TSB(alpha_d=0.2, alpha_p=0.3), h=2)
```

## 公开接口

| 函数 / 类型 | 签名与返回值 |
|---|---|
| `forecast_naive` | `forecast_naive(y, h: int) -> np.ndarray` |
| `forecast_seasonal_naive` | `forecast_seasonal_naive(y, h: int, season_length: int) -> np.ndarray` |
| `forecast_window_average` | `forecast_window_average(y, h: int, window_size: int) -> np.ndarray` |
| `forecast_croston_classic` | `forecast_croston_classic(y, h: int) -> np.ndarray` |
| `forecast_croston_sba` | `forecast_croston_sba(y, h: int) -> np.ndarray` |
| `forecast_tsb` | `forecast_tsb(y, h: int, alpha_d: float, alpha_p: float) -> np.ndarray` |
| `forecast_series` | `forecast_series(y, spec, h: int) -> np.ndarray` |
| `forecast_batch` | `forecast_batch(histories, spec, h: int) -> np.ndarray` |
| `forecast_with_intervals` | `forecast_with_intervals(y, spec, h: int, *, levels=None) -> BaselineForecastResult` |
| `required_history` | `required_history(spec) -> int` |

### `BaselineForecastResult` 字段

- `mean`：长度 `h` 的只读 `float64` 点预测数组。
- `levels`：升序 `tuple[int, ...]`；传 `levels=None` 时为 `()`。
- `lower` / `upper`：按水平键映射的只读映射（`MappingProxyType`），值为长度 `h` 的只读 `float64` 数组；未请求区间时为空映射。

### 原生区间口径

仅 `Naive`（滞后 `p=1`）与 `SeasonalNaive`（滞后 `p=season_length`）支持原生区间：取滞后 `p` 差分的均方根 `sigma`，第 `step` 步（1 起）标准差为 `sigma * sqrt(ceil(step / p))`，乘标准正态双侧分位数 `NormalDist().inv_cdf(0.5 + level / 200)`；不裁负值。

### `forecast_batch` 批量行为

- 输入等长二维 `(n_series, n_time)`，返回新分配、C 连续可写的 `(n_series, h)` `float64` 数组（不支持 `levels`）。
- 支持全部 6 种规格，结果与逐行 `forecast_series` 对齐。
- `Naive`、`SeasonalNaive`、`WindowAverage` 已向量化（`WindowAverage` 对非行连续大面板按 8 MiB 分块以与一维 `.mean()` 逐位一致）；`CrostonClassic`、`CrostonSBA`、`TSB` 保留逐行精确递推，不保证所有模型加速。

## 参数与输入约束

- **正整数参数**：`season_length`、`window_size`、`h` 均须为正整数；它们与 `levels` 元素接受 Python / NumPy 整数，拒绝布尔与 `np.timedelta64` 时长。
- **`TSB` 平滑系数**：`alpha_d`、`alpha_p` 须为 `[0, 1]` 闭区间内的有限实数（含 Python / NumPy 整数与浮点）。在转为 Python `float` 前按原精度校验范围，因此会拒绝扩展精度越界值（如 `nextafter(longdouble(1), 2)` 与近负零）；`-0.0` 归为 `0.0`。拒绝布尔、时长、复数、字符串、`NaN`/`inf`、越界值及转浮点溢出的大整数。
- **`levels`**：`None` 或非空、无重复的 `1..99` 整数百分数一维序列（输出按升序组织）。`WindowAverage`、`CrostonClassic`、`CrostonSBA`、`TSB` 在校验 `h` 后、读取 `y` 前拒绝非 `None` 的 `levels`。
- **单序列输入**：`y` 须为数值型一维序列或数组（非布尔）。
- **批量输入**：`histories` 须为非空、等长、数值型二维输入（拒绝空批、非二维、参差列表、布尔、字符串、复数、对象、时长）。混型 Python 列表按 NumPy 规则升格（注意 `int` 与 `bool` 混排在 `np.asarray` 中会被升格为整数，同单序列约定）。

## 失败语义

| 场景 | 异常类型 | 结构化字段 |
|---|---|---|
| 规格构造参数非法（`season_length`、`window_size`、`alpha_d`、`alpha_p`）或直调 `h` 非法 | `ValueError` 子类 | `.code == "invalid_option"`，`.context == {"parameter": <参数名>}` |
| `forecast_batch` 任意行含非有限值（全部规格）或负值（间歇法） | `ValueError` 子类 | `.code == "invalid_data"`，`.context == {"row": r, "column": c}`（按行优先首个非法位置） |
| `forecast_batch` 计算产出非有限输出 | `FloatingPointError` 子类 | `.context == {"row": r}`（静默无警告） |
| `WindowAverage` / `CrostonClassic` / `CrostonSBA` / `TSB` 单序列产出非有限输出 | `FloatingPointError` | 无（静默无警告） |
| 历史不足、单序列非法 `y`/`levels`、对不支持原生区间的规格传 `levels`、批量空/非二维/参差/非数值 | `ValueError` | 无保证原因码 |
| 传入未知规格对象 | `TypeError` | 无 |

`forecast_batch` 原子校验整批：先检查规格与 `h`、维度与类型、历史长度，再检查全矩阵有限性（扩展精度超 `float64` 范围的值按非有限值定位），最后对间歇法检查负值。

## 当前限制

- **最短历史零宽区间**：当历史恰为最短长度（`Naive` 仅 1 点或 `SeasonalNaive(p)` 仅 `p` 点）时，无滞后 `p` 差分可用，`sigma=0`，返回上下界等于点预测的零宽区间；这不代表预测没有风险。
- 原生区间为模型名义双侧正态区间，不承诺实际覆盖率，不裁负值，不含历史误差校准。
- `Naive` 与 `SeasonalNaive` 的单序列接口不拦截 `NaN`/`inf` 输入或输出（`forecast_batch` 已对全部规格统一拒绝非有限输入）。
- `WindowAverage`、`CrostonClassic`、`CrostonSBA`、`TSB` 不提供原生预测区间；窗口不足直接报错，不自动降级或补 `NaN`。
- `forecast_batch` 仅支持等长二维点预测，且间歇需求法仍逐行递推，不保证所有模型加速。
