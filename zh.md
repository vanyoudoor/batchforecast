# BatchForecast

**批量时间序列预测与自动选模工具。**

把多个商品或指标的历史数据放进一张表，一次算出未来预测；还能自动比对历史表现，为每条序列挑出回测误差最小的模型。 [English](README.md)

## 安装

0.5.0rc1 尚未上架 PyPI。请在 CPython 3.12–3.14 的新虚拟环境中，从源码根目录安装。包含表格接口、六个基础模型及四个独立模块，无需自行编译扩展。

```bash
python -m pip install ./packages/series_plan ./packages/ts_baselines ./packages/ts_calibration ./packages/ts_eval .
```

## Quick Start

用内置的三店模拟销量预测未来 7 天，不需要准备文件。

```python
from batchforecast import Forecaster, SeasonalNaive
from batchforecast.datasets import sales

fc = Forecaster(models=[SeasonalNaive(7)], freq="D")
print(fc.forecast(sales, h=7).future)
```

结果共 21 行。数据按天记录（`freq="D"`），预测时沿用上周同一天的销量（`SeasonalNaive(7)`），向后预测 7 天（`h=7`）。

**不知道选哪种方法？** 比较最近一天、上周同一天和最近 14 天的均值，让程序按店选模：

```python
from batchforecast import Forecaster, Naive, SeasonalNaive, WindowAverage
from batchforecast.datasets import sales

fc = Forecaster(models=[Naive(), SeasonalNaive(7), WindowAverage(14)], freq="D")
print(fc.select_forecast(sales, h=7).summary)
```

每店一行，列出选中的模型与未来 7 天的合计。默认回测四个不重叠的 7 天，按逐日误差选模。要按整周总量误差选，加 `score_unit="window_total"`。

## 为什么选择 BatchForecast？

BatchForecast 是源自 [StatsForecast](https://github.com/Nixtla/statsforecast) 的独立衍生项目。本版不包含改编自上游的原生模型包，也不依赖 StatsForecast。

**你可以用它完成从回测、逐商品选模到批量预测的整个流程，也可以只取需要的模块，接入已有项目。**

| 对比项 | BatchForecast | StatsForecast 2.1.1 |
|---|---|---|
| 设计重点 | 批量预测、逐商品选模与模块复用 | 丰富的统计模型与大规模预测 |
| 安装方式 | 各模块独立，按需安装 | 统一安装完整预测库 |
| 使用方式 | 用表格批量预测，或直接传数组调用单个算法 | 以表格预测接口为主 |
| 按回测表现逐商品自动选模并返回预测 | 支持按每期误差或整段总量误差选模 | 无 |
| 预测前核对预期商品名单和统一截止日期 | 漏报、多报或数据未更新到指定日期时指出具体商品 | 无 |
| 整批重交时自动复用未变序列的结果 | 同一会话内只重算有变化的序列 | 无 |

## 优点与用例

点击具体场景即可展开查看代码。各示例均可独立运行。

### 1. 要预测几十上百个商品，还在一个个单算？一张表一次出结果，自带区间估算，单条缺数也不影响其余商品

<details>
<summary>按天预测并估算 90% 波动区间，导出 CSV 给 Excel</summary>

装好基础版（`base`）即可独立运行。用最近 3 天平均销量预测未来 2 天，并用历史误差自动估算 90% 上下界（即使 `WindowAverage` 本身不带解析区间也能算）。

```python
import pandas as pd
from batchforecast import Forecaster, WindowAverage, friendly_errors

dates = pd.date_range("2026-02-01", periods=7, freq="D")
sales = pd.DataFrame({
    "unique_id": ["A"] * 7 + ["B"] * 7,
    "ds": list(dates) * 2,
    "y": [10, 12, 11, 14, 13, 15, 14,  4, 5, 4, 6, 5, 7, 6],
})
# freq="D" 表示按天；WindowAverage(3) 取最近 3 天均值
with friendly_errors():
    model = Forecaster(models={"avg3": WindowAverage(3)}, freq="D")
    # 换用自己的 CSV：先设置正确频率，再取消下行注释
    # sales = model.read_csv("sales.csv")
    # levels=[90] 请求 90% 区间；calibration_windows=2 用过去 2 段历史误差估算上下界
    res = model.forecast(sales, h=2, levels=[90], calibration_windows=2)
# 改成你的输出文件名；mode="x" 防止误覆盖已有文件
res.points.to_csv("daily_forecast.csv", index=False, encoding="utf-8-sig", mode="x")
print(res.points)
print(res.intervals)
```

表格只需三列：商品编号 `unique_id`、日期 `ds`、销量 `y`。导出后的 `daily_forecast.csv` 可直接用 Excel 打开。

</details>

<details>
<summary>定期更新数据时，防缺期漏商品，改 1 条只重算 1 条</summary>

用 `fc.session(...)` 开启会话，可同时核对预期商品清单和共同截止日期；遇到某个商品缺数时只隔离缺数的商品，修复或只改一个商品再提交时，未变商品直接复用上次结果。

```python
import pandas as pd
from batchforecast import Forecaster, Naive, SeasonalNaive
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(3)}, freq="W-MON")
# expected_ids 防整店漏报；expected_cutoff 检查所有商品是否都更新到同一天
session = fc.session(
    h=2, n_windows=2, step_size=2,
    expected_ids=["A", "B"],
    expected_cutoff=pd.Timestamp("2026-02-16"),
)
# 1）模拟 A 缺了一周：自动标出缺口，同时照常交付 B 的预测
partial = session.update(df.drop(index=3))
print(partial.status, [(e.entity_id, e.code) for e in partial.failures])
print(partial.points)

# 2）补齐后提交完整表；之后只修订 B 的最新销量，A 直接复用不重算
fixed = session.update(df)
revised = df.copy()
revised.loc[(revised.unique_id == "B") & (revised.ds == "2026-02-16"), "y"] = 4
updated = session.update(revised)
print(updated.status)
print(updated.points)
```

每次只需提交最新完整表，不用自己记录“改了哪几行”。更换模型或截止日期时，重新建一个 `session` 即可。

</details>

### 2. 不同商品规律各异，拿不准该用哪种模型？自动用历史数据试跑，按你的业务目标逐个选模

<details>
<summary>按“每周准”还是“两周总数准”？换一个参数自动选出不同模型</summary>

排班更关心每周分别卖多少，备货更关心两周总共卖多少。程序会把历史切成几段做模拟测试（回测），根据你关心的口径自动为每个商品挑出误差更小的模型。

```python
from batchforecast import Forecaster, Naive, SeasonalNaive
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(3)}, freq="W-MON")
# h=2 每次预测 2 周；n_windows=2 测过去两段历史；step_size=2 两段不重叠
plan = dict(h=2, n_windows=2, step_size=2)
# 默认按每周误差选；score_unit="window_total" 改为按两周总量的误差选
weekly = fc.select_forecast(df, **plan)
order = fc.select_forecast(df, **plan, score_unit="window_total")
print(weekly.summary)
print(order.summary)
print(order.points)
```

| 商品 A 的选模标准 | last 平均误差 | cycle 平均误差 | 选出的模型 → 未来两周预测 |
|---|---:|---:|---|
| 按每周误差 | 1.25 | 2.50 | last → 5 + 5 = **10** |
| 按两周总量误差 | 1.50 | 0 | cycle → 3 + 2 = **5** |

商品 B 在两种标准下都选 `last`（合计 4）。查看 `order.scores` 可看详细得分，查看 `order.history` 可核对历次试跑明细。（预测结果是预期需求，实际订货还需结合库存。）

</details>

<details>
<summary>很多周销量为零（慢销品），同场比较三种专用方法</summary>

经常卖不出货、有很多零销量的商品，普通方法容易失真。下面把专门针对慢销数据的三种方法（`CrostonClassic`、`CrostonSBA`、`TSB`）放在一起比较，自动选出表现更好的一个。

```python
from batchforecast import Forecaster, CrostonClassic, CrostonSBA, TSB
from batchforecast.datasets import weekly_sales as df

# 这里构造了一组多零销量的演示数据；用自己的非负销量表时改为 slow_sales = df
slow_sales = df.assign(y=[0, 6, 0, 0, 3, 0, 0,  0, 0, 2, 0, 0, 0, 2])
# 按数据改频率；TSB 的 alpha_d 控制单次销量平滑，alpha_p 控制有销量概率平滑
sparse = Forecaster(models={
    "classic": CrostonClassic(),
    "sba": CrostonSBA(),
    "tsb": TSB(alpha_d=0.2, alpha_p=0.1),
}, freq="W-MON")
# 默认用平均绝对误差（MAE）打分，也可加 metric="mse"；selected=True 即入选
result = sparse.select_forecast(slow_sales, h=2, n_windows=2, step_size=2)
print(result.scores)
print(result.points)
```

这三种方法要求销量不能为负数；漏记或断货导致的缺数不要直接填成 0。

</details>

### 3. 已经有自己的预测脚本，不想为了几个算法重构代码？直接调用纯预测函数，传数组就拿结果，不绑 pandas

<details>
<summary>输入一串历史数字，同时拿到点预测和 90% 原生区间</summary>

装了基础版，或只单装 `batchforecast_baselines` 都能运行。日期、商品编号和打分全留在你原来的程序里，传进历史列表就能拿到预测值和上下界。

```python
from batchforecast_baselines import SeasonalNaive, forecast_with_intervals

# 把 2 改成你数据的周期长度；levels 可一次传多个百分数，如 [80, 95]
def predict_range(history, horizon):
    return forecast_with_intervals(history, SeasonalNaive(2), h=horizon, levels=[90])

# 传入按时间从早到晚排列的历史数值，以及要预测的步数；依次打印点预测、90% 下界和上界
res = predict_range([2, 8, 4, 6], 3)
print(res.mean.tolist())
print(res.lower[90].round(2).tolist())
print(res.upper[90].round(2).tolist())
```

</details>

<details>
<summary>把多条等长历史放进二维数组，一次批量算完</summary>

装了基础版，或只单装 `batchforecast_baselines` 都能运行。每行是一条序列，一次向量化调用直接返回全部预测结果。

```python
from batchforecast_baselines import WindowAverage, forecast_batch

# 换成你的数据：每行一个商品，从左到右按时间排序，要求长度相同
sales = [[2, 3, 6, 9], [1, 2, 4, 6]]
# WindowAverage(3) 取最近 3 期均值，h=2 向后预测 2 期
print(forecast_batch(sales, WindowAverage(3), h=2).tolist())  # [[6.0, 6.0], [4.0, 4.0]]
```

如果各条序列长度不一致，逐条调用 `forecast_series` 即可。

</details>

### 4. 只需要预测或评分？按需安装独立模块，也可以组合使用

<details>
<summary>只装 1 个预测模块 batchforecast_baselines，不装主包和 pandas</summary>

在新环境中，从源码根目录执行 `python -m pip install ./packages/ts_baselines`.

```python
from batchforecast_baselines import TSB, forecast_batch

# 换成你的数据：每行一个商品，从左到右按时间排序，要求等长且非负
sales = [[0, 4, 0, 0], [0, 0, 0, 4]]
# 按需调整平滑系数和预测步数 h
print(forecast_batch(sales, TSB(alpha_d=0.2, alpha_p=0.5), h=2).tolist())
# [[0.5, 0.5], [2.0, 2.0]]
```

</details>

<details>
<summary>只装预测和评分 2 个模块，拿自己的模型与基线同场打分</summary>

使用基础版，或从源码根目录只安装两个模块： `python -m pip install ./packages/ts_baselines ./packages/ts_eval`.

```python
from batchforecast_baselines import SeasonalNaive, forecast_series
from batchforecast_eval import evaluate_and_select

# 换成你的历史数据、后续真实值，以及你自己的模型当时给出的预测
history = [2, 8, 4, 6]
actual = [4, 7]
custom = [5, 5]
# 修改周期长度（这里为 2），预测步数与真实值长度保持一致
baseline = forecast_series(history, SeasonalNaive(2), h=len(actual))
keys = [(len(history), len(history) + i + 1) for i in range(len(actual))]
scores = evaluate_and_select(keys, actual, {
    "seasonal": list(zip(keys, baseline, strict=True)),
    "custom": list(zip(keys, custom, strict=True)),
})
print(scores.winner)  # seasonal
```

</details>

## 可独立安装模块

既可以安装完整项目（表格入口），也可以按需单独安装下面任意一个独立模块。点击模块名可查看完整接口文档与参数细节。

| 模块（接口文档） | 类型 | 能做什么 | 直接依赖 |
|---|---|---|---|
| [`batchforecast`](docs/api.md) | 完整项目（`base` 入口） | 表格批量预测、自动选模、区间、缺数隔离与增量会话 | NumPy, pandas 及下方 4 个含于 `base` 的独立模块 |
| [`batchforecast_baselines`](packages/ts_baselines/README.md) | 独立模块（含于 `base`） | 6 种基础预测方法，支持单条（含原生区间）或二维数组批量算 | NumPy |
| [`batchforecast_eval`](packages/ts_eval/README.md) | 独立模块（含于 `base`） | 把预测和真实值对齐打分，自动选出误差最小的模型 | 仅标准库 |
| [`batchforecast_calibration`](packages/ts_calibration/README.md) | 独立模块（含于 `base`） | 根据历史预测误差，估算未来各步的上下界 | 仅标准库 |
| [`batchforecast_series_plan`](packages/series_plan/README.md) | 独立模块（含于 `base`） | 检查时间列是否连续，生成未来网格与回测窗口 | NumPy |

## 模型能力

| 模型 | 适合什么数据 | 安装方式 | 点预测 | 自带预测区间 |
|---|---|---|---|---|
| `Naive` | 变化平缓，直接延续最新一期数值作参考 | `base` | ✓ | ✓ |
| `SeasonalNaive` | 有固定周期（如每周、每年重复） | `base` | ✓ | ✓ |
| `WindowAverage` | 短期波动大，取最近几期平均更稳 | `base` | ✓ | — |
| `CrostonClassic`, `CrostonSBA`, `TSB` | 很多期销量为零的慢销/间歇商品 | `base` | ✓ | — |

本版不包含 AutoARIMA 或 AutoETS。

预测区间给出未来可能的波动范围。对于未自带区间的模型，在表格接口中传入 `levels=[90], calibration_windows=2` 即可用历史误差自动估算（需有足够的历史数据，区间按每期分别给出）。

## 使用指南与参考

### 进阶指南与示例

- [使用手册 (`GUIDE.md`)](GUIDE.md)：从安装、选模、名单校验到会话更新的完整实战

### 技术速查

| 项目 | 说明 |
|---|---|
| 数据格式 | 表格需恰好包含三列：`unique_id`（编号）、`ds`（时间）、`y`（数值）；时间连续，不能有空值或无穷大 |
| 时间频率 | 支持按小时 `h`、按天 `D`、按周 `W-MON` 至 `W-SUN`、按月末 `ME`，或整数期号 `"1"`（也支持整数 `1`） |
| 打分与选模 | 支持平均绝对误差 `MAE` 和均方误差 `MSE`；同分优先排在前面的模型。建议另留测试期核验最终效果 |
| 运行环境 | CPython 3.12–3.14，已在 Linux x86_64 测试；Windows 和 macOS 待验证 |

尚未公开发布。项目自有部分采用 [Apache-2.0](LICENSE) 许可（见 [NOTICE](NOTICE)）。非 StatsForecast 官方版本，也不追求全接口替换。

### 参与改进

遇到问题或有建议？反馈时请附上版本、系统环境、安装配置、最小可运行代码和预期结果（请用示例数据代替真实销售记录）。

![Built with Consensus](https://img.shields.io/badge/Built_with-Consensus-52796F?style=flat)
