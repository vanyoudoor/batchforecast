# BatchForecast

**批量时间序列预测与自动选模工具。**

把多个商品或指标的历史数据放进一张表，一次算出未来预测；还能自动比对历史表现，为每条序列挑出回测误差最小的模型。 [English](README.md)

## 一行预测

```python
import batchforecast as bf
from batchforecast.datasets import sales

result = bf.forecast(sales, h=7, levels=[90])
print(result.head())
```

内置数据有三家店。得到一张 21 行的表，每家店每天一行：`unique_id, ds, forecast, lower_90, upper_90, model`。不需要区间就省略 `levels`。直接用 `result.to_csv("forecast.csv", index=False)` 保存。

**换成自己的数据：** `bf.forecast("sales.csv", h=7)`。UTF-8 文件只含编号、日期和数值三列 `unique_id,ds,y`，保留 `001` 和 `NA`。默认按天，每家店至少需要连续 35 天来完成本例的四轮回测和预测。不补缺日，不忽略坏数据；各店从自己的最后一天往后推算。其他频率请指定 `freq`。

- 默认 `mode="fast"` 在日数据上比较上一天和上周同一天，按各店四个不重叠窗口的逐日平均绝对误差选优。按周或整数期预测时只用上一期，季节周期可在专业入口自定。
- `mode="accurate"` 额外比较 AutoETS 和 AutoARIMA，需同时装好两个原生包。计算更慢，可能需要更长历史，不保证更准。只安装扩展不会改变默认预测。
- 要自己挑模型、比较采购周总量与逐日需求、隔离坏数据？从[专业指南](GUIDE.md)或[连续更新示例](examples/updates.py)开始。两个入口共用相同的计算算法。

## 安装

本次预编译包适用于 Linux x86-64、glibc 2.34+、兼容的 C++ 运行库和标准 CPython 3.12、3.13 或 3.14。选与解释器匹配的一套。主包为 rc2，六个独立包仍为 rc1。

0.5.0rc2 尚未上架 PyPI。请用标准 CPython 3.12–3.14 的新虚拟环境，不要混装同版本号的不同构建。以下两种方式选一种。

**Intel Mac 使用 AutoARIMA**：请先在空环境中[安装 OpenBLAS 版 NumPy 和 SciPy](docs/compatibility.md#intel-mac)。默认 Accelerate 版本可能让同一组输入的重复拟合结果不同。

**已有匹配的预编译包？** 在含有 `wheels/` 的安装包目录执行以下命令（Bash）。该目录应只含当前平台和 Python 版本的七个项目 wheel。一次装齐基础版和两个可选模型，无需编译器或 Eigen。第三方依赖仍需从索引或本地缓存获取；缺少兼容 wheel 会停止安装。

```bash
sha256sum -c SHA256SUMS
python -m pip install --only-binary=:all: wheels/*.whl
python -m pip check
python -I examples/first.py
```

**只有源码？** 在源码根目录安装基础版，包含表格接口、六个基础模型及四个独立模块，无需编译扩展。

```bash
python -m pip install ./packages/series_plan ./packages/ts_baselines ./packages/ts_calibration ./packages/ts_eval .
```

**可选安装：AutoETS 和 AutoARIMA**（不含于基础版）。构建前请查看[平台验证说明](docs/compatibility.md)。

装好上述基础包后，如需从本地源码树构建安装任一或两个可选包，需准备 C++20 编译器并通过 `EIGEN_INCLUDE_DIR` 显式指定含 `Eigen/Dense` 的外置 Eigen 3.4.1 头文件根目录（构建过程不会自动下载 Eigen）：

```bash
export EIGEN_INCLUDE_DIR=/path/to/eigen-3.4.1
python -m pip install ./packages/ts_ets ./packages/ts_arima
```

若从包含可选 wheel 的本地目录或索引安装，可使用 `batchforecast[ets]`、`batchforecast[arima]` 或 `batchforecast[ets,arima]`。

## 专业入口：自选模型与评分规则

```python
from batchforecast.datasets import sales
from batchforecast.models import Naive, SeasonalNaive, WindowAverage
from batchforecast.pro import Forecaster

fc = Forecaster(models=[Naive(), SeasonalNaive(7), WindowAverage(14)], freq="D")
daily = fc.select(sales, h=7)
weekly = daily.reselect(score_unit="window_total")
print(daily.forecast)
print(weekly.summary)
```

逐日调度和整周采购可以有不同赢家。`reselect` 复用已算好的预测，不重新拟合。[专业 API](docs/api.md) 另提供只预测、只回测和会话更新。

## 为什么选择 BatchForecast？

BatchForecast 是源自 [StatsForecast](https://github.com/Nixtla/statsforecast) 的独立衍生项目。五个基础发行物不包含改编自上游的原生模型包，也不依赖 StatsForecast；可选 `batchforecast-ets`（`AutoETS`）与 `batchforecast-arima`（`AutoARIMA`）均为独立的本地准备包。

**你可以用它完成从回测、逐商品选模到批量预测的整个流程，也可以只取需要的模块，接入已有项目。**

| 对比项 | BatchForecast | StatsForecast 2.1.1 |
|---|---|---|
| 设计重点 | 批量预测、逐商品选模与模块复用 | 丰富的统计模型与大规模预测 |
| 安装方式 | 各模块独立，按需安装 | 统一安装完整预测库 |
| 使用方式 | 用表格批量预测，或直接传数组调用单个算法 | 以表格预测接口为主 |
| 自动选模 | 用回测为每个商品选出模型并预测 | 无 |
| 名单与截止日 | 标出漏报、多报或截止日期不符的商品 | 无 |
| 会话缓存 | 重交全表时复用未变商品的预测结果 | 无 |

后三行的“无”指没有对应的内置流程。

## 专业用例

点击具体场景即可展开查看代码。各示例均可独立运行。

### 1. 要预测几十上百个商品，还在一个个单算？一张表一次出结果，自带区间估算，单条缺数也不影响其余商品

<details>
<summary>按天预测并估算 90% 波动区间，导出 CSV 给 Excel</summary>

装好基础版（`base`）即可独立运行。用最近 3 天平均销量预测未来 2 天，并用历史误差自动估算 90% 上下界（即使 `WindowAverage` 本身不带解析区间也能算）。

```python
import pandas as pd
from batchforecast.models import WindowAverage
from batchforecast.pro import Forecaster, friendly_errors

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
    # sales = "sales.csv"
    # levels=[90] 请求 90% 区间；calibration_windows=2 用过去 2 段历史误差估算上下界
    res = model.forecast(sales, h=2, levels=[90], calibration_windows=2)
# 改成你的输出文件名；mode="x" 防止误覆盖已有文件
res.candidates.to_csv("daily_forecast.csv", index=False, encoding="utf-8-sig", mode="x")
print(res.candidates)
```

表格只需三列：商品编号 `unique_id`、日期 `ds`、销量 `y`。导出后的 `daily_forecast.csv` 可直接用 Excel 打开。

</details>

<details>
<summary>一个商品少了一周数据，其他商品照常预测</summary>

从 A 的历史中删去一周。设置 `errors="isolate"`，分别拿到 B 的预测和 A 的失败记录。

```python
from batchforecast.models import Naive, SeasonalNaive
from batchforecast.pro import Forecaster
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models=[Naive(), SeasonalNaive(3)], freq="W-MON")
result = fc.select(
    df.drop(index=3), h=2, windows=2, step=2, errors="isolate"
)
print(result.status)
print([(e.entity_id, e.code) for e in result.failures])
print(result.summary)
```

状态为 `partial`：A 报 `missing_time`，B 未来两周的预测合计为 **4**。默认不启用隔离，遇错会停止。

</details>

### 2. 不同商品规律各异，拿不准该用哪种模型？自动用历史数据试跑，按你的业务目标逐个选模

<details>
<summary>按“每周准”还是“两周总数准”？换一个参数自动选出不同模型</summary>

排班更关心每周分别卖多少，备货更关心两周总共卖多少。程序会把历史切成几段做模拟测试（回测），根据你关心的口径自动为每个商品挑出误差更小的模型。

```python
from batchforecast.models import Naive, SeasonalNaive
from batchforecast.pro import Forecaster
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(3)}, freq="W-MON")
# h=2 每次预测 2 周；windows=2 测过去两段历史；step=2 两段不重叠
plan = dict(h=2, windows=2, step=2)
# 默认按每周误差选；score_unit="window_total" 改为按两周总量的误差选
weekly = fc.select(df, **plan)
order = weekly.reselect(score_unit="window_total")
print(weekly.summary)
print(order.summary)
print(order.forecast)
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
from batchforecast.models import CrostonClassic, CrostonSBA, TSB
from batchforecast.pro import Forecaster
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
result = sparse.select(slow_sales, h=2, windows=2, step=2)
print(result.scores)
print(result.forecast)
```

这三种方法要求销量不能为负数；漏记或断货导致的缺数不要直接填成 0。

</details>

### 3. 商品都报齐了吗？核对名单，再查每个商品是否更新到截止日

<details>
<summary>整份文件里都没有 B，怎么发现漏报？</summary>

缺期检查找不到一行都没报的商品。用独立的商品清单提供预期编号。

```python
from batchforecast.models import Naive
from batchforecast.pro import Forecaster, ForecastError
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models=[Naive()], freq="W-MON")
only_a = df[df.unique_id == "A"]
try:
    fc.select(only_a, h=2, windows=2, expected_ids=["A", "B"])
except ForecastError as exc:
    if exc.code != "roster_mismatch":
        raise
    print(exc.context)
```

检查结果为 `{"missing": ["B"], "extra": []}`。名单不符会阻止整批预测，即使启用了隔离模式。

</details>

<details>
<summary>B 有记录，但销量少更新了一周</summary>

两个商品都在表里，但 B 只更新到 2 月 9 日。要求每条历史都截止于 2 月 16 日。

```python
import pandas as pd
from batchforecast.models import Naive, SeasonalNaive
from batchforecast.pro import Forecaster
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models=[Naive(), SeasonalNaive(3)], freq="W-MON")
late = df.drop(df[df.unique_id == "B"].index[-1])
result = fc.select(
    late, h=2, windows=2, step=2,
    expected_cutoff=pd.Timestamp("2026-02-16"), errors="isolate",
)
for error in result.failures:
    print(error.entity_id, error.code, error.context.get("actual_cutoff"))
print(result.summary)
```

B 报 `cutoff_mismatch`。结果中只有 A，避免把起算日期相差一周的预测混在一起。

</details>

### 4. 修正了一个商品的历史销量，需要把所有商品重新预测一遍吗？

不需要。在同一会话中重新提交完整数据，BatchForecast 会自动识别变化，只重算受影响的商品。对上次预测成功且数据未变的商品，直接复用上次的结果。更换模型或指定的截止日期时，请新建会话。

<details>
<summary>修订 B，自动复用 A 的预测，不用自己记录改了哪些行</summary>

把 B 最后一周的销量从 2 更正为 4，仍然提交 A 和 B 的完整历史。

```python
from batchforecast.models import Naive, SeasonalNaive
from batchforecast.pro import Forecaster
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models=[Naive(), SeasonalNaive(3)], freq="W-MON")
session = fc.session(h=2, windows=2, expected_ids=["A", "B"])
print(session.update(df).summary)

revised = df.copy()
revised.loc[(revised.unique_id == "B") & (revised.ds == "2026-02-16"), "y"] = 4
updated = session.update(revised)
print(updated.summary, updated.cache_report)
```

B 未来两周的预测合计从 **4 变为 8**，A 复用上次结果，仍为 **10**。

</details>

<details>
<summary>修订时漏了一周，会不会误用上次的预测？</summary>

先提交两条完整历史，再从 A 中删掉一周。

```python
from batchforecast.models import Naive, SeasonalNaive
from batchforecast.pro import Forecaster
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models=[Naive(), SeasonalNaive(3)], freq="W-MON")
session = fc.session(h=2, windows=2, expected_ids=["A", "B"])
session.update(df)
broken = session.update(df.drop(index=3))
print(broken.status, broken.summary, broken.cache_report)
print([(e.entity_id, e.code) for e in broken.failures])

fixed = session.update(df)
print(fixed.status, fixed.summary, fixed.cache_report)
```

A 因缺期失败后，旧结果会从缓存中移除，这一批只返回 B。补回缺失的一周后，A 会重新计算，结果中又有两个商品。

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
| [`batchforecast_ets`](packages/ts_ets/README.md) | 独立模块（不含于 `base`） | 单序列 AutoETS 预测、原生区间与诊断 | NumPy, SciPy, statsmodels |
| [`batchforecast_arima`](packages/ts_arima/README.md) | 独立模块（不含于 `base`） | 单序列 AutoARIMA 预测、原生区间与诊断 | NumPy, SciPy, statsmodels, pandas, coreforecast |

## 模型能力

| 模型 | 适合什么数据 | 安装方式 | 点预测 | 自带预测区间 |
|---|---|---|---|---|
| `Naive` | 变化平缓，直接延续最新一期数值作参考 | `base` | ✓ | ✓ |
| `SeasonalNaive` | 有固定周期（如每周、每年重复） | `base` | ✓ | ✓ |
| `WindowAverage` | 短期波动大，取最近几期平均更稳 | `base` | ✓ | — |
| `CrostonClassic`, `CrostonSBA`, `TSB` | 很多期销量为零的慢销/间歇商品 | `base` | ✓ | — |
| `AutoETS` | 自动选择误差/趋势/季节组件 | `ets` extra（`batchforecast-ets==0.5.0rc1`） | ✓ | ✓ |
| `AutoARIMA` | 自动差分与逐步 AICc 选阶 ARIMA | `arima` extra（`batchforecast-arima==0.5.0rc1`） | ✓ | ✓ |

五个基础发行物不包含 `AutoETS` 或 `AutoARIMA`。两者位于本仓源码树内的独立可选包 `batchforecast-ets` 与 `batchforecast-arima` 中（按需加载，包括 accurate 模式），可单独安装，也可同场使用：

```python
import numpy as np
import pandas as pd
from batchforecast.models import AutoARIMA, AutoETS, SeasonalNaive
from batchforecast.pro import Forecaster

t = np.arange(64)
y = (
    40
    + t * 0.15
    + np.array([3.0, -2.0, 1.0, -2.0])[t % 4]
    + np.random.default_rng(17).normal(size=len(t))
)
df = pd.DataFrame({"unique_id": ["S1"] * 64, "ds": np.arange(1, 65), "y": y})

fc = Forecaster(models=[SeasonalNaive(4), AutoARIMA(4), AutoETS(4)], freq=1)
res = fc.select(df, h=4, windows=2, step=4, levels=[80])
print(res.summary)
```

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
| 运行环境 | CPython 3.12–3.14，[兼容性检查](docs/compatibility.md)：Linux 和 Windows x64、macOS arm64 和 Intel（注意数值库要求） |

尚未公开发布。项目自有部分采用 [Apache-2.0](LICENSE) 许可（见 [NOTICE](NOTICE)）。非 StatsForecast 官方版本，也不追求全接口替换。

### 参与改进

遇到问题或有建议？反馈时请附上版本、系统环境、安装配置、最小可运行代码和预期结果（请用示例数据代替真实销售记录）。

![Built with Consensus](https://img.shields.io/badge/Built_with-Consensus-52796F?style=flat)
