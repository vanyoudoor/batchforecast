# BatchForecast

**批量时间序列预测与自动选模工具。**

把多个商品或指标放进一张表一次出预测，或自动按历史回测误差为每条序列挑出最优模型。

[v0.5.1](https://github.com/vanyoudoor/batchforecast/releases/tag/v0.5.1) · [PyPI](https://pypi.org/project/batchforecast/) · CPython 3.12–3.14 · [Apache-2.0](LICENSE) · [English](README.md)

## 快速开始

### 一行预测

```python
import batchforecast as bf
from batchforecast.datasets import sales

result = bf.forecast(sales, h=7, levels=[90])
print(result.head())
```

返回一张包含 `unique_id, ds, forecast, lower_90, upper_90, model` 的表（不需要区间可省略 `levels`，可直接 `result.to_csv("forecast.csv", index=False)` 保存）。换用本地三列 CSV（`unique_id,ds,y`）只需写 `bf.forecast("sales.csv", h=7)`；装好 `batchforecast-models` 后，可传 `mode="accurate"` 纳入 `AutoETS` 和 `AutoARIMA`。数据要求、频率与模式细节见[使用手册](GUIDE.md)。

### 专业入口：自选模型与评分规则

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

自定候选模型，用 `reselect` 在逐日调度与整周采购口径间切换而无需重训，也支持输入校验和会话增量更新。两个入口共用同一套底层算法，完整接口见[API 文档](docs/api.md)。

## 安装

在标准 CPython 3.12–3.14 的全新虚拟环境中，注意直接从 PyPI 安装拿到的是**历史已发布的 `v0.5.1` 版本**，**并非**当前六包开发树：

```bash
# 从 PyPI 安装历史已发 v0.5.1（非当前开发树）
python -m pip install batchforecast
```

<details>
<summary>当前开发树（未发布的本地 wheel：五包基础或六包完整）</summary>

当前六包开发树（内部同号 `0.5.1`，**尚未发布至 PyPI**）将三个可选原生模型合并为 `batchforecast-models`（命名空间 `batchforecast_models.{ets,arima,theta}`）。请从只含**一套**目标平台/CPython 版本的干净 `./wheels` 目录直接传入本地 `.whl` 文件路径（不要用 `--find-links`：pip 不会优先本地目录，仍可能选中 PyPI 同号主包或基础包）；三方依赖仍可联网获取：

```bash
# 完整安装（POSIX shell 会展开单个模型 wheel；PowerShell、cmd 或目录含多版本轮时请手动列出精确文件名）
python -m pip install --only-binary=:all: \
  ./wheels/batchforecast-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_series_plan-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_baselines-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_calibration-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_eval-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_models-0.5.1-*.whl
```

去掉最后一行 `batchforecast_models` 文件即为五包纯 Python 基础安装。兼容别名 `batchforecast[ets]`、`batchforecast[arima]`、`batchforecast[theta]` 均会安装完整的 `batchforecast-models==0.5.1`（不再依赖旧分包）。验证命令与源码构建见[安装指南](docs/install.md)。

</details>

历史 `v0.5.1` 的纯 Python 基础模块也可从 PyPI 单独安装（例如 `python -m pip install batchforecast-baselines`）。`batchforecast-models` 源码编译（需 C++20 与 `EIGEN_INCLUDE_DIR`）及历史已发 `v0.5.1` 归档包说明见[安装指南](docs/install.md)。Intel Mac 安装 AutoARIMA 前请先读[平台说明](docs/compatibility.md)。

## 为什么选择 BatchForecast？

BatchForecast 是源自 [StatsForecast](https://github.com/Nixtla/statsforecast) 的独立项目。五个基础包仅依赖 Python/NumPy/pandas，不依赖 StatsForecast；`AutoETS`、`AutoARIMA` 与 `AutoTheta` 统一放入可选包 `batchforecast-models`（当前开发树，尚未发布）。

你可以用它跑通从回测、逐序列选模到批量预测的完整流程，也可以只取其中某个独立模块接入已有项目。

| 对比项 | BatchForecast | StatsForecast 2.1.1 |
|---|---|---|
| 设计重点 | 批量预测、逐序列选模与模块复用 | 丰富的统计模型与大规模预测 |
| 安装方式 | 各模块独立，按需安装 | 统一安装完整预测库 |
| 使用方式 | 表格批量预测，或直接传数组调用单个模块 | 以表格预测接口为主 |
| 自动选模 | 按回测为每条序列选出模型并预测 | 无 |
| 名单与截止日校验 | 标出漏报、多报或截止日不符的序列 | 无 |
| 会话缓存 | 重交全表时自动复用未变序列的预测结果 | 无 |

后三行的“无”指没有对应的内置流程。

## 核心亮点

点击下方任意条目即可展开完整代码。各示例装好基础版即可独立运行。

### 1. 整表批量预测、校准区间与坏序列隔离

一张表一次预测全部商品，为无解析区间的模型自动用历史误差校准上下界；开启 `errors="isolate"` 后，单条序列缺数不会拖垮整批结果。

<details>
<summary>按天预测并估算 90% 波动区间，导出 CSV 给 Excel</summary>

用最近 3 天均值预测未来 2 天，并用历史误差估算 90% 区间（即使 `WindowAverage` 本身不带解析区间公式）。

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

只需 `unique_id`、`ds`、`y` 三列，导出的 `daily_forecast.csv` 可直接用 Excel 打开。

</details>

<details>
<summary>单个商品少了一周数据，其余商品照常预测</summary>

从 A 的历史中删去一周，设置 `errors="isolate"` 分别拿到 B 的预测和 A 的失败记录。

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

状态为 `partial`：A 报 `missing_time`，B 未来两周预测合计为 **4**。默认不启用隔离，遇错会停止整批。

</details>

### 2. 逐序列回测选模与不重训切换口径

按历史回测为每个商品选出最优模型，用 `reselect()` 在逐期误差和窗口总量误差间即时切换；也内置慢销品专用模型。

<details>
<summary>用 reselect() 对比“每周准”与“两周总量准”</summary>

排班看每周分别卖多少，备货看两周合计卖多少。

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

商品 B 在两种标准下都选 `last`（合计 4）。查看 `order.scores` 可看详细得分，`order.history` 可核对历史试跑明细。

</details>

<details>
<summary>慢销品与多零销量场景：同场比较三种专用方法</summary>

同场比较针对间歇需求的 `CrostonClassic`、`CrostonSBA` 与 `TSB`，自动挑出误差更小的模型。

```python
from batchforecast.models import CrostonClassic, CrostonSBA, TSB
from batchforecast.pro import Forecaster
from batchforecast.datasets import weekly_sales as df

# 构造一组多零销量演示数据；用自己的非负销量表时改为 slow_sales = df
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

三种方法要求销量非负；漏记或断货导致的缺失不要直接填成 0。

</details>

### 3. 交付防呆：名单与截止日校验

发布前自动拦下整条漏报的商品（`expected_ids`）或更新滞后的历史（`expected_cutoff`），避免起算日期错位的预测混进下游。

<details>
<summary>用 expected_ids 发现整条漏报的商品</summary>

缺期检查找不到一行都没报的商品，用独立名单传入预期编号即可校验。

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

返回 `{"missing": ["B"], "extra": []}`。名单不符即使开启隔离模式也会阻止整批预测。

</details>

<details>
<summary>用 expected_cutoff 拦下滞后一周的商品</summary>

两个商品都在表里，但 B 只更新到 2 月 9 日，要求全部历史截止于 2 月 16 日。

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

B 报 `cutoff_mismatch`，结果仅保留 A，避免混入起算日期相差一周的预测。

</details>

### 4. 增量会话与自动缓存复用

修正某条历史后直接重交全表：自动只重算有变化的序列、复用未变序列的预测；若某条序列变坏，自动清除旧缓存而不返回过期结果。

<details>
<summary>修订单个商品，自动复用未变商品的预测</summary>

把 B 最后一周销量从 2 改为 4 后重交全表。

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

B 未来两周预测合计从 **4 变为 8**，A 直接复用缓存，仍为 **10**。

</details>

<details>
<summary>数据缺期时自动清除旧缓存，修复后重算</summary>

先提交两条完整历史，删掉 A 的一周后再补回。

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

A 失败后旧缓存随即移除，该批只返回 B；补回缺失的一周后 A 自动重算并恢复。

</details>

## 可独立安装模块

既可以安装完整项目（表格入口），也可以按需单独安装下面任意模块。点击模块名查看完整接口与参数说明。

| 模块（接口文档） | 类型 | 能做什么 | 直接依赖 |
|---|---|---|---|
| [`batchforecast`](docs/api.md) | 完整项目（`base`） | 表格批量预测、自动选模、区间、坏序列隔离与增量会话 | NumPy、pandas 及下方 4 个 `base` 独立模块 |
| [`batchforecast_baselines`](packages/ts_baselines/README.md) | 独立模块（`base`） | 6 种基础模型，支持单条（含原生区间）或二维数组批量算 | NumPy |
| [`batchforecast_eval`](packages/ts_eval/README.md) | 独立模块（`base`） | 预测与真实值对齐打分，自动选出最优模型 | 仅标准库 |
| [`batchforecast_calibration`](packages/ts_calibration/README.md) | 独立模块（`base`） | 用历史误差估算未来各步上下界 | 仅标准库 |
| [`batchforecast_series_plan`](packages/series_plan/README.md) | 独立模块（`base`） | 检查时间轴连续性，生成未来网格与回测窗口 | NumPy |
| [`batchforecast_models`](packages/models/README.md) | 可选模块（`models` extra；兼容别名 `ets`/`arima`/`theta`） | 独立的 `ets`（`AutoETS`）、`arima`（`AutoARIMA`）、`theta`（`AutoTheta`，仅点预测）子包 | NumPy、SciPy、statsmodels、pandas、coreforecast（依赖并集；仅 `arima` 直接导入 `pandas` 与 `coreforecast`） |

## 模型能力

| 模型 | 适合什么数据 | 安装方式 | 点预测 | 原生区间 |
|---|---|---|---|---|
| `Naive` | 延续最新一期数值作基准 | `base` | ✓ | ✓ |
| `SeasonalNaive` | 固定周期重复（按周、按年等） | `base` | ✓ | ✓ |
| `WindowAverage` | 短期波动大，近期均值更稳 | `base` | ✓ | — |
| `CrostonClassic`, `CrostonSBA`, `TSB` | 多期为零的慢销/间歇需求 | `base` | ✓ | — |
| `AutoETS` | 自动选择误差/趋势/季节结构 | `models` extra | ✓ | ✓ |
| `AutoARIMA` | 自动差分与逐步 AICc 选阶 ARIMA | `models` extra | ✓ | ✓ |
| `AutoTheta` | 自动 Theta 点预测（仅通过 `Forecaster` 显式启用） | `models` extra | ✓ | — |

未自带原生区间的模型，可在表格接口中传 `levels=[90], calibration_windows=2`，用历史误差按步估算上下界。

<details>
<summary>示例：同场比较 AutoETS、AutoARIMA 与基础模型（需安装可选扩展）</summary>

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

</details>

## 文档与示例

- [使用手册 (`GUIDE.md`)](GUIDE.md)：从 CSV 规范、频率、选模、区间校准、增量会话到自动模型的完整实战
- [安装指南 (`docs/install.md`)](docs/install.md)：预编译 wheel、C++20 / Eigen 源码编译、extras 与 Intel Mac 说明
- [API 文档 (`docs/api.md`)](docs/api.md)：完整函数签名、返回结构、错误码与边界说明
- [平台验证说明 (`docs/compatibility.md`)](docs/compatibility.md)：验证矩阵、Intel Mac OpenBLAS 配置与数值复现说明
- 可运行脚本：[examples/first.py](examples/first.py)（一行预测）· [examples/updates.py](examples/updates.py)（增量会话完整流程）

## 许可与参与改进

[版本说明](CHANGELOG.md) · 项目自有部分采用 [Apache-2.0](LICENSE) 许可（详见 [NOTICE](NOTICE)），非 StatsForecast 官方版本，也不追求全接口替换。

遇到问题或有建议，欢迎提 Issue，附上版本、系统环境、安装配置、基于合成数据的最小复现代码及预期结果。

![Built with Consensus](https://img.shields.io/badge/Built_with-Consensus-52796F?style=flat)
