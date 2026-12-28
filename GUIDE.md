# 从历史销量到下期计划 · BatchForecast

新接入建议用 **Forecaster**。第 2–5 节演示函数接口、换数据与排错。旧预览脚本请先把主包导入名从 `forecast` 改为 `batchforecast`，函数和方法名不变。

## 1　核对、安装、开跑

请先按[安装说明](zh.md#安装)在新环境中安装基础版。运行示例脚本时请从源码根目录开始。

## 新接入：Forecaster

用同一份模型配置预测、回测和选模。以下七段 Python 按顺序运行：将代码依次放入同一个 `plan.py`，执行 `python -I plan.py`。方法签名可用 `help(Forecaster)` 查看。

### 先预测，再加界

```python
import pandas as pd
from batchforecast import Forecaster, Naive

one = pd.DataFrame({"unique_id": ["A"]*6, "ds": [1,2,3,4,5,6], "y": [2,8,2,8,2,8]})
solo = Forecaster(models={"last": Naive()}, freq=1)
p = solo.forecast(one, h=2)
print(p.points)                        # 第 7、8 期各 8
q = solo.forecast(one, h=2, levels=[90])
assert p.points.equals(q.points)
print(q.intervals)                     # 不请求时为 None
```

| 检查项 | 要求 |
|---|---|
| 输入 | 正好三列：同类型的 `unique_id`（字符串或整数）、连续时间 `ds`、有限数值 `y`。不自动使用价格等额外列。 |
| 频率 | 期号用 `1` 或 `"1"`，不是日历日。无时区日、整点、月末、周锚频分别用 `"D"`、`"h"`、`"ME"`、`"W-MON"` 至 `"W-SUN"`。 |
| CSV | 先配置频率，再用 `fc.read_csv(path)`。支持 UTF-8（含 BOM）、`~` 和 Path，保留 `001`、`NA` 等字符串编号。坏行不跳过；时间连续性、重复期、截止与名单在相应预测或回测调用中检查。 |
| 数据 | 自带合成示例可 `from batchforecast.datasets import sales`（3 店 × 56 天日销量，重复修改实验请先 `sales.copy()`）。不会污染 `batchforecast` 顶层、不联网、不读文件、无随机依赖。 |
| 报错 | 脚本中显式导入 `from batchforecast import friendly_errors`，用 `with friendly_errors():` 包住配置、读表和预测。遇到 `ForecastError` 时输出单行提示并以非零状态退出；其他异常正常抛出。 |
| 区间 | 水平为 1–99 的不重复整数，原生界可能为负。`CrostonClassic` 等无原生区间的模型需同时指定 `levels` 和至少 2 个校准窗 `calibration_windows`，并备足历史。 |

### 两店各选一条路径

```python
from batchforecast import ForecastError, SeasonalNaive

two = pd.concat([one, one.assign(unique_id="B", y=[1,2,3,4,5,6])], ignore_index=True)
fc = Forecaster(models=[("last", Naive()), ("cycle", SeasonalNaive(2))], freq=1)
candidates = fc.forecast(two, h=2)
assert candidates.points is None       # 还没选，不能把第一列当胜者
print(candidates.future)
plan = dict(h=2, n_windows=2, step_size=2)
print(fc.backtest(two, **plan).scores) # 只想回看时用；下行不需要先运行这行
r = fc.select_forecast(two, **plan, expected_cutoff=6, levels=[90])
print(r)
assert r.status == "ok"
assert r.points.model.tolist() == ["cycle", "cycle", "last", "last"]
print(r.points)
print(r.intervals)
```

按第 2、4 期末可见的历史各预测两步。每店每法比较 4 点 MAE（也可选 metric="mse"），完全同分取配置中在前的候选。**默认按逐点误差选**。若未来长度和每窗长度不同，另给 backtest_h。`Forecaster` 的 `select_forecast`、`backtest` 和 `session` 均可省略 `n_windows` 与 `step_size`：两者都省略时默认 **4 窗不重叠**（`step_size=backtest_h`，`backtest_h` 默认同 `h`）；只传 `step_size` 时仍为 4 窗并按传入步长推进；为兼容旧调用，**显式传 `n_windows` 且省略 `step_size` 时步长仍为 `1`**（可能重叠，同一目标日的不同起报分别计分）。显式传 `None` 或布尔仍报错；历史不足不静默缩窗，会提示减少 `n_windows` 或补数据。r.history 有实况和候选值，r.scores 的 selected 是标记，r.points 的 y_hat 才是采用值，点界按 unique_id、ds、model 对齐。多候选直接 forecast 时，只有 future 和按需的 future_intervals，没有采用路径。

普通调用只留模型和频率，不保存上一批数据。候选支持三种写法：有序字典、二元组列表 `[("last", Naive()), ("cycle", SeasonalNaive(2))]`，以及内置模型实例列表 `[Naive(), SeasonalNaive(7), WindowAverage(14)]`（按类名自动取名）。重复类名会报错并提示改用显式别名；不接受混合写法、空容器、模型类或非内置对象。动态来源用字典或二元组列表：重复键进字典时 Python 已覆盖，库无法发现；别名必须为非空字符串、唯一且不与保留名冲突（例如 ds、y、model、selected）。

### 每天排班，还是整窗订货？

同一组预测，逐点最接近实况的方法不一定把总数报得最准。只改 score_unit 就能按合计选，**不必先跑逐点评分**。

```python
x = pd.DataFrame(dict(unique_id="A", ds=[1,2,3,4,5], y=[0,6,4,3,3]))
shop = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(3)}, freq=1)
daily = shop.select_forecast(x, h=2, n_windows=1)
order = shop.select_forecast(x, h=2, n_windows=1, score_unit="window_total")
assert daily.scores.mae.tolist() == [1., 3.] and daily.scores.n.tolist() == [2, 2]
assert order.scores.mae.tolist() == [2., 0.] and order.scores.n.tolist() == [1, 1]
assert daily.summary.model.item() == "last" and daily.summary.total.item() == 6.
assert order.summary.model.item() == "cycle" and order.summary.total.item() == 7.
assert order.points.y_hat.tolist() == [4., 3.]
print(order.summary)  # 每店一行：unique_id、model、total
```

第 3 期末，实况还不可见，last 报 [4,4]，cycle 报 [0,6]。事后对 [3,3] 算逐点 MAE 是 1 对 3；对总数 6 算绝对误差却是 2 对 0，cycle 少报和多报的部分抵消了。**summary.total 是用完整历史预测的未来 h 点之和**，不是回测合计或得分。两种口径都保留获选路径 points 和按需的逐点界 intervals；没有总量界，不能把上下界各自相加。

- backtest、select_forecast 和 session 都可给 score_unit。每店每法，"point" 默认每个起报的每个目标算一次（n=窗数 × 窗长）；"window_total" 每窗分别合计预测和实况，再对各对合计算 MAE 或 MSE（n=窗数）。看 scores.n、score_unit、backtest_h、n_windows、step_size、overlap；history 仍逐点。总量择优要求 backtest_h=h，省略即可。
- 日频、h=7、n_windows=4、step_size=7 表示末尾连续 28 天拆 4 窗，不自动对齐日历周。若步长为 1，四窗重叠，同一天可参与不同起报的合计。换口径须新建会话。
- 合计按时间顺序用 math.fsum 汇总 float64 值，不先四舍五入；仍有浮点舍入。即使最终数学值有限，中间溢出也可能使该店失败。两种择优都检查胜者未来合计；失败时查 computation_failed 的 stage（actual_total 实况、prediction_total 回测预测、future_total 采用路径）、店、起报和适用的模型，核实原数据与计量单位后重交。旧函数无此选项或合计检查。

### 缺一行，先阻断，再修复

```python
bad = two.drop(index=3)
try:
    fc.select_forecast(bad, **plan, expected_cutoff=6)
except ForecastError as e:
    assert (e.code, e.context["entity_id"], e.context["time"]) == ("missing_time", "A", 4)
    print(e.stage, e.code, e.context)
else:
    raise AssertionError("漏报未阻断")

part = fc.select_forecast(bad, **plan, expected_cutoff=6, errors="isolate")
print(part)
assert part.status == "partial" and part.points.unique_id.tolist() == ["B", "B"]
print(part.failures[0].code, part.failures[0].context)
# 从原始台账核实 A 第 4 期为 8，重交完整表，不擅自插补
fixed = fc.select_forecast(two, **plan, expected_cutoff=6)
assert fixed.status == "ok" and fixed.points.equals(r.points)
```

默认 errors="raise" 严格拒绝。普通调用中仅择优可显式隔离，逐项看 failures 的 entity_id、stage、code、context。partial 只含成功店；failed 表示全部失败，成功表为空；全局配置、结构或 ID 错误仍抛 ForecastError，未知程序错误不要当作正常缺报。缺末期看 cutoff_mismatch 的 actual_cutoff、expected_cutoff；日期截止传无时区 pd.Timestamp。推进时传新截止和完整新表即可。

### 用排期名单防整店漏报

**截止只查收到的店，不查漏店。** 请从排期系统取完整名单，不能从本批反推。择优时独立给 expected_ids，即使不指定截止也会核对。下例沿用前面的 two、one 和 plan；预期两店为 A、B，one 漏了 B。

```python
roster = ["A", "B"]
rostered = fc.select_forecast(two, **plan, expected_ids=roster)
assert rostered.status == "ok"
try:
    fc.select_forecast(one, **plan, expected_ids=roster, errors="isolate")
except ForecastError as e:
    assert e.code == "roster_mismatch"
    assert e.context == {"missing": ["B"], "extra": []}
    print(e.code, e.context)
else:
    raise AssertionError("不能发布缺店批次")
```

名单是非空有序序列（如列表），全为非空字符串或全为 int64 范围整数，不能重复、混型或用布尔值冒充整数。不要预先强转，编号 "01" 不等于 1。名单参数错误是 invalid_option；错单是全局 roster_mismatch，missing 和 extra 分别按升序列出。结构正确的空表会报告全部缺失。无论何种交付模式都不能忽略错单。

### 反复修订时才用会话

每次提交**完整快照**。会话固定逐店隔离，返回与普通择优 errors="isolate" 相同的 Selection。会话只复用上一批未变的成功店。下面的看板每次尝试先撤下旧结果；实际要由应用处理事务、批号和并发，不能从缓存恢复发布。若只接受全店成功，将下方发布条件改为 result.status == "ok"。

```python
s = fc.session(**plan, expected_ids=roster, expected_cutoff=6)
board = {}

def submit(session, frame):
    board.clear()
    result = session.update(frame)
    if result.status != "failed":
        board.update({k: g.y_hat.tolist() for k, g in result.points.groupby("unique_id")})
    return result

published = submit(s, two)
assert published.status == "ok"
try:
    submit(s, one)                     # 全局拒绝，不提交缓存
except ForecastError as e:
    assert e.code == "roster_mismatch" and not board
else:
    raise AssertionError("漏店")
part = submit(s, bad)                  # A 缺第 4 期，B 正常
assert part.status == "partial" and set(board) == {"B"}
print(part.failures[0].entity_id, part.failures[0].code, part.failures[0].context)
published = submit(s, two)    # 修复后重交
assert published.status == "ok"
revised = two.copy()
revised.loc[11, "y"] = 10              # 修订 B 第 6 期
published = submit(s, revised)
assert published.status == "ok"
later = pd.concat([revised, revised.loc[[5, 11]].assign(ds=7, y=1)])
next_session = fc.session(**plan, expected_ids=roster, expected_cutoff=7)
published = submit(next_session, later)
assert published.points.ds.min() == 8
```

失败店从本次成功表与缓存移除，全坏也算提交；查看 failures 后核实修复。发生全局拒绝时会话保留上一次缓存，但**本批没有交付结果**。未声明名单（expected_ids=None）时，非空完整快照中消失的店视作删除，不会报缺店。模型、频率、名单、截止、窗口、评分和区间配置固定，改变任一项须新建会话。单进程串行使用，不复制、持久化或跨进程传递；改实现或依赖须重启进程。

### 从旧代码迁移（旧函数仍可原样调用）

```python
from batchforecast import forecast, select_forecast

old = forecast(one, models={"last": Naive()}, freq=1, h=2)
old90 = forecast(one, models={"last": Naive()}, freq=1, h=2, levels=[90])
assert old["last"].equals(p.points.y_hat)
assert old90.future["last"].equals(q.points.y_hat)
legacy = select_forecast(two, models=dict(fc.models), freq=1, **plan, levels=[90])
assert legacy.selected.equals(r.points)
assert legacy.selected_intervals.equals(r.intervals)
```

新入口显式导入，不改变旧通配导入。旧隔离调用要判断 success 是否为 None，新调用直接检查 status 与 failures。新入口用 ForecastError 而非依赖旧异常类型；单独构造模型规格时仍按原规则检查参数。旧函数和旧会话不接收 expected_ids 或 score_unit。新入口单独回测返回 Evaluation，只看 history、history_intervals、scores 与评价信息，没有未来路径。新择优的 Selection 同时保留这些字段、全部候选未来值和采用结果。界未请求时为 None，全坏时所请求各表（含 summary）保留列但没有行。表按只读使用，下一次调用重取。

新入口遇到预期拒绝时看 ForecastError 的 code、stage、context 和异常链；invalid_option 先看 parameter。隔离时每店只列首错，按 entity_id 升序；全局错误仍拒绝整批。第 5 节表格中的错误线索也适用于新入口。计算失败不一定是坏数据：记录原因和版本，必要时排查模型与运行环境。不要捕获所有异常后发布旧结果。

## 兼容接口练习

以下第 2–5 节使用旧函数和旧会话，示例中的 submit 是另一个脚本的局部函数。不要把旧版的 success / selected 读取方式套在新结果上。

## 2　首批：为什么两店选得不一样？

```bash
python -I examples/first.py
```

[首批脚本](examples/first.py)自带两店各八期，调用严格入口 `select_forecast`。只打印，不读写业务文件。逐表核对：

1. **history**：在第 4、6 期末（cutoff）各做一次两步预测，只看当时已有的历史。ds 是目标期，step 是离起点的步数，y 是实况。last 重复最近值，cycle 重复最后两期。history_intervals 用同一店、起点、目标、步数再按 model 和 level 分行给界。
2. **scores**：每店每方法四次预测（n=4）。A 的实况 2、8 交替，last 的绝对误差 6、0、6、0，平均 3，cycle 全对。B 从 1 增至 8，last 每窗错 1、2，平均 1.5，cycle 每次错 2。每店最低分标记 selected=True；按未舍入值比较，完全同分取候选字典中在前者。
3. **future / future_intervals**：每种方法再用截至第 8 期的完整历史预测第 9–11 期。**实际采用 selected（点表）和 selected_intervals（界表）**，不是把 scores 的布尔列当销量。两表按 unique_id、ds、model 对齐，多个 level 分别读。每店整条路径和上下界都取同一胜者，不逐步拼最优值。

| 店 | 胜者 | 三期 y_hat | 第 9 期名义 90% 的 lower 至 upper |
|---|---|---|---|
| A | cycle | 2、8、2 | 2 至 2 |
| B | last | 8、8、8 | 约 6.355 至 9.645 |

这里用基准法原生双侧正态预测区间。B 最近值法的一期差分均为 1，第一步为 8 ± 约 1.645；A 周期差分为零，零宽**不代表没有风险**。界可能为负，不自动裁零。名义水平不是实际覆盖承诺，历史最低分也不保证未来最好。只有四个误差且未回测第三步，不宜直接据此承诺库存。

## 3　次批：一店漏报，怎么办？

```bash
python -I examples/updates.py
```

[更新脚本](examples/updates.py)在同一进程内，前四次复用同一 `SelectForecastSession`（`expected_cutoff=8`）串行调用 `update`，第五次推进共同截止时新建会话（`expected_cutoff=9`）。检查五次输出：

- 首批同上。第二次故意移除 B 第 3 期，出现 `B timeline missing_time`、`time: 3`。本次只剩 A；**B 暂停交付，不能把旧 B 补回**。脚本这里用 `check_and_update`（调用 `session.update`）直接检查 `partial.failures` 与 `partial.success`，仅作故障核实，并非全店成功。
- 第三次从已核实原表恢复该行，用 `submit` 恢复两店整批交付。第四次只改 B 第 8 期为 9，仍提交两店全部历史；A 未变可复用，B 未来三点变成 9、9、9。
- 第五次展示**推进共同截止到第 9 期**：追加两店第 9 期实况后，新建 `expected_cutoff=9` 的会话再 `submit` 完整表。旧会话固定为 8，不能继续收 9。
- 每次提交前都用独立排期名单核对门店集合。缺一整店不会触发店内缺期检查，程序本身也不知道你的名单。不要从本批数据反推名单；缺店或多店先停下查源表。

**两种交付方式**：`session.update(snapshot)` 在无全局错误或意外异常时返回 `batch`（含 `batch.success` 与 `batch.failures`；全局错误或意外异常仍直接抛出且不提交本批）。本例的 `submit` 在 `batch.failures` 非空时会抛 `RuntimeError`，**只用于整批全成功才交付**（不撤销已更新的会话）；要按店交付可用店，请调用 `check_and_update`（或先核名单再 `session.update`），分别处理 `batch.failures` 与非空的 `batch.success`。

**状态边界**：传非空完整快照，不传差量。只可能复用上一批成功且整理后历史未变的店；增改重算，失败或未提交的店清除，全失败也算一次提交（`batch.success` 为 `None`）。全局异常不提交，不可拿上批顶替。会话不持久化、不可并发或跨进程续用。选项固定，包括候选顺序、窗、水平和共同截止；推进截止要新建会话并提交新完整表。升级、换代码或依赖要重启进程再建会话。

## 4　换自己的历史

在工作目录新建自己的脚本（例如复制 `examples/first.py` 为 `my_first.py`，已有同名文件请换名）。保留导入、择优和打印，把构造 history 的代码替换为例如：

```python
history = pd.read_csv("/绝对路径/history.csv", dtype={"unique_id": "str"},
                      keep_default_na=False)
```

CSV 首行为 `unique_id,ds,y`，例如数据行 `A,1,2`；只读文件。按下列规则核对，改名单、截止、周期及窗口后运行 `python -I my_first.py`。更新时另复制 updates.py，修改 ROSTER 和会话配置；把 main 中从构造 complete 起的整段演示（**包括造错、改值与推进截止**）换成逐批读取完整表、先核名单再提交：

- **整批全成功才交付**：调用 `result = submit(session, snapshot)`，读取 `result.selected` 和 `result.selected_intervals`。任一店失败都会抛 `RuntimeError`，不会返回部分成功店。
- **逐店交付（允许部分成功）**：不要用 `submit`，改用 `batch = check_and_update(session, snapshot)`（先核名单，再调 `session.update`）：逐条记录 `batch.failures` 并暂停对应店；仅当 `batch.success is not None` 时读取 `batch.success.selected` 和 `batch.success.selected_intervals`（无 `levels` 时为 `None`）。修复失败店后重交完整快照；全店推进共同截止时新建带新 `expected_cutoff` 的会话。

不要用合成示例的值填真表。

- 非空 pandas DataFrame，列恰好上述三列且不重名，行可交错。ID 全为非空字符串或全为有符号 64 位范围整数，不混用；名单类型须一致，注意前导零。y 为有限数值，整数绝对值不超过 2⁵³；不要空值、布尔或数字字符串。确认同一计量单位，缺报不等于销量零。
- 每店每期恰一行、连续。freq=1 表示 ds 为 int64 范围整数期号，不是浮点。日期先用如 `history["ds"] = pd.to_datetime(history["ds"], format="%Y-%m-%d", errors="raise")`，使用无时区 datetime64[ns] 等受支持单位。日频 "D" 在午夜，"ME" 为公历月末午夜，"h" 为整点，大写 "W-MON".."W-SUN" 为对应星期锚日午夜、每 7 日（相应修改解析格式）。输入和未来都要可表示。日期截止传如 `pd.Timestamp("2026-01-31")`，整数期传整数。expected_cutoff 要求各店末期正好相等，不补齐、不截断；省略则各自从自己的末期起报。
- h 是未来长度，backtest_h 是每窗验证长度 B（默认同 h），n_windows 是窗数 W，step_size 是起点间隔 S，都取正整数。例中不校准，至少需最长候选最低训练量加 B+(W−1)×S，即 2+2+2=6 期。窗口重叠时同一目标的不同起报分别计分。metric="mae" 等权平均绝对误差，与销量同单位；"mse" 平均误差平方，更重罚大错。levels 如 [80,90]，取不重复的 1–99 整数；省略则区间表为 None。


### 间歇销量：`CrostonClassic`（基础包自带）

适合零值较多、偶尔出现正销量的非负历史（无参、固定平滑系数 `0.1`，输出常值点预测；全零预测 `0.0`，尾零不更新状态，最短历史 `1`）。不需编译器，**base** 配置即可直接导入：

```python
import pandas as pd
from batchforecast import CrostonClassic, Naive, select_forecast

df = pd.DataFrame({
    "unique_id": ["I"] * 8,
    "ds": range(1, 9),
    "y": [0, 0, 5, 0, 0, 5, 0, 0],
})
res = select_forecast(
    df, models={"croston": CrostonClassic(), "last": Naive()},
    freq=1, h=2, n_windows=1, metric="mae",
)
print(res.scores.to_string(index=False))
print(res.selected.to_string(index=False))
```

上例在起报第 6 期末选出 `croston`（MAE `1.6667` 优于 `last` 的 `5.0`），未来两期 `y_hat` 均为约 `1.6667`。

**限制与拒绝提示**：
- **无原生区间**：只要候选含 `CrostonClassic`，传 `levels` 且不传 `calibration_windows` 会在旧函数、旧会话构造及新入口先于输入校验和拟合直接抛 `invalid_option`（`context={"parameter": "levels", "model": "<候选键>"}`）。要区间须显式加 `calibration_windows>=2`（用历史误差校准，需要更长历史；例如本例 8 期加 `levels=[80], calibration_windows=2` 可跑）。
- **仅接受非负历史**：整店任一期为负（含回测末期实况与校准内窗）都在调用模型前拒绝，报 `negative_observation`（`entity_id`、`model`、`time`）。严格入口抛错；逐店入口 `select_forecast_batch` / `session.update` 仅隔离该店。旧模型接受负值不变。
- **固定参数且不保证胜出**：不支持调参，也不保证优于 `Naive` / `SeasonalNaive`；实际使用仍按回测选择并核对业务合理性。

### 更多内置基础法：`WindowAverage`、`CrostonSBA`、`TSB`

四种配置均在 `batchforecast_baselines` 与 `batchforecast` 顶层导出以下三种方法（仅点预测或显式 `calibration_windows>=2`，不支持原生区间）：

| 模型 | 规则 | 观测与最短历史 |
|---|---|---|
| `WindowAverage(window_size)` | 重复最后 `window_size` 期算术平均 | 有限实数（允许负值）；最短 `window_size`（不足报 `insufficient_history`，不返回 `NaN`） |
| `CrostonSBA()` | `0.95 * CrostonClassic()`，尾零不更新状态，全零预测 `+0.0` | 非负有限；最短 `1` |
| `TSB(alpha_d, alpha_p)` | `alpha_d` 平滑正需求量、`alpha_p` 平滑出现指示 `1[y > 0]`（尾零衰减概率），两参数均须为 `[0, 1]` 有限实数，全零预测 `+0.0` | 非负有限；最短 `1` |

三者在 `forecast`、`backtest`、`select_forecast`、`select_forecast_batch`、`SelectForecastSession` 与 `Forecaster` 中均遵循相同的原生区间拒绝规则（传 `levels` 无 `calibration_windows` 报 `invalid_option`）；含 `CrostonSBA` / `TSB` 时整店负销量按 `negative_observation` 拒绝或隔离。

## 5　失败时先停止交付

严格入口与上例 `submit` 只要有一店失败就不返回整批。要逐店交付可用同参数的 `select_forecast_batch` 或 `session.update`（先核名单）：先看 `failures`（每失败店只报首错）和 `success`（只有成功店，全失败为 `None`）。只有名单齐、无失败才当完整批。部分交付须明确排除失败店，保留失败清单。按 entity_id、stage、code、context 查：

| 线索 | 处理 |
|---|---|
| file_not_found / permission_denied / invalid_path / io_error / encoding_error | `fc.read_csv` 读取失败：核对文件路径、权限、是否为普通 UTF-8（可含 BOM）CSV |
| invalid_data | 查 field、position（从 0 起的原行位置，不是索引标签；`read_csv` 另给从 1 起的 `record`）；回源查类型、列数、频率与空值 |
| negative_observation | 含 `CrostonClassic` 等非负候选时整店存在负销量（含回测末期与校准内窗）；按 entity_id、model、time 查源表，确认是否退货/错录，不擅自裁零 |
| duplicate_time / missing_time | 查 time，重复查 positions；核对真实记录，不擅自求和或插补 |
| cutoff_mismatch | 比较 actual_cutoff 与 expected_cutoff，查滞报或多传未来 |
| insufficient_history / time_overflow | 查 actual、required 总期数，补足真实历史；检查日期范围和预测跨度 |
| computation_failed | 记录原因及适用的模型和起点，查异常值及模型适用性；不偷偷删方法改选 |

修复后重新提交完整表（包含名单内全部门店完整历史）；推进共同截止需新建带新 `expected_cutoff` 的会话；若要改参数，全部按新配置重做比较。非法配置、表结构、ID、整列类型等全局问题或意外异常仍会直接抛出；保留报错和版本，不把异常当作无失败。安装问题请按[安装说明](zh.md#安装)核验环境。
