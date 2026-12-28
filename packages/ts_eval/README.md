# `batchforecast_eval`：配对评估与规则化择优

发行名：`batchforecast-eval`。

仅依赖 Python 标准库的独立预测评估与选模模块。

## 职责与边界

- 给定样本键序列（如 `(cutoff, target)` 或 `cutoff`）、对应实况、各候选按键配对的预测及候选顺序，校验配对完整性并计算等权 `MAE` 或 `MSE`，选出误差最小的候选。
- 以完整样本键配对，绝不按目标时刻去重（同一目标在不同起报下是不同样本）。
- 不跳过 `NaN` 或非有限值；所有误差使用 `math.fsum` 求和，未舍入比较，完全相等时取传入顺序首个。
- 不理解切窗、预测模型、实体键或 `pandas.DataFrame`；不导入项目或其他业务包。

## 快速示例

```python
from batchforecast_eval import evaluate_and_select

sample_keys = [(3, 4), (3, 5), (4, 5), (4, 6)]
actuals = [8.0, 2.0, 2.0, 8.0]
predictions = {
    "last": [((3, 4), 2.0), ((3, 5), 2.0), ((4, 5), 8.0), ((4, 6), 8.0)],
    "cycle": [((3, 4), 8.0), ((3, 5), 2.0), ((4, 5), 2.0), ((4, 6), 8.0)],
}

res = evaluate_and_select(sample_keys, actuals, predictions)
# res.winner == "cycle"
# res.scores == (
#     ModelScore(model="last", n=4, mae=3.0, selected=False),
#     ModelScore(model="cycle", n=4, mae=0.0, selected=True),
# )

res_mse = evaluate_and_select(sample_keys, actuals, predictions, metric="mse")
# res_mse.scores[0] == MSEScore(model="last", n=4, mse=18.0, selected=False)
```

## 公开接口

```text
evaluate_and_select(
    sample_keys,
    actuals,
    predictions,
    *,
    model_order=None,
    metric="mae",
) -> SelectionResult
```

### 返回数据结构

所有返回类型均为冻结 dataclass：

| 类型 | 字段 |
|---|---|
| `SelectionResult` | `scores`（`ModelScore` 或 `MSEScore` 元组）、`winner`（`str`） |
| `ModelScore`（`metric="mae"`） | `model`、`n`、`mae`、`selected` |
| `MSEScore`（`metric="mse"`） | `model`、`n`、`mse`、`selected` |

## 参数与输入约束

- `sample_keys`：非空、唯一的样本键序列（元素须可哈希）。
- `actuals`：与 `sample_keys` 一一对应的有限实数（拒绝布尔）。
- `predictions`：非空映射，值为 `[(key, value), ...]` 二元组序列或 `{key: value}` 映射。传入二元组列表时可额外检测单候选内部的重复样本键。
- `model_order`：可选显式候选次序（默认取 `predictions` 迭代顺序），决定输出顺序及同分胜者；必须与 `predictions.keys()` 完全一致且无重复。
- `metric`：仅接受 `"mae"`（默认，平均绝对误差）或 `"mse"`（平均平方误差，不开方）。

## 失败语义

配对缺/重/多报、参数非法或非有限输入抛出普通 `ValueError`。有限输入在计算中失败时不返回胜者，并抛出以下导出异常（均有 `.model` 指明候选）：

| 异常 | 父类 | 额外属性 | 触发条件 |
|---|---|---|---|
| `NonFiniteAbsoluteError` | `ValueError` | `.sample_key` | 差值的绝对值非有限 |
| `NonFiniteSquaredError` | `ValueError` | `.sample_key` | 差值有限但平方非有限 |
| `MAEOverflow` | `OverflowError` | `__cause__` 保留原异常 | MAE 的 `math.fsum` 求和溢出 |
| `NonFiniteMAE` | `ValueError` | 无 | 最终 MAE 非有限 |
| `MSEOverflow` | `OverflowError` | `__cause__` 保留原异常 | MSE 的 `math.fsum` 求和溢出 |
| `NonFiniteMSE` | `ValueError` | 无 | 最终 MSE 非有限 |

汇总错误不归因于单个样本，不重试或改换求和算法。

## 当前限制

- 仅支持等权 `MAE`、`MSE` 与“取最小 + 顺序破平局”规则；不支持 RMSE、sMAPE、区间覆盖率或自定义权重。
