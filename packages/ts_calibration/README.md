# `batchforecast_calibration`：逐步历史误差校准

发行名：`batchforecast-calibration`。

仅依赖 Python 标准库的独立预测区间校准模块（也可直接接收一维/二维 `numpy.ndarray`）。

## 职责与边界

- 给定单次点预测向量 `point_forecast`（长度 `h`）、非负历史绝对误差矩阵 `abs_errors`（形状 `K × h`，`K >= 2`）与整数置信水平 `levels`（`1..99`），按默认 `conformal_distribution` 规则逐预测步生成双侧校准区间。
- 逐步独立计算，不跨步汇总、不插值、不裁负值。
- 不运行模型、不切分时间窗、不识别实体或时间戳，不依赖 `pandas`、项目或其他业务包。

## 校准规则

对第 `j` 步，构造 `2K` 个对称样本 `m[j] ± abs_errors[i][j]` 并升序排列；水平 `L`（`1..99`）取 1 起的第 `k_lo`、`k_hi` 个值：

- 下界秩：`clamp(floor((2K + 1) * (100 - L) / 200), 1, 2K)`
- 上界秩：`clamp(ceil((2K + 1) * (100 + L) / 200), 1, 2K)`

全程使用整数整除避免浮点越秩。

## 快速示例

```python
from batchforecast_calibration import calibrate_intervals

res = calibrate_intervals(
    [21.0, 21.0],
    [[1.0, 5.0], [2.0, 1.0], [10.0, 11.0]],
    [80, 1, 20],
)
# res.lower[20] == (19.0, 16.0), res.upper[20] == (23.0, 26.0)
# res.lower[80] == (11.0, 10.0), res.upper[80] == (31.0, 32.0)
```

## 公开接口

| 函数 / 类型 | 签名与返回值 |
|---|---|
| `calibrate_intervals` | `calibrate_intervals(point_forecast, abs_errors, levels) -> CalibratedIntervals` |

### `CalibratedIntervals` 字段

- `lower`：只读映射（`MappingProxyType[int, tuple[float, ...]]`），键为升序 `int` 水平，值为长度 `h` 的元组。
- `upper`：同上，对应上界。

## 输入约束

- `point_forecast`：非空一维有限实数序列（长度 `h`，拒绝布尔、映射、字符串/字节容器）。
- `abs_errors`：形状 `K × h`（`K >= 2`）的非负有限实数二维序列；拒绝负值、非有限值、布尔值与不齐行。
- `levels`：非空、无重复的 `1..99` 整数序列（内部按升序组织输出）。
- `-0.0` 统一归为 `0.0`。

## 失败语义

输入非法（维度、长度不齐、负误差、`K < 2`、非有限值、布尔、非法或重复水平）或对称样本计算产生非有限值时，统一抛出普通 `ValueError`（无结构化原因码）。

## 当前限制

- 仅实现默认 `conformal_distribution` 对称逐步经验分布区间；不支持 `conformal_error`、插值分位数或跨步汇总。
- 短样本（如 `K=2`、`K=3`）下多个置信水平可能落入相同秩而给出同宽区间；区间为经验分布名义水平，不保证实际覆盖率。
- 调用方需自行保证历史前缀无泄漏、内层扩窗长度一致并预检 `K` 个验证段。
