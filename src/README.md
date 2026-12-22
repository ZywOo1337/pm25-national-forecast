# 源码目录索引

`src` 包含预处理、训练、评估、独立核验、报告生成和测试代码。当前正式主线如下。

| 阶段 | 主要源码 | 测试/核验 |
|---|---|---|
| 强基线 | `strong_baseline.py` | `test_strong_baseline.py`、`verify_report_strong_baseline.py` |
| 标签增强归因 | `label_attribution.py` | `test_label_attribution.py`、`verify_report_label_attribution.py` |
| 真实小时过程 | `hourly_process.py`、`hourly_process_features.py` | `test_hourly_process.py`、`verify_report_hourly_process.py` |
| 小时过程加权 | `hourly_weighted_control.py`、`hourly_weighted.py` | `test_hourly_weighted_control.py`、`verify_report_hourly_weighted.py` |

## 命名约定

- `test_*.py`：快速单元或协议测试。
- `verify_*.py`、`audit_*.py`：独立重放、数据契约或结果审计。
- `report_*.py`：从既有结果生成报告，不负责训练。
- `run_*_pipeline.py`：串联训练、预测、核验和报告的完整流水线。
- 其余以实验名命名的文件：模型、特征或具体实验控制逻辑。

正式实验优先通过根目录 `run_*.ps1` 或 VS Code 的 `PM25 CURRENT:*` 任务启动，以保证解释器、工作目录和中断恢复逻辑一致。
