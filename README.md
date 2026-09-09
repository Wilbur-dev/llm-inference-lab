# LLM Inference Lab

[![Tests](https://github.com/Wilbur-dev/llm-inference-lab/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Wilbur-dev/llm-inference-lab/actions/workflows/tests.yml)

面向 LLM Serving 与 RAG 评测的可复现实验项目。仓库包含统一 LLM Provider、真实单卡 vLLM 部署与流式性能基准，以及带稳定语料、Chunk ID 和人工标注问题集的检索实验基础设施。

## 项目亮点

- **统一 Provider**：通过同一配置入口切换 OpenAI、Hugging Face Transformers
  本地推理和独立 vLLM OpenAI-compatible 服务。
- **真实 GPU 基准**：在 RTX 4090 上部署 vLLM 0.28.0 与
  Qwen2.5-1.5B-Instruct，完成 24 组、480 请求的固定输出受控实验。
- **流式指标**：逐请求记录 TTFT、E2E、TPOT、token usage、成功状态和错误；汇总 P50/P95、请求吞吐与输出吞吐。
- **可复现数据**：语料 manifest、内容 fingerprint、确定性 Document/Chunk ID、chunk catalog、40 题人工 Benchmark 和可恢复实验 Runner。
- **诚实边界**：明确区分真实 GPU 证据、Mock 单元测试和未验证范围；不把
  Docker、OMP 调整或模型回答质量包装成已证明的优化结果。

## vLLM 实测结果

环境：单卡 NVIDIA RTX 4090 24GB、vLLM 0.28.0、PyTorch 2.13.0+cu132、Qwen/Qwen2.5-1.5B-Instruct、原生 Python 服务。

实验矩阵：

```text
并发：       1 / 4 / 8 / 16
输入长度：   128 / 512 / 2048 tokens
输出长度：   128 / 256 tokens（ignore_eos=true）
正式请求：   24 组 × 20 = 480
结果：       480/480 成功
```

| 并发 | 输出吞吐范围 | TTFT P95 范围 |
|---:|---:|---:|
| 1 | 227.7-234.7 tok/s | 22.1-45.5 ms |
| 4 | 741.3-794.7 tok/s | 39.7-54.9 ms |
| 8 | 1191.7-1329.1 tok/s | 42.0-86.1 ms |
| 16 | 1775.1-2060.3 tok/s | 71.0-130.4 ms |

GPU 活跃采样期间 SM 利用率平均 97.9%，功耗平均 289.6W，最高温度 64°C。
并发提高显著增加总吞吐，同时长 Prompt、高并发下的 TTFT P95 上升，体现了
Continuous Batching 的吞吐-延迟权衡。

- [完整 Benchmark Report](docs/vllm_benchmark_report.md)
- [24 组 Baseline/OMP 配对结果](results/vllm/baseline_vs_omp1.csv)
- [证据清单与原始压缩包 SHA-256](results/vllm/README.md)
- [复现 Runbook](docs/vllm_runbook.md)
- [5 分钟项目讲解与追问题](docs/vllm_interview_notes.md)
- [最终验收边界](docs/vllm_completion_checklist.md)

## 架构

```text
Application / Benchmark Client
              │
              ▼
     Config + Provider Factory
       ┌──────┼──────────┐
       ▼      ▼          ▼
    OpenAI  Transformers  VLLMClient
                           │ HTTP streaming
                           ▼
                    vLLM API Server
                           │
                           ▼
                     NVIDIA GPU Model

RAG Benchmark: frozen corpus → deterministic chunks → Qdrant → retrieval metrics
```

## Provider 配置

### vLLM

```bash
export LLM_PROVIDER=vllm
export LLM_BASE_URL=http://127.0.0.1:8000/v1
export LLM_MODEL=Qwen/Qwen2.5-1.5B-Instruct
export LLM_TIMEOUT_SECONDS=120
```

vLLM 的真实 RTX 4090 部署、Provider 调用和性能矩阵均已验证。启动服务及运行Benchmark 的完整命令见 [vLLM Runbook](docs/vllm_runbook.md)。

### Hugging Face Transformers

```bash
export LLM_PROVIDER=huggingface
export LLM_MODEL=Qwen/Qwen2.5-0.5B-Instruct
export LLM_DEVICE=cpu
```

该模式在应用 Python 进程内加载模型，适合功能验证与低并发任务，不等同于Hugging Face 在线 Inference API。

### OpenAI

```bash
export LLM_PROVIDER=openai
export LLM_BASE_URL=https://api.openai.com/v1
export LLM_MODEL=gpt-4o-mini
export LLM_API_KEY='set-in-shell-only'
```

OpenAI Provider 已通过 Mock 自动化测试；仓库不包含真实 API Key 或线上响应。

## 本地测试

推荐使用独立 Python 3.11 环境：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

查看 vLLM 工具：

```bash
python scripts/build_vllm_prompts.py --help
python scripts/benchmark_vllm.py --help
python scripts/compare_vllm_runs.py --help
```

## RAG Benchmark

RAG 部分保留完整的数据与检索实验能力：

- 冻结的工业革命中文语料与 manifest；
- `chunk_size=300` 的确定性 chunk catalog；
- 40 题人工标注检索集；
- Hit@K、Recall@K、MRR；
- top-k 与 score-threshold 实验；
- grounded answer、引用和拒答逻辑；
- 配置 fingerprint、原始结果和断点恢复。

相关文档：

- [架构说明](docs/architecture.md)
- [语料和检索 Baseline](docs/benchmark_week1_day5.md)
- [检索设计报告](docs/retrieval_design_report.md)

运行 RAG 全链路需要 Qdrant。Docker 与本机混合运行方式见
[Docker 说明](docs/docker.md)。

## 目录结构

```text
app/             API、配置、LLM Provider 与 RAG pipeline
benchmarks/      vLLM streaming 请求与指标采集
data/            冻结语料、chunk catalog、问题集和固定 prompts
evaluation/      检索指标
experiments/     配置驱动、可恢复的实验 Runner
results/vllm/    可提交的真实实验摘要与证据哈希
scripts/         数据构建、服务、Benchmark 与汇总工具
tests/           单元及 API 测试
docs/            Runbook、实验报告、设计和面试材料
```

## 已验证与未声称范围

已验证：

- Hugging Face Transformers CPU 非 Mock 生成；
- vLLM RTX 4090 非 Mock 调用与受控性能矩阵；
- OpenAI/Hugging Face/vLLM Provider 自动化测试；
- RAG 数据契约、检索指标及实验基础设施。

未声称：

- AutoDL 内的 Docker GPU passthrough；
- 生产级 Kubernetes vLLM 集群；
- 多 GPU 或 7B/14B 性能；
- OMP=1 带来显著性能提升；
- 当前实验能够衡量回答质量或生产 P99/SLO goodput。

## License

MIT，见 [LICENSE](LICENSE)。
