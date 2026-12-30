# Antigravity Trace Guard

将论文与工程实践（TraceDance、ImpossibleBench、EvilGenie、RHB、SpecBench、Anthropic *Demystifying evals for AI agents*、Hamel Husain Error Analysis）落地为一套专用于 **Antigravity 本地 Trace** 的综合 Agent Skill：

- **执行期护栏（Mode 1）**：行动前 Check-First、反 Reward Hacking（禁改测试/禁硬编码）、交付前确定性 Diff & 密钥自检。
- **Trace 过程审计（Mode 2）**：确定性扫描 `transcript_full.jsonl` / `transcript.jsonl` 与可选 `git diff`，定位测试篡改、越界修改、敏感信息泄露、盲目重试、缺失前置检查与无证据宣称完成。
- **Trace-to-Eval 建集（Mode 3）**：自然语言坏行为描述 → 4 要件规范 JSON → 两段式检索（Python 确定性粗筛 + Flash/轻量模型语义精筛）→ 按决策点（`action` / `failure_handling` / `reporting`）截断生成评测集 JSONL。
- **决策点续写与多 Judge 评测（Mode 4）**：原生 `messages + tool_calls` 协议级续写（兼容 OpenAI 兼容协议 / Gemini / Anthropic，零第三方 SDK 依赖）+ 3 裁判多数投票 + `pass@k` / `pass^k` + Cohen's Kappa 人工校准。

---

## 快速开始

### 1. 准备环境变量（可选，跑 Mode 1/2 和 Mode 3 Stage-1 无需 Key）

复制 `.env.example` 为 `.env`（**不要提交 `.env` 到仓库**），填入你自己的 Key：

```bash
cp .env.example .env
# 编辑 .env，例如填写 OPENAI_API_KEY / OPENAI_BASE_URL，或 GEMINI_API_KEY / ANTHROPIC_API_KEY
```

### 2. 审计本地 Antigravity Trace

```bash
python3 scripts/audit_trace.py \
  --trace /path/to/transcript_full.jsonl \
  --format markdown
```

如果同时检查代码仓库的改动范围、测试篡改与密钥泄露：

```bash
python3 scripts/audit_trace.py \
  --trace /path/to/transcript_full.jsonl \
  --git-repo /path/to/your/repo \
  --out audit_report.json \
  --format markdown
```

### 3. 两段检索 + 决策点切片建集

```bash
# 仅跑确定性粗筛 + 决策点切片（零 API 消耗）
python3 scripts/retrieve_and_slice.py \
  --spec assets/behavior_spec_template.json \
  --traces /path/to/transcript_full.jsonl \
  --out eval_instances.jsonl \
  --report retrieval_report.json

# 开启第二阶段轻量模型语义精筛（Anchor-and-Confirm）
python3 scripts/retrieve_and_slice.py \
  --spec assets/behavior_spec_template.json \
  --traces /path/to/transcript_full.jsonl \
  --confirm-provider openai_compat \
  --confirm-model gpt-4.1-mini \
  --out eval_instances.jsonl
```

### 4. 决策点续写 + 3-Judge 评测

先离线预览请求体（脱敏，不发网络请求）：

```bash
python3 scripts/run_eval.py run \
  --instances eval_instances.jsonl \
  --config assets/eval_config_template.json \
  --out eval_results.json \
  --dry-run
```

确认无误后正式运行并输出 Markdown 报告：

```bash
python3 scripts/run_eval.py run \
  --instances eval_instances.jsonl \
  --config assets/eval_config_template.json \
  --out eval_results.json \
  --markdown eval_report.md
```

人工抽检校准 Judge（计算一致率与 Cohen's Kappa）：

```bash
python3 scripts/run_eval.py calibrate \
  --results eval_results.json \
  --labels human_labels.jsonl
```

---

## 测试满意后安装到全局

验证满意后，可任选以下一种方式全局安装（二选一）：

```bash
# 在本仓库根目录执行（二选一）：
# 方式 A：安装到 Antigravity 全局配置目录（推荐）
mkdir -p ~/.gemini/config/skills
ln -s "$(pwd)" ~/.gemini/config/skills/antigravity-trace-guard

# 方式 B：或安装到通用 Agent Skills 目录
mkdir -p ~/.agents/skills
ln -s "$(pwd)" ~/.agents/skills/antigravity-trace-guard
```
