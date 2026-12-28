# 改笔 Gaibi · Qwen3.5-Novel-DeAI：中文去AI味与网文润色开源模型

[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](./LICENSE)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-Qwen3.5--4B--Novel--DeAI--v7.3-yellow)](https://huggingface.co/soiyu/Qwen3.5-4B-Novel-DeAI-v7.3)
[![ModelScope](https://img.shields.io/badge/ModelScope_国内高速-Qwen3.5--4B--DeAI-624AFF)](https://www.modelscope.cn/models/soiyu6688/Qwen3.5-4B-Novel-DeAI-v7.3)
[![ModelScope Studio](https://img.shields.io/badge/魔搭在线创空间-套话标红与句长心电图-7C3AED)](https://www.modelscope.cn/studios/soiyu6688/chinese-ai-cliche-detector)
[![Online Studio](https://img.shields.io/badge/在线润稿台-改笔_Gaibi_去AI味润色-2E8B70)](https://no.aishownow.cn/)
[![Free Checker](https://img.shields.io/badge/免费AI味检测-4B--JEV_体检工具-2D3432)](https://no.aishownow.cn/checker.html)
[![Novel Handbook](https://img.shields.io/badge/配套教程-AI实战写网文从0到1-3B82F6)](https://github.com/soiyu/ai-novel-writing-handbook)

由 **改笔（Gaibi）** 开源的 **中文去AI味 / 网文润色 / 保真AI改写** 专训模型与 Clean-Chunk 长章推理工具集（**Apache-2.0 可商用协议**）。基于 **`Qwen/Qwen3.5-4B`** 全投影层（12 类 Attention / Gated DeltaNet / SwiGLU 模块，`r=32, alpha=64`），经 **高重铸 SFT → 反照抄 ORPO → 保真与 On-Policy 蒸馏 ORPO（`v7.3`）** 两阶段偏好对齐训练，专为消除 AI 初稿机器腔、降低 AI 写作痕迹（降AI / 降AI率 / 去AI味润色）而设计。

- **开源模型权重与 GGUF 下载**：[Hugging Face · `soiyu/Qwen3.5-4B-Novel-DeAI-v7.3`](https://huggingface.co/soiyu/Qwen3.5-4B-Novel-DeAI-v7.3) ｜ **[魔搭 ModelScope 国内免梯高速下载 · `soiyu6688/Qwen3.5-4B-Novel-DeAI-v7.3`](https://www.modelscope.cn/models/soiyu6688/Qwen3.5-4B-Novel-DeAI-v7.3)**
  - 全量合并 BF16 权重（`~9.32 GB`），支持 `vLLM` / `SGLang` / `Transformers` 直接部署
  - 独立 PEFT LoRA（`lora/`，`247.76 MB`）
  - **独立 F16 GGUF LoRA（仅 `129.9 MB`，[轻量 GGUF 专用仓 `soiyu/Gaibi-Qwen3.5-4B-DeAI-Humanizer-GGUF`](https://huggingface.co/soiyu/Gaibi-Qwen3.5-4B-DeAI-Humanizer-GGUF)）**：6GB 显存通过 `llama.cpp` 直挂 `Qwen3.5-4B-Q4_K_M.gguf` 本地运行，RTX 2060 实测 **`43–50 tok/s`**
- **在线交互体验 Space（高频 AI 套话自检 + 句长心电图）**：[魔搭国内免梯创空间 · `soiyu6688/chinese-ai-cliche-detector`](https://www.modelscope.cn/studios/soiyu6688/chinese-ai-cliche-detector) ｜ [HF Space · `soiyu/gaibi-chinese-deai-humanizer`](https://huggingface.co/spaces/soiyu/gaibi-chinese-deai-humanizer)
- **免部署在线去AI味润色（27B 网文 / 公众号双垂类旗舰模型）**：[改笔（Gaibi）· 在线去AI味润稿台](https://no.aishownow.cn/)（覆盖 **网文小说润色** 与 **微信公众号/自媒体去AI味润色**，注册即赠 100 体验积分，约可免费试改 1 万字）
- **免登录免费中文 AI味检测器（自研 `MiniZhuque-4B-JEV` 双域裁判引擎）**：[改笔免费 AI 味体检工具](https://no.aishownow.cn/checker.html)
- **配套开源写作教程**：[《AI 实战写网文：从 0 到 1》开源实战手册（`soiyu/ai-novel-writing-handbook`）](https://github.com/soiyu/ai-novel-writing-handbook)

> **English Summary**: **Gaibi (改笔) · Qwen3.5-Novel-DeAI** is an open-source Apache-2.0 Chinese text humanizer & webnovel de-AI rewriting model (`Qwen/Qwen3.5-4B`, SFT + two-stage ORPO `v7.3`) paired with a zero-dependency Clean-Chunk long-chapter toolkit. Ships with a **129.9 MB F16 GGUF LoRA** achieving **43–50 tok/s on 6GB VRAM** via `llama.cpp`, `86.52%` human rate and `50/50 (100%)` entity retention on our 10-chapter cross-genre benchmark. Hosted 27B Webnovel & WeChat polishing studio + free 4B-JEV AI detector: [Gaibi (改笔)](https://no.aishownow.cn/).

---

## 核心特性

1. **拒绝同义词机械平替，深层重铸语序与节奏**：针对大模型高频套话（「不禁感到一阵」「仿佛在宣告」「不是……而是……」「缓缓抬起头」「在某种程度上而言」等）与工整短句腔，按真人网文表达习惯重排句式、动作细节与对白口吻。
2. **高保真实体守恒**：在 10 篇 2,128–3,815 字跨题材 AI 网文长章（刑侦、仙侠、现言、权谋、科幻、重生、玄幻、古言、灵异、末世）Clean-Chunk 实测中，实现 **关键实体保留率 `50/50 (100%)`**。
3. **内置 Clean-Chunk 长章切块管线**：提供开箱即用的 [src/clean_chunk.py](./src/clean_chunk.py) 与 [scripts/deai_novel.py](./scripts/deai_novel.py)，按自然段智能切为 `280–350` 字独立块、严格还原空行与段落结构，根治 4B 小模型处理长章时的尾段偷懒与接缝复述。
4. **消费级 6GB 显存极速本地运行**：只需下载 129.9 MB 独立 LoRA GGUF 挂载到社区 `Q4_K_M` 量化基座即可跑出 `43–50 tok/s`。

---

## 改前 vs 改后实景对照

> 下方对比取自合成网游开荒基准样本（可直接在 [改笔免费 4B-JEV 检测器](https://no.aishownow.cn/checker.html) 复测，改后段实测综合 AI 风险仅 **1.3%**，人类特征 **100%**）：

| 原始 AI 初稿（工整短句与机器节奏明显） | 去 AI 味精修成稿（人物、血线、冷却时间等数值零丢失） |
|---|---|
| 深渊骨龙的血条压进8%，满地碎骨同时震颤，猩红的狂暴标记骤然亮起。“狂暴了！全员停贪刀，听秒！”陈锋把麦克风拉近。屏幕右侧，主坦血量跌破12%，还在往下掉；治疗的蓝条只剩5%。“盾墙没了！”主坦声音发紧。龙颈深处浮起惨绿色火光。陈锋盯住计时条，手心的汗沿鼠标侧面滑落。吐息冷却只有3.5秒，换位慢半拍，就会烧穿后排。 | 深渊骨龙的血线到了8%，它身上的骨头猛然一震，狂暴开启！“狂暴了，大家注意时间！”陈锋的声音在耳机里响了起来，这时候，主坦的血已经掉到了12%以下，而治疗只剩下5%的蓝。“盾墙没了！”主坦喊道。龙脖子上的绿火越亮越烈，陈锋看着时间条，汗水顺着手指从鼠标上滴落，这头深渊骨龙的吐息技能只有3.5秒的冷却时间，如果换位慢了，那么后排就要被融化。 |

---

## 跨题材 10 篇完整长章实测（特定样本参考 · 腾讯朱雀 API）

10 篇 2,128–3,815 字跨题材 AI 网文长章，Clean-Chunk 切段管线实测：

| 版本 | 全篇平均人类率 ↑ | 分段人类率 ↑ | 硬 AI 占比 ↓ | 零硬 AI 章节 ↑ | 全篇 100% 人类 ↑ | 关键实体保留率 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| 原始 AI 初稿 (`RAW`) | `0.00%` | `0.00% (0/120)` | `50.34%` | `0 / 10` | `0 / 10` | — |
| `4B-ORPO-v7.2` *(Clean-Chunk)* | `80.45%` | `83.18% (89/107)` | `4.31%` | `6 / 10` | `5 / 10` | `49 / 50 (98%)` |
| **`4B-ORPO-v7.3`（本开源模型）** | **`86.52%`** | **`87.50% (91/104)`** | **`2.16%`** | **`8 / 10`** | **`5 / 10`** | **`50 / 50 (100%)`** |

> *客观说明：以上数据为特定跨题材基准样本下的实测参考。不同检测平台的算法口径与文章体裁存在差异，本模型用于辅助创作者消除机器腔与改善语感，不做绝对过检承诺。*

---

## 快速开始

### 1. 6GB 显存本地运行（`llama.cpp` + 129.9 MB LoRA GGUF）

下载社区原版 `Qwen3.5-4B-Q4_K_M.gguf` 与 Hugging Face 仓库中的 `gguf/Qwen3.5-4B-Novel-DeAI-v7.3-lora-f16.gguf`，启动服务：

```bash
llama-server \
  -m Qwen3.5-4B-Q4_K_M.gguf \
  --lora Qwen3.5-4B-Novel-DeAI-v7.3-lora-f16.gguf \
  -ngl 99 -c 4096 \
  --reasoning off --reasoning-budget 0 \
  --port 8080
```

安装依赖并用本仓库内置的 Clean-Chunk CLI 一键润色整章：

```bash
pip install -r requirements.txt

# 仅预览 Clean-Chunk 切块（无需启动模型）
python scripts/deai_novel.py -i examples/sample_ai_draft.txt --dry-run

# 调用本地 llama-server 逐块去 AI 味并原位还原空行排版
python scripts/deai_novel.py \
  -i examples/sample_ai_draft.txt \
  -o outputs/rewritten.txt \
  --base-url http://127.0.0.1:8080/v1 \
  --backend llamacpp
```

### 2. vLLM 高并发部署

```bash
vllm serve soiyu/Qwen3.5-4B-Novel-DeAI-v7.3 \
  --dtype bfloat16 \
  --max-model-len 4096 \
  --port 8000

python scripts/deai_novel.py \
  -i examples/sample_ai_draft.txt \
  -o outputs/rewritten.txt \
  --base-url http://127.0.0.1:8000/v1 \
  --model soiyu/Qwen3.5-4B-Novel-DeAI-v7.3 \
  --backend vllm
```

### 3. Hugging Face Transformers 直接推理

```bash
python scripts/transformers_demo.py -i examples/sample_ai_draft.txt
# 若加载独立 PEFT LoRA 挂载到原版 Qwen/Qwen3.5-4B：
python scripts/transformers_demo.py --lora-subfolder lora -i examples/sample_ai_draft.txt
```

---

## 工程避坑指南（训练与推理实操总结）

1. **必须关闭思维链**：全程使用非思考语料训练，推理时务必传入 `enable_thinking=False`（`llama.cpp` 加 `--reasoning off --reasoning-budget 0`）。
2. **`min_p` 必须设为 `0.0`**：推荐 `temperature=0.62–0.72`、`top_p=0.90`、`min_p=0.0`、`repetition_penalty=1.08`。提高 `min_p` 会剪裁掉中文口语长尾词，导致 AI 味回弹。
3. **Qwen3.5 单独加载 LoRA 陷阱**：使用 `peft` 挂载 `lora/` 到原版 `Qwen/Qwen3.5-4B` 时，**必须使用 `Qwen3_5ForConditionalGeneration`**，严禁使用 `AutoModelForCausalLM`，否则会丢失 LoRA 键名、静默退化回裸基座。
4. **长章务必走 Clean-Chunk**：4B 模型单次吞吐 3,000+ 字容易后半段偷懒复述原文；同时切忌把上一段尾句拼进 `user` 作为上下文，否则极易触发接缝复读。直接使用本仓 [src/clean_chunk.py](./src/clean_chunk.py) 即可规避。
5. **从 SFT 坍缩到两阶段 ORPO**：纯 SFT 在低 loss 下极易陷入局部复制或复读机坍缩；先做第一阶段「反照抄 ORPO」迫使模型放弃平替，再叠加第二阶段「保真 + On-Policy 蒸馏 ORPO」即可在压低硬 AI 率的同时将实体保留率拉回 `100%`。

---

## 仓库目录

```text
├── prompts/
│   └── system_prompt_v73.txt   # 与训练/评测一致的官方 System Prompt
├── src/
│   └── clean_chunk.py          # 零依赖中文网文 Clean-Chunk 切块与排版还原模块
├── scripts/
│   ├── deai_novel.py           # 对接 llama.cpp / vLLM / OpenAI API 的长章 CLI
│   └── transformers_demo.py    # Transformers 全量 / LoRA 推理示例
├── examples/
│   └── sample_ai_draft.txt     # 合成 AI 初稿测试样张
├── tests/
│   └── test_clean_chunk.py     # 单元测试
└── LICENSE                     # Apache-2.0
```

运行单元测试：

```bash
python -m unittest discover -s tests -v
```

---

## 适用场景与常见问题（FAQ）

**Q1：和普通“去AI味提示词 / Skill”相比，专训开源去AI味模型有什么区别？**
- 通用大模型靠 Prompt 润色容易陷入“同义词平替”或“改完依然满屏机器腔（不是……而是……、仿佛、深吸一口气、段尾升华）”，且处理 3,000 字长章时后半段常偷懒复述原文。
- 本模型经过两阶段 ORPO 专训 + Clean-Chunk 分块管线，直接从解码分布层面重塑中文网文语序、动作细节与对白口吻，同时保住人名、地名、数值、技能与伏笔不丢。

**Q2：适合哪些 AI 初稿与创作场景？**
- **网文 / 小说去AI味润色（本地 4B 开源版 + 在线 27B 旗舰版）**：适合起点、番茄、晋江、短篇故事、短剧剧本等 AI 辅助初稿（DeepSeek / Claude / GPT / Gemini 生成稿）的保真精修、降AI痕与口语化润色。
- **微信公众号 / 自媒体文章去AI味润色（在线 27B 旗舰版）**：如需在去AI味的同时原位保留 Markdown 小标题、加粗、列表、引用块、Emoji 与关键数据，可直接使用 [改笔在线润稿台](https://no.aishownow.cn/) 的公众号专训模型。
- **免费 AI 味检测与改后核验**：可直接用免登录的 [改笔 4B-JEV 中文 AI 味检测器](https://no.aishownow.cn/checker.html) 对比润色前后的段落风险分数。

**Q3：本地部署最低需要什么配置？**
- 消费级 **6GB 显存**（如 RTX 2060 / 3060 / 4060）即可通过 `llama.cpp` 加载 `Qwen3.5-4B-Q4_K_M.gguf` + `129.9 MB` 独立 GGUF LoRA，离线免费跑出 `43–50 tok/s`；高并发场景可用 `vLLM` / `SGLang` 直接拉取 Hugging Face 全量 BF16 权重。

---

## 在线工作台与更多指南（改笔 Gaibi）

如果不想折腾本地显卡与推理环境，或者需要处理 **微信公众号专栏 / 自媒体文章去AI味润色（原位保留 Markdown / 小标题 / 加粗 / 引用块 / Emoji 与数据）**：

- **改笔在线去AI味润稿台（Qwen3.5-27B 网文 & 公众号双垂类旗舰模型）**：https://no.aishownow.cn/
- **改笔免费中文 AI 味检测器（MiniZhuque-4B-JEV 双域裁判引擎）**：https://no.aishownow.cn/checker.html
- **中文去AI味实战指南与 50 个高频 AI 套话自查表**：https://no.aishownow.cn/guides/
- **配套教程仓库（《AI 实战写网文：从 0 到 1》）**：https://github.com/soiyu/ai-novel-writing-handbook
- **开源作者交流 QQ 群**：`1125224586`（备注 `GitHub`）

## 开源协议

基于 `Qwen/Qwen3.5-4B` 微调与衍生，代码与模型权重均遵循 **[Apache-2.0 License](./LICENSE)** 开源。
