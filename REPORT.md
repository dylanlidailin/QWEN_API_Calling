# InstructGo 数据集困难与应对方法报告

## 一、背景

本项目目标是将 QWEN API 生成的围棋语义描述数据（`prompted_json/`）转换为可直接用于 InstructGo 模型训练的 NPZ 数据集。每一条样本由三部分组成：

- **局面特征**：KataGo 提取的 `input_spatial [22,19,19]` 与 `input_global [19]`
- **自然语言 instruction**：描述当前局面的中文文本（来自 QWEN API 生成）
- **标签**：`target_move`，即人类棋手在该局面实际落子的 GTP 坐标（如 `Q16`、`G13`）

模型需要读懂 instruction，结合 KataGo policy prior，自回归生成一个合法坐标字符串。

我的目标是从小的数据集下手。

## 二、数据集核心困难

### 2.1 标签与语义难对齐

**现象**：相似的 instruction 对应完全不同的 target，或不同的描述对应相似的 target。

**示例**：

| 步 | instruction 核心 | target |
|----|-----------------|--------|
| step_0002 | 「黑占Q16，白占D4，对角星布局」 | Q3 |
| step_0003 | 「黑连续占Q16与Q3，白应D4」 | D17 |

两条描述都提到 Q16、D4，但 target 分别是 Q3 和 D17。描述里缺少足够的差异化信号让模型区分方向，而全局 284 条样本覆盖了一整盘 284 手棋，每手都有独特战略背景，样本量远不足以让模型学到稳定的策略规律。

---

### 2.2 三类文本噪声

#### ① 答案泄露（Answer Leakage）

QWEN 生成的 `global_summary_cn` 中，有时会直接包含目标落点坐标：

```
原文: "目标点为Q16，双方……"
```

这类表述让模型在 instruction 里直接读到标签，导致虚假高准确率——模型学到的是"抄答案"而非"读懂局面"。

#### ② 空白区域无效噪声

开局早期，9 个棋盘区域中有 6-7 个描述均为「空旷，无子。」。这些内容拼入 instruction 既浪费 token，又没有任何决策信息，却都带着 `[region_id]` 前缀占据 prompt 空间。

#### ③ 描述风格不统一

同一战略概念（如"星位"）在不同步骤的描述方式差异显著：

- step_0002 top_right：`「构成星位起点」`
- step_0003 top_right：`「构成右上角高位双子配置，具外势潜力」`

描述粒度和用词随机性强，模型难以从这些描述里提炼稳定的策略特征。

---

### 2.3 Prompt 截断导致模型无法生成坐标（核心工程问题）

**现象**：训练初期，inference 日志始终出现：

```
[inference] padding: seq_len=384 real_len=384 num_pad=0 last_real_pos=383
[inference] LLM 原始下一 token: '黑' / '角' / '手之一。\n用户意图：分析并'
[inference] target=J3  pred=生成 '、Q8、R8、Q' -> (解析失败) ✗
[inference] target=O9  pred=生成 '手之一。\n用户意图：分析并' -> (解析失败) ✗
```

**根本原因**：

HuggingFace tokenizer 默认 `truncation_side="right"`。当中盘局面（第 50–200 手）的 instruction 加上棋盘 ASCII 图、策略输出，总长度超过 `max_len=384` token 时，tokenizer 从右侧截断——正好截掉了 prompt 末尾的：

```
Please decide the next move...<|im_end|>
<|im_start|>assistant

Next position: 
```

模型看不到任何"该输出坐标"的提示，只能延续 instruction 中的中文文本往下生成，所有预测均以「解析失败」告终。

**量化**：中盘 instruction 若含 9 个 region 完整描述，token 数可达 300–500，加上棋盘（约 100 token）和固定前后缀（约 80 token），远超 384 的上限。

---

## 三、应对方法

### 3.1 选择性泄露过滤（替代全局坐标删除）

**问题**：最初方案是用正则删除所有 GTP 坐标（`[A-HJ-T]\d{1,2}`），但这会把「黑棋占据Q16」这类描述局面状态的合法坐标一并删除，导致语义残缺（「白棋、等」），反而增加噪声。

**解决方案**：只删除「答案类短语」中的坐标，保留「局面描述类」坐标。

在 `gen_trainable_npz.py` 中实现 `_strip_leakage(text, policy_target)`，仅针对以下模式进行过滤：

```python
generic_patterns = [
    r"目标点[为是]?[A-HJ-T]\d{1,2}",
    r"下一手[为是]?[A-HJ-T]\d{1,2}",
    r"应走[A-HJ-T]\d{1,2}",
    r"最佳手[为是]?[A-HJ-T]\d{1,2}",
    r"落点[为是]?[A-HJ-T]\d{1,2}",
    # ... 共10类泄露模式
]
```

该函数只作用于 `global_summary_cn` 和 `phase_explanation` 两个字段；**region summary 保留原始坐标**，确保「右上角黑Q16–R16形成接触」这类关键局面信息不被破坏。

---

### 3.2 空 Region 过滤 + Region 字数上限

**解决方案**：在 `build_instruction` 函数中加入两道过滤：

```python
_EMPTY_REGION_PATTERNS = {"空旷，无子。", "完全空旷，无子。", "空旷，无子", ""}
MAX_REGION_CHARS = 60

for region in step.get("regions", []):
    s = region.get("summary", "").strip()
    if s and s not in _EMPTY_REGION_PATTERNS:
        s = s[:MAX_REGION_CHARS]          # 截断至60字
        parts.append(f"[{region['region_id']}] {s}")
```

- **空 region 过滤**：开局时跳过 6–7 个无内容区域，节省约 100–150 token
- **60字上限**：防止中盘单条 region 描述膨胀至 80+ 字，确保多个区域都能在预算内表达

---

### 3.3 Token 预算动态截断（保证答案前缀不被截）

**解决方案**：在 `train_lm_decides.py` 中引入 `_fit_insts_to_budget()`，每个样本先测量固定部分的 token 开销，再把 instruction 截断至剩余预算：

```python
def _fit_insts_to_budget(go_plate_strs, user_insts, policy_strs, tokenizer, max_len, answer_strs=None):
    fitted = []
    for i, (gp, inst, ps) in enumerate(zip(go_plate_strs, user_insts, policy_strs)):
        # 用空 instruction 构建 shell prompt，测量固定 token 开销
        shell = build_prompt_batch_with_chat(
            [gp], [""], [ps], tokenizer,
            include_answer_prefix=True, answer_strs=...
        )[0]
        shell_len = len(tokenizer.encode(shell, add_special_tokens=False))
        budget = max_len - shell_len - 4    # 4 token 安全余量
        # 将 instruction 截断至 budget
        inst_ids = tokenizer.encode(inst, add_special_tokens=False)
        fitted.append(tokenizer.decode(inst_ids[:budget]) if len(inst_ids) > budget else inst)
    return fitted
```

该函数在**训练循环、推理日志、eval_acc 三处**均调用，确保每条样本的 prompt 末尾始终保留：

```
Please decide the next move...<|im_end|>
<|im_start|>assistant

Next position: 
```

---

## 四、修复效果

### 修复前

```
[inference] padding: seq_len=384 real_len=384 num_pad=0   ← 满截断，答案前缀消失
[inference] target=J3  pred=生成 '、Q8、R8、Q' -> (解析失败) ✗
[inference] target=O9  pred=生成 '手之一。\n用户意图：分析并' -> (解析失败) ✗
```

### 修复后

```
[inference] padding: seq_len=384 real_len=378 num_pad=6   ← 有余量，答案前缀完整保留
[inference] target=G13 pred=生成 'G13' -> G13 ✓  loss=0.8937
[inference] target=T13 pred=生成 'T12' -> T12 ✗  loss=1.4291   ← 预测在正确区域
```

模型已能生成合法 GTP 坐标，Epoch 1 整体 loss 降至 **2.39**，推理解析成功率从 0% 提升至可正常评估水平，正在持续训练中。

---

## 五、已知局限与后续工作

- **样本量不足**：284 条单局样本，中盘每手局面高度独特，难以泛化
- **描述风格随机性**：QWEN 输出粒度不一致，需更结构化的 prompt engineering 或后处理规范化
- **KataGo policy 未充分利用**：当前 policy prior 对各样本输出概率均匀（约 0.003），说明 KataGo checkpoint 与数据格式尚未完全对齐
- **后续**：合并多局数据（`2025-06-02a`~`d`），增大样本量并提升局面多样性
