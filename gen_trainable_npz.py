#!/usr/bin/env python3
"""
将 prompted_json 格式的原始数据转换为 InstructGo 训练用的 .npz 文件。

用法（从 KataGo/python/ 目录运行）：
  python ../../rawdataset/gen_trainable_npz.py \
      --game-dir ../../rawdataset/prompted_json/2025-06-01a \
      --output ../../rawdataset/trainable/2025-06-01a.npz
"""
import argparse
import json
import os
import re
import sys
import numpy as np

# GTP 坐标片段，用于仅匹配「答案泄露」类短语（不全局删坐标，以保留局面描述里的 Q16、D4 等）
_GTP = r"[A-HJ-T]\d{1,2}"


def _strip_leakage(text: str, policy_target: str) -> str:
    """
    只去掉「下一手/目标点」类答案泄露，保留「黑棋占据 Q16」等局面描述中的坐标。

    policy_target: 当前步 JSON 的 targets.policy_target（如 Q16），用于模糊化「该点即标签」的表述。
    """
    if not text:
        return text

    # 1) 与具体落点无关的泄露短语（任意坐标）
    generic_patterns = [
        r"目标点[为是]?%s(?:（[^）]*）)?" % _GTP,
        r"目标手[为是]?%s" % _GTP,
        r"下一手[为是]?%s" % _GTP,
        r"应走%s" % _GTP,
        r"最佳手[为是]?%s" % _GTP,
        r"建议[在]?%s(?:下子)?" % _GTP,
        r"落点[为是]?%s" % _GTP,
        r"拟在%s(?:下子|落子)?" % _GTP,
        r"应于%s" % _GTP,
        r"应在%s" % _GTP,
    ]
    for p in generic_patterns:
        text = re.sub(p, "", text, flags=re.UNICODE)

    # 2) 当坐标与 policy_target 一致时，模糊化「急所/焦点」类表述（易与标签重合）
    pt = (policy_target or "").strip().upper()
    if pt and re.fullmatch(_GTP, pt):
        esc = re.escape(pt)
        text = re.sub(rf"(?<![A-Za-z]){esc}(?=为关键急所)", "此处", text)
        text = re.sub(rf"(?<![A-Za-z]){esc}(?=是下一回合战略焦点)", "此处", text)
        text = re.sub(rf"(?<![A-Za-z]){esc}(?=为下一回合战略焦点)", "此处", text)
        text = re.sub(rf"(?<![A-Za-z]){esc}(?=为最新一手)", "此处", text)

    # 3) 清理多余空白与标点簇
    text = re.sub(r"[，、；]{2,}", "，", text)
    text = re.sub(r"[：:]\s*[，、]", "：", text)
    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r"（\s*）", "", text)
    return text.strip()

# 确保能 import katago
_HERE = os.path.dirname(os.path.abspath(__file__))
_KATAGO_PYTHON = os.path.join(_HERE, "..", "KataGo", "python")
sys.path.insert(0, _KATAGO_PYTHON)

from katago.game.gamestate import GameState
from katago.game.board import Board
from katago.game.features import Features
from katago.train import modelconfigs

COL_LETTERS = "ABCDEFGHJKLMNOPQRST"  # 跳过 I，围棋惯例

def gtp_to_move_index(coord: str) -> int:
    """'Q16' -> 300, 'PASS' -> 361"""
    coord = coord.strip().upper()
    if coord in ("PASS", ""):
        return 361
    x = COL_LETTERS.index(coord[0])
    y = int(coord[1:]) - 1
    return y * 19 + x

def gtp_to_board_loc(coord: str, board: Board):
    """'Q16' -> Board.loc(x, y)"""
    coord = coord.strip().upper()
    if coord in ("PASS", ""):
        return Board.PASS_LOC
    x = COL_LETTERS.index(coord[0])
    y = int(coord[1:]) - 1
    return board.loc(x, y)

def json_player_to_board(to_play: int) -> int:
    """JSON to_play: 1=黑, 0=白 -> Board.BLACK=1, Board.WHITE=2"""
    return Board.BLACK if to_play == 1 else Board.WHITE

_EMPTY_REGION_PATTERNS = {"空旷，无子。", "完全空旷，无子。", "空旷，无子", "空旷无子。", "空旷无子", ""}
MAX_REGION_CHARS = 60


def build_instruction(step: dict) -> str:
    target_str = (step.get("targets") or {}).get("policy_target") or ""
    sd = step.get("semantic_description", {})
    parts = []
    for key in ("global_summary_cn", "phase_explanation"):
        raw = sd.get(key, "").strip()
        val = _strip_leakage(raw, target_str) if raw else ""
        if val:
            parts.append(val)
    # region summary：过滤空洞内容，截断至 MAX_REGION_CHARS，保留局面坐标
    for region in step.get("regions", []):
        s = region.get("summary", "").strip()
        if s and s not in _EMPTY_REGION_PATTERNS:
            s = s[:MAX_REGION_CHARS]
            parts.append(f"[{region['region_id']}] {s}")
    return "\n".join(parts) if parts else "请根据当前局面决定最佳着法。"

def process_game(game_dir: str, config: dict, board_size: int = 19):
    index_path = os.path.join(game_dir, "index.json")
    with open(index_path, encoding="utf-8") as f:
        idx = json.load(f)

    rules = GameState.RULES_CHINESE
    gs = GameState(board_size=board_size, rules=rules)
    feats = Features(config, board_size)

    all_spatial, all_global, all_targets, all_instructions = [], [], [], []
    skipped = 0

    for fname in idx["files"]:
        step_path = os.path.join(game_dir, fname)
        with open(step_path, encoding="utf-8") as f:
            step = json.load(f)

        target_str = step.get("targets", {}).get("policy_target", "")
        if not target_str:
            skipped += 1
            continue

        # 提取当前局面的 KataGo 特征（在落子之前）
        bin_input, global_input = gs.get_input_features(feats)

        target_idx = gtp_to_move_index(target_str)
        inst = build_instruction(step)

        all_spatial.append(bin_input[0])    # [22, 19, 19]
        all_global.append(global_input[0])  # [19]
        all_targets.append(target_idx)
        all_instructions.append(inst)

        # 落子以推进局面到下一步
        to_play = step["state"]["to_play"]
        pla = json_player_to_board(to_play)
        loc = gtp_to_board_loc(target_str, gs.board)
        gs.play(pla, loc)

    print(f"Processed {len(all_targets)} steps, skipped {skipped}")
    return (
        np.array(all_spatial, dtype=np.float32),
        np.array(all_global, dtype=np.float32),
        np.array(all_targets, dtype=np.int64),
        np.array(all_instructions, dtype=object),
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game-dir", required=True, help="prompted_json 下的某局游戏目录")
    parser.add_argument("--output", required=True, help="输出 .npz 文件路径")
    parser.add_argument("--model-kind", default="b6c96", help="KataGo 模型配置名")
    args = parser.parse_args()

    if args.model_kind in modelconfigs.base_config_of_name:
        config = modelconfigs.base_config_of_name[args.model_kind].copy()
    else:
        config = modelconfigs.base_config_of_name["b6c96"].copy()

    spatial, global_inp, targets, instructions = process_game(args.game_dir, config)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez(
        args.output,
        input_spatial=spatial,
        input_global=global_inp,
        target_move=targets,
        instructions=instructions,
    )
    print(f"Saved: {args.output}")
    print(f"  input_spatial : {spatial.shape}")
    print(f"  input_global  : {global_inp.shape}")
    print(f"  target_move   : {targets.shape}")
    print(f"  instructions  : {instructions.shape}")
    print(f"\n前3条 instruction 示例:")
    for i, inst in enumerate(instructions[:3]):
        print(f"  [{i}] target={targets[i]} ({['A1..'][0]}...) | {inst[:80]}...")

if __name__ == "__main__":
    main()