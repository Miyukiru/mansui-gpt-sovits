# -*- coding: utf-8 -*-
"""路径与运行参数。所有脚本共用，可用环境变量覆盖。"""
import os
import sys

# 仓库根目录（本文件所在目录）
ROOT = os.path.dirname(os.path.abspath(__file__))

# 上游 GPT-SoVITS 仓库目录
GPT_SOVITS_DIR = os.environ.get("GPT_SOVITS_DIR", os.path.join(ROOT, "GPT-SoVITS"))

# 模型与训练集根目录（发布包解压位置）
MODEL_ROOT = os.environ.get("MODEL_ROOT", os.path.join(ROOT, "models"))

# 训练集目录，内含 104 句参考音频与 sui.list
CLIP_DIR = os.environ.get("CLIP_DIR", os.path.join(MODEL_ROOT, "穗穗语音训练集"))

# 合成结果输出目录
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(ROOT, "outputs"))

# 配音脚本的工作目录（分段缓存、报告、修正片段）
WORK_DIR = os.environ.get("WORK_DIR", os.path.join(ROOT, "voiceover", "work"))

# faster-whisper 模型缓存目录
ASR_CACHE = os.environ.get("ASR_CACHE", os.path.join(ROOT, ".cache", "whisper"))

# 推理设备：cpu / cuda / mps
DEVICE = os.environ.get("GSV_DEVICE", "cpu")
IS_HALF = os.environ.get("GSV_HALF", "0") == "1"

# Web 服务监听地址
HOST = os.environ.get("GSV_HOST", "0.0.0.0")
PORT = int(os.environ.get("GSV_PORT", "9874"))

# 预训练底模（相对 GPT-SoVITS 仓库根目录）
HUBERT = "GPT_SoVITS/pretrained_models/chinese-hubert-base"
BERT = "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"

# 默认权重（作者推荐的组合）
DEFAULT_GPT = "GPT_weights_v2/suisui-e15.ckpt"
DEFAULT_SOVITS = "SoVITS_weights_v2/suisui_e8_s184.pth"


def enter_gpt_sovits():
    """切到 GPT-SoVITS 目录并注入 import 路径。

    上游代码在加载权重、底模时使用相对其仓库根目录的路径，
    因此必须先 chdir 再 import。
    """
    if not os.path.isdir(GPT_SOVITS_DIR):
        raise SystemExit(
            "未找到 GPT-SoVITS 目录：%s\n"
            "请先执行 install.sh，或设置环境变量 GPT_SOVITS_DIR 指向已克隆的仓库。" % GPT_SOVITS_DIR
        )
    os.chdir(GPT_SOVITS_DIR)
    if GPT_SOVITS_DIR not in sys.path:
        sys.path.insert(0, GPT_SOVITS_DIR)
    sub = os.path.join(GPT_SOVITS_DIR, "GPT_SoVITS")
    if sub not in sys.path:
        sys.path.insert(0, sub)
    return GPT_SOVITS_DIR


def tts_config(gpt=None, sovits=None, device=None):
    """构造 GPT-SoVITS 推理配置。"""
    from GPT_SoVITS.TTS_infer_pack.TTS import TTS_Config

    dev = device or DEVICE
    return TTS_Config(
        {
            "custom": {
                "device": dev,
                "is_half": IS_HALF if dev != "cpu" else False,
                "version": "v2",
                "t2s_weights_path": gpt or DEFAULT_GPT,
                "vits_weights_path": sovits or DEFAULT_SOVITS,
                "cnhuhbert_base_path": HUBERT,
                "bert_base_path": BERT,
            }
        }
    )
