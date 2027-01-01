# -*- coding: utf-8 -*-
"""满穗 GPT-SoVITS v2 本地推理台（CPU）"""
import os
import re
import sys
import time
import threading
from datetime import datetime

import gc
import ctypes

import numpy as np
import gradio as gr

import config

REPO = config.enter_gpt_sovits()
MODEL_ROOT = config.MODEL_ROOT
CLIP_DIR = config.CLIP_DIR
OUT_DIR = config.OUT_DIR
os.makedirs(OUT_DIR, exist_ok=True)

import torch

torch.set_num_threads(4)

from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

# ---------------------------------------------------------------- 模型组合
MODELS = {
    "suisui-e15 + suisui_e8_s184（作者推荐）": (
        "GPT_weights_v2/suisui-e15.ckpt",
        "SoVITS_weights_v2/suisui_e8_s184.pth",
    ),
    "mansui-e10 + mansui_e8_s648": (
        "GPT_weights_v2/mansui-e10.ckpt",
        "SoVITS_weights_v2/mansui_e8_s648.pth",
    ),
    "mansui-e5 + mansui_e4_s324": (
        "GPT_weights_v2/mansui-e5.ckpt",
        "SoVITS_weights_v2/mansui_e4_s324.pth",
    ),
}

# ---------------------------------------------------------------- 参考音频与文本
def load_clips():
    clips = {}
    list_path = os.path.join(CLIP_DIR, "sui.list")
    with open(list_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) < 4:
                continue
            wav = os.path.basename(parts[0].replace("\\", "/"))
            clips[wav] = parts[3].strip()
    return clips


CLIPS = load_clips()
CLIP_KEYS = sorted(CLIPS.keys(), key=lambda x: int(re.sub(r"\D", "", x) or 0))
CLIP_CHOICES = [
    (f"{k}  {CLIPS[k][:34]}{'…' if len(CLIPS[k]) > 34 else ''}", k) for k in CLIP_KEYS
]

# ---------------------------------------------------------------- 初始化推理管线
print("正在加载 GPT-SoVITS v2 模型（CPU）……", flush=True)
_t0 = time.time()
first_gpt, first_sovits = next(iter(MODELS.values()))
CFG = config.tts_config(gpt=first_gpt, sovits=first_sovits)
TTS_PIPE = TTS(CFG)
CURRENT_MODEL = [next(iter(MODELS.keys()))]
LOCK = threading.Lock()
print(f"模型加载完成，用时 {time.time() - _t0:.1f}s", flush=True)


def release_memory():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def switch_model(name: str):
    if name == CURRENT_MODEL[0]:
        return f"当前模型：**{name}**"
    gpt, sovits = MODELS[name]
    with LOCK:
        TTS_PIPE.init_t2s_weights(gpt)
        TTS_PIPE.init_vits_weights(sovits)
        CURRENT_MODEL[0] = name
    release_memory()
    return f"已切换模型：**{name}**"


def on_clip_change(key: str):
    path = os.path.join(CLIP_DIR, key) if key else None
    return CLIPS.get(key, ""), path


def synthesize(model_name, ref_key, custom_audio, prompt_text, text, lang, top_k, top_p, temperature, speed, rep_pen, seed):
    if not (text or "").strip():
        raise gr.Error("请输入要合成的文本")
    if model_name != CURRENT_MODEL[0]:
        switch_model(model_name)

    ref_path = custom_audio or (os.path.join(CLIP_DIR, ref_key) if ref_key else None)
    if not ref_path or not os.path.exists(ref_path):
        raise gr.Error("请选择参考音频，或上传一段参考音频")
    ptext = (prompt_text or "").strip() or CLIPS.get(ref_key, "")
    if not ptext:
        raise gr.Error("请填写参考音频对应的文本")

    inputs = {
        "text": text.strip(),
        "text_lang": lang,
        "ref_audio_path": ref_path,
        "prompt_text": ptext,
        "prompt_lang": "zh",
        "top_k": int(top_k),
        "top_p": float(top_p),
        "temperature": float(temperature),
        "text_split_method": "cut5",
        "batch_size": 1,
        "speed_factor": float(speed),
        "parallel_infer": True,
        "repetition_penalty": float(rep_pen),
        "seed": int(seed),
    }

    t0 = time.time()
    chunks = []
    with LOCK:
        for sr, audio in TTS_PIPE.run(inputs):
            chunks.append(audio)
    if not chunks:
        raise gr.Error("合成失败，未返回音频")
    audio = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    dur = len(audio) / sr
    cost = time.time() - t0

    name = f"mansui_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
    import soundfile as sf

    out_path = os.path.join(OUT_DIR, name)
    sf.write(out_path, audio, sr)
    result = (sr, audio)
    del audio, chunks
    release_memory()

    info = (
        f"**合成完成**：音频 {dur:.2f} 秒，耗时 {cost:.1f} 秒（CPU，实时率 {cost / max(dur, 0.01):.1f}x）\n\n"
        f"- 模型：{model_name}\n"
        f"- 参考音频：`{os.path.basename(ref_path)}`\n"
        f"- 输出文件：`{out_path}`"
    )
    return result, info


# ---------------------------------------------------------------- 界面
CSS = """
.gradio-container {max-width: 1180px !important;}
footer {display: none !important;}
"""

with gr.Blocks(title="满穗 GPT-SoVITS 语音合成", css=CSS, theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 满穗 · GPT-SoVITS v2 语音合成\n"
        "选择权重组合与参考音频，输入文本即可生成语音。参考音频的语气直接决定输出效果，换一句参考往往比调参数更有效。"
    )
    with gr.Row():
        with gr.Column(scale=5):
            model = gr.Radio(
                choices=list(MODELS.keys()),
                value=next(iter(MODELS.keys())),
                label="模型（GPT + SoVITS 权重组合）",
            )
            model_status = gr.Markdown(f"当前模型：**{CURRENT_MODEL[0]}**")
            ref_key = gr.Dropdown(
                choices=CLIP_CHOICES,
                value=CLIP_KEYS[0] if CLIP_KEYS else None,
                label="参考音频（穗穗语音训练集 104 句，语气决定输出效果）",
                interactive=True,
            )
            ref_player = gr.Audio(label="参考音频试听", interactive=False)
            prompt_text = gr.Textbox(label="参考音频文本（可修改）", lines=2)
            with gr.Accordion("使用自定义参考音频（可选）", open=False):
                custom_audio = gr.Audio(label="上传参考音频（3~10 秒干声效果最佳）", type="filepath")
                gr.Markdown("上传后将优先使用自定义音频，请同时填写参考音频文本。")
        with gr.Column(scale=6):
            text = gr.Textbox(
                label="要合成的文本",
                lines=5,
                value="良爷，今天天气真好，我们一起去河边放风筝吧。",
                placeholder="输入中文（支持中英混合），建议一次不超过 200 字",
            )
            with gr.Row():
                lang = gr.Radio(
                    choices=[("自动识别", "auto"), ("中文", "zh"), ("英文", "en")],
                    value="auto",
                    label="文本语言",
                )
            with gr.Accordion("高级参数", open=False):
                with gr.Row():
                    top_k = gr.Slider(1, 50, value=15, step=1, label="top_k")
                    top_p = gr.Slider(0.1, 1.0, value=1.0, step=0.05, label="top_p")
                    temperature = gr.Slider(0.1, 1.5, value=1.0, step=0.05, label="temperature")
                with gr.Row():
                    speed = gr.Slider(0.6, 1.6, value=1.0, step=0.05, label="语速")
                    rep_pen = gr.Slider(1.0, 2.0, value=1.35, step=0.05, label="重复惩罚")
                    seed = gr.Number(value=-1, precision=0, label="随机种子（-1 随机）")
            btn = gr.Button("开始合成", variant="primary", size="lg")
            out_audio = gr.Audio(label="合成结果", type="numpy", interactive=False)
            info = gr.Markdown("")

    ref_key.change(on_clip_change, inputs=ref_key, outputs=[prompt_text, ref_player], queue=False)
    model.change(switch_model, inputs=model, outputs=model_status, queue=False)
    btn.click(
        synthesize,
        inputs=[model, ref_key, custom_audio, prompt_text, text, lang, top_k, top_p, temperature, speed, rep_pen, seed],
        outputs=[out_audio, info],
    )

    demo.load(on_clip_change, inputs=ref_key, outputs=[prompt_text, ref_player])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1, max_size=8).launch(
        server_name=config.HOST,
        server_port=config.PORT,
        share=False,
        show_error=True,
        inbrowser=False,
        quiet=False,
    )
