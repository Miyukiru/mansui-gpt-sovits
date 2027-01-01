# -*- coding: utf-8 -*-
"""按提词稿生成《满穗·新年提词配音》"""
import os, sys, time, json, hashlib
import numpy as np
import soundfile as sf

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import config

REPO = config.enter_gpt_sovits()
MODEL_ROOT = config.MODEL_ROOT
CLIP_DIR = config.CLIP_DIR
WORK = config.WORK_DIR
SEG_DIR = os.path.join(WORK, "segments")
os.makedirs(SEG_DIR, exist_ok=True)

import torch
torch.set_num_threads(4)

# 参考音频文本
CLIPS = {}
for line in open(os.path.join(CLIP_DIR, "sui.list"), encoding="utf-8"):
    p = line.strip().split("|")
    if len(p) >= 4:
        CLIPS[os.path.basename(p[0].replace("\\", "/"))] = p[3].strip()

# (文本, 参考音频, 语速, 停顿秒, 备注)
SEGMENTS = [
    ("其实总觉得自己没用的人，", "14.wav", 0.90, 0.50, "委屈、轻"),
    ("并不是真的不行，", "59.wav", 0.92, 0.18, "平缓"),
    ("而是对自己，", "58.wav", 0.88, 0.32, "欲言又止"),
    ("太苛刻。", "58.wav", 0.82, 1.00, "放慢、尾音落下"),
    ("如果你在失眠，说明你扛得太重；", "42.wav", 0.90, 0.28, "轻叹"),
    ("如果你在发呆，说明你累得太久；", "59.wav", 0.90, 0.28, "更温柔"),
    ("如果你在呼吸，就已经，", "73.wav", 0.88, 0.38, "停顿"),
    ("很了不起。", "73.wav", 0.80, 1.00, "放慢、重音"),
    ("我想停下来，是疲惫的我需要喘口气。", "33.wav", 0.93, 0.50, "稍坚定"),
    ("我还在往前走，是倔强的我没打算认输。", "41.wav", 0.93, 0.50, "韧劲"),
    ("我想丢掉的只是负担，", "45.wav", 0.88, 0.50, "核心、放慢"),
    ("而不是，", "58.wav", 0.82, 0.40, "轻下来"),
    ("我自己。", "58.wav", 0.78, 1.50, "最软、留白"),
    ("在新的一年里，", "49.wav", 0.93, 0.50, "变暖"),
    ("愿你累了就能安心停下，不必每天跑得飞快。", "71.wav", 0.92, 0.32, "温柔叮嘱"),
    ("二零二七年很长，还有很多没看过的花开，", "83.wav", 0.95, 0.32, "轻快、画面感"),
    ("很多安稳的夜晚在等着你。", "73.wav", 0.90, 1.00, "安稳"),
    ("穗穗想你，", "71.wav", 0.82, 0.42, "贴耳"),
    ("好好吃饭。", "71.wav", 0.80, 0.50, "最软"),
    ("新年快乐，大哥哥、大姐姐。", "49.wav", 0.88, 0.00, "带笑意淡出"),
]

TARGET_TOTAL = float(os.environ.get("TARGET_TOTAL", "39.5"))


def seg_hash(text, ref, speed, seed):
    key = f"{text}|{ref}|{speed:.3f}|{seed}"
    return hashlib.md5(key.encode("utf-8")).hexdigest()[:12]


def trim_silence(x, sr, lead=0.04, tail=0.14, rel_thr=0.012):
    peak = float(np.max(np.abs(x))) or 1.0
    idx = np.where(np.abs(x) > peak * rel_thr)[0]
    if len(idx) == 0:
        return x
    s = max(0, idx[0] - int(lead * sr))
    e = min(len(x), idx[-1] + int(tail * sr))
    return x[s:e]


def level(x, target_db=-21.0, max_gain_db=6.0):
    rms = np.sqrt(np.mean(np.square(x.astype(np.float64)))) or 1e-9
    gain_db = target_db - 20 * np.log10(rms)
    gain_db = max(-max_gain_db, min(max_gain_db, gain_db))
    return x * (10 ** (gain_db / 20))


def synth(pipe, text, ref, speed, seed=42, **kw):
    inputs = {
        "text": text,
        "text_lang": "zh",
        "ref_audio_path": os.path.join(CLIP_DIR, ref),
        "prompt_text": CLIPS[ref],
        "prompt_lang": "zh",
        "top_k": kw.get("top_k", 15),
        "top_p": kw.get("top_p", 0.95),
        "temperature": kw.get("temperature", 0.95),
        "text_split_method": "cut5",
        "batch_size": 1,
        "speed_factor": float(speed),
        "parallel_infer": True,
        "repetition_penalty": 1.35,
        "seed": seed,
    }
    chunks = []
    for sr, audio in pipe.run(inputs):
        chunks.append(audio)
    audio = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
    audio = audio.astype(np.float32) / 32768.0
    return sr, audio


def main():
    scale = float(os.environ.get("SPEED_SCALE", "1.0"))
    from GPT_SoVITS.TTS_infer_pack.TTS import TTS

    pipe = TTS(config.tts_config())

    parts, report = [], []
    for i, (text, ref, speed, pause, note) in enumerate(SEGMENTS, 1):
        sp = round(min(speed * scale, 1.60), 3)
        h = seg_hash(text, ref, sp, 42)
        wav_path = os.path.join(SEG_DIR, f"{i:02d}_{h}.wav")
        if os.path.exists(wav_path):
            audio, sr = sf.read(wav_path, dtype="float32")
            cached = True
        else:
            t0 = time.time()
            sr, audio = synth(pipe, text, ref, sp)
            audio = trim_silence(audio, sr)
            audio = level(audio)
            sf.write(wav_path, audio, sr)
            cached = False
        dur = len(audio) / sr
        parts.append((audio, sr, pause))
        report.append({"i": i, "text": text, "ref": ref, "speed": sp, "note": note,
                       "speech": round(dur, 2), "pause": pause, "cached": cached})
        print(f"[{i:02d}] {dur:5.2f}s +{pause:.2f}s  ref={ref} speed={sp}  {text[:18]}", flush=True)

    total = sum(len(a) / sr for a, sr, p in parts) + sum(p for _, _, p in parts)
    print(f"TOTAL speech+pause = {total:.2f}s", flush=True)
    json.dump({"report": report, "total": total, "scale": scale},
              open(os.path.join(WORK, f"report_scale{scale}.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
