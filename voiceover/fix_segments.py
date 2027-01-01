# -*- coding: utf-8 -*-
"""对指定段落做多候选抽卡 + ASR 回听打分，挑发音最准的一条"""
import os, sys, json, argparse, difflib, re
import numpy as np
import soundfile as sf

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import config
import make_voiceover as mv

from opencc import OpenCC
cc = OpenCC("t2s")


def clean(s):
    s = cc.convert(s)
    s = re.sub(r"[，。、；：？！…\s,.!?;:—\-“”\"'‘’（）()]", "", s)
    return s.replace("二零二七", "2027")


def sim(a, b):
    return difflib.SequenceMatcher(None, clean(a), clean(b)).ratio()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", required=True)
    ap.add_argument("--idx", required=True, help="逗号分隔的段号")
    ap.add_argument("--refs", default="59,73,71,49,89,42,45")
    ap.add_argument("--seeds", default="42,123")
    ap.add_argument("--keep", type=int, default=1)
    args = ap.parse_args()

    from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
    from faster_whisper import WhisperModel

    pipe = TTS(config.tts_config())
    asr = WhisperModel("large-v3", device="cpu", compute_type="int8",
                       download_root=config.ASR_CACHE, cpu_threads=5)

    rep = json.load(open(os.path.join(mv.WORK, f"report_scale{args.scale}.json"), encoding="utf-8"))
    rows = {r["i"]: r for r in rep["report"]}
    scale = float(args.scale)
    fixed_dir = os.path.join(mv.WORK, "fixed")
    os.makedirs(fixed_dir, exist_ok=True)

    for i in [int(x) for x in args.idx.split(",")]:
        r = rows[i]
        base_speed = r["speed"] / scale  # 反推基准语速
        sp = round(min(base_speed * scale, 1.6), 3)
        best = None
        print(f"\n=== 段 {i:02d} {r['text']} (speed={sp})", flush=True)
        for ref in args.refs.split(","):
            ref = ref.strip()
            if not ref.endswith(".wav"):
                ref = f"{ref}.wav"
            if ref not in mv.CLIPS:
                continue
            for seed in [int(x) for x in args.seeds.split(",")]:
                sr, audio = mv.synth(pipe, r["text"], ref, sp, seed=seed)
                audio = mv.trim_silence(audio, sr)
                audio = mv.level(audio)
                tmp = os.path.join(mv.WORK, f"cand_{i}_{ref}_{seed}.wav")
                sf.write(tmp, audio, sr)
                segs, _ = asr.transcribe(tmp, language="zh", beam_size=5, vad_filter=False,
                                         condition_on_previous_text=False)
                heard = "".join(s.text for s in segs)
                sc = sim(heard, r["text"])
                print(f"  ref={ref} seed={seed} dur={len(audio)/sr:.2f}s score={sc:.3f} heard={heard}", flush=True)
                if best is None or sc > best[0] + 0.02:
                    best = (sc, ref, seed, audio, sr, heard)
        sc, ref, seed, audio, sr, heard = best
        out = os.path.join(fixed_dir, f"{args.scale}_{i:02d}.wav")
        sf.write(out, audio, sr)
        meta = {"i": i, "text": r["text"], "ref": ref, "seed": seed, "speed": sp,
                "score": round(sc, 3), "heard": heard, "dur": round(len(audio) / sr, 2)}
        json.dump(meta, open(out.replace(".wav", ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"  -> 选中 ref={ref} seed={seed} score={sc:.3f} ({heard})", flush=True)


if __name__ == "__main__":
    main()
