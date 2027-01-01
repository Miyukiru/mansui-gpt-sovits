# -*- coding: utf-8 -*-
import os, sys, json, argparse
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import config
import make_voiceover as mv
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("--scale", required=True)
ap.add_argument("--idx", required=True)
ap.add_argument("--refs", required=True)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
pipe = TTS(config.tts_config())
rep = json.load(open(os.path.join(mv.WORK, f"report_scale{args.scale}.json"), encoding="utf-8"))
rows = {r["i"]: r for r in rep["report"]}
scale = float(args.scale)
CAND_DIR = os.path.join(mv.WORK, "cand")
os.makedirs(CAND_DIR, exist_ok=True)
for i in [int(x) for x in args.idx.split(",")]:
    r = rows[i]
    sp = round(min(r["speed"] / scale * scale, 1.6), 3)
    for ref in args.refs.split(","):
        ref = ref if ref.endswith(".wav") else ref + ".wav"
        sr, audio = mv.synth(pipe, r["text"], ref, sp, seed=args.seed)
        audio = mv.trim_silence(audio, sr); audio = mv.level(audio)
        out = os.path.join(CAND_DIR, f"{args.scale}_{i:02d}_{ref}_{args.seed}.wav")
        sf.write(out, audio, sr)
        print(f"GEN {out} dur={len(audio)/sr:.2f}s", flush=True)
