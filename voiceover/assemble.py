# -*- coding: utf-8 -*-
"""把分段配音拼接成成片，并导出时间轴 SRT"""
import os, sys, json, argparse
import numpy as np
import soundfile as sf

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import config
import make_voiceover as mv

WORK = mv.WORK
SEG_DIR = mv.SEG_DIR
OUT_DIR = WORK


def fmt_ts(t):
    h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60
    return f"{h:02d}:{m:02d}:{int(s):02d},{int(round((s - int(s)) * 1000)):03d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--lead", type=float, default=0.25)
    ap.add_argument("--tail", type=float, default=0.6)
    ap.add_argument("--srt", action="store_true")
    ap.add_argument("--pause-scale", type=float, default=1.0)
    args = ap.parse_args()

    rep = json.load(open(os.path.join(WORK, f"report_scale{args.scale}.json"), encoding="utf-8"))
    rows = rep["report"]
    pieces, timeline = [], []
    sr = 32000
    t = args.lead
    pieces.append(np.zeros(int(args.lead * sr), dtype=np.float32))

    for r in rows:
        h = mv.seg_hash(r["text"], r["ref"], r["speed"], 42)
        fixed = os.path.join(WORK, "fixed", f"{args.scale}_{r['i']:02d}.wav")
        path = fixed if os.path.exists(fixed) else os.path.join(SEG_DIR, f"{r['i']:02d}_{h}.wav")
        audio, sr = sf.read(path, dtype="float32")
        start = t
        pieces.append(audio)
        t += len(audio) / sr
        timeline.append({"i": r["i"], "text": r["text"], "start": round(start, 2), "end": round(t, 2), "note": r["note"]})
        gap = r["pause"] * args.pause_scale
        if r["i"] == rows[-1]["i"]:
            gap = args.tail
        pieces.append(np.zeros(int(gap * sr), dtype=np.float32))
        t += gap

    full = np.concatenate(pieces)
    fi = int(0.05 * sr); fo = int(1.4 * sr)
    full[:fi] *= np.linspace(0, 1, fi) ** 2
    full[-fo:] *= np.linspace(1, 0, fo) ** 2
    peak = float(np.max(np.abs(full)))
    if peak > 0.98:
        full = full * (0.98 / peak)

    wav = os.path.join(OUT_DIR, args.name + ".wav")
    sf.write(wav, full, sr)
    print(f"WAV {wav}  {len(full)/sr:.2f}s  peak={20*np.log10(np.max(np.abs(full))+1e-9):.2f}dB")

    if args.srt:
        srt = os.path.join(OUT_DIR, args.name + ".srt")
        with open(srt, "w", encoding="utf-8") as f:
            for n, item in enumerate(timeline, 1):
                f.write(f"{n}\n{fmt_ts(item['start'])} --> {fmt_ts(item['end'])}\n{item['text']}\n\n")
        print("SRT", srt)

    json.dump({"name": args.name, "duration": round(len(full) / sr, 2), "timeline": timeline},
              open(os.path.join(OUT_DIR, args.name + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for item in timeline:
        print(f"  {item['start']:5.2f}-{item['end']:5.2f}  {item['text']}")


if __name__ == "__main__":
    main()
