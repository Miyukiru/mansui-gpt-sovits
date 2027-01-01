# -*- coding: utf-8 -*-
import os, sys, json, glob, re, difflib
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import config
import make_voiceover as mv
from opencc import OpenCC
from faster_whisper import WhisperModel
cc = OpenCC("t2s")
def clean(s):
    s = cc.convert(s); s = re.sub(r"[，。、；：？！…\s,.!?;:—\-“”\"'‘’（）()]", "", s)
    return s.replace("二零二七", "2027")
scale = sys.argv[1]; idx = sys.argv[2]
rep = json.load(open(os.path.join(mv.WORK, f"report_scale{scale}.json"), encoding="utf-8"))
rows = {r["i"]: r for r in rep["report"]}
m = WhisperModel("large-v3", device="cpu", compute_type="int8", download_root=config.ASR_CACHE, cpu_threads=5)
for i in [int(x) for x in idx.split(",")]:
    text = rows[i]["text"]
    for f in sorted(glob.glob(os.path.join(mv.WORK, "cand", f"{scale}_{i:02d}_*.wav"))):
        segs, _ = m.transcribe(f, language="zh", beam_size=5, vad_filter=False, condition_on_previous_text=False)
        heard = "".join(s.text for s in segs)
        sc = difflib.SequenceMatcher(None, clean(heard), clean(text)).ratio()
        print(f"{os.path.basename(f)} score={sc:.3f} heard={heard}", flush=True)
