"""Measure board STT on real recordings: character error rate and negation keeping.

Record each sentence in stt_sentences.csv as <id>.wav (mono, any rate) into one folder, e.g.
    arecord -D plughw:4,0 -f S16_LE -r 16000 -c 1 -d 4 S07.wav
then on the board:
    python3 stt_eval.py --wav-dir ~/stt_rec --out ~/stt_rec/report.csv
Uses the school-provided SenseVoice model (~/voice/models), same settings as voice_handson.py.
"""
import argparse
import csv
import os
from pathlib import Path
import re
import time
import wave

import numpy as np
import sherpa_onnx

HERE = Path(__file__).resolve().parent
# Negation markers, matched on spaceless text. "안" alone is excluded when it starts 안내/안녕/안전/안쪽/안에.
NEGATIONS = {"못": r"못", "안": r"안(?!내|녕|전|쪽|에)", "아직": r"아직", "말고": r"말고", "하지마": r"하지마", "않": r"않"}


def norm(text):
    return re.sub(r"[\s.,!?·]", "", text)


def cer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hc in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rc != hc))
    return d[len(h)] / max(len(r), 1)


def negations(text):
    t = re.sub(r"\s", "", text)
    return sorted(name for name, pattern in NEGATIONS.items() if re.search(pattern, t))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wav-dir", type=Path, required=True)
    ap.add_argument("--sentences", type=Path, default=HERE / "stt_sentences.csv")
    ap.add_argument("--models", default=os.path.expanduser("~/voice/models"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    m = args.models
    asr = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=f"{m}/sense-voice/model.int8.onnx", tokens=f"{m}/sense-voice/tokens.txt",
        language="ko", use_itn=True, num_threads=4)
    rows = []
    for item in csv.DictReader(args.sentences.open(encoding="utf-8")):
        path = args.wav_dir / f"{item['id']}.wav"
        if not path.exists():
            continue
        with wave.open(str(path)) as w:
            sr, ch = w.getframerate(), w.getnchannels()
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        if ch > 1:
            x = x.reshape(-1, ch)[:, 0]
        peak, rms = float(np.abs(x).max()), float(np.sqrt((x ** 2).mean()))
        t = time.time()
        st = asr.create_stream(); st.accept_waveform(sr, x); asr.decode_stream(st)
        hyp = st.result.text.strip()
        lost = [n for n in negations(item["text"]) if n not in negations(hyp)]
        rows.append({"id": item["id"], "focus": item["focus"], "reference": item["text"], "recognized": hyp,
                     "cer": round(cer(item["text"], hyp), 3), "negation_lost": " ".join(lost),
                     "peak": round(peak, 3), "rms": round(rms, 4), "clipped": peak >= 0.99,
                     "too_quiet": rms < 0.01, "stt_s": round(time.time() - t, 2)})
        r = rows[-1]
        flag = " ⚠부정어 누락" if lost else ""
        print(f"{r['id']} CER {r['cer']:.2f} | {r['reference']} -> {r['recognized']}{flag}"
              f"{' [클리핑]' if r['clipped'] else ''}{' [소리 작음]' if r['too_quiet'] else ''}")
    if not rows:
        raise SystemExit("녹음 파일(<id>.wav)을 찾지 못했습니다.")
    exact = sum(r["cer"] == 0 for r in rows)
    print(f"\n문장 {len(rows)}개 · 완전히 맞음 {exact} · 평균 CER {sum(r['cer'] for r in rows)/len(rows):.3f}"
          f" · 부정어 누락 {sum(bool(r['negation_lost']) for r in rows)}건"
          f" · 클리핑 {sum(r['clipped'] for r in rows)} · 소리 작음 {sum(r['too_quiet'] for r in rows)}")
    if args.out:
        with args.out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print("저장:", args.out)


if __name__ == "__main__":
    main()
