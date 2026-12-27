"""Word-level verbatim transcription (free, local, no API key): faster-whisper, or Cohere Transcribe 2 with a CUDA GPU.

Every script in this kit reads the same JSON shape:
  {"language": "ko", "duration": 123.4,
   "words": [{"type": "word", "text": "hello", "start": 0.42, "end": 0.98}, ...]}

Also writes a packed phrase view (<name>.packed.md) — the reading view for humans
and agents. Cached per source: existing JSON is never overwritten (delete to redo).

Usage:
  python transcribe.py <video> [--edit-dir DIR] [--model large-v3] [--language ko] [--engine cohere]
"""
import argparse, json, os, subprocess, sys

sys.stdout.reconfigure(encoding="utf-8")


def pack(words, path):
    lines, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        gap = (nxt["start"] - w["end"]) if nxt else 99
        if gap >= 0.7 or w["text"].rstrip().endswith((".", "?", "!")):
            t = cur[0]["start"]
            stamp = f"[{int(t // 60):02d}:{int(t % 60):02d}]"
            lines.append(f"{stamp} " + " ".join(x["text"] for x in cur))
            cur = []
    if cur:
        t = cur[0]["start"]
        lines.append(f"[{int(t // 60):02d}:{int(t % 60):02d}] " + " ".join(x["text"] for x in cur))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def quiet_parts(audio, rate, longest=240, look=20):
    """Cut a long recording into parts of at most `longest` s, each cut at the quietest 0.2 s near the end of the part."""
    import numpy as np
    step, parts, at = rate // 5, [], 0
    while len(audio) - at > longest * rate:
        tail = audio[at + (longest - look) * rate:at + longest * rate]
        loud = [float(np.abs(tail[i:i + step]).mean()) for i in range(0, len(tail) - step + 1, step)]
        cut = at + (longest - look) * rate + int(np.argmin(loud)) * step + step // 2
        parts.append((at, audio[at:cut]))
        at = cut
    return parts + [(at, audio[at:])]


def cohere(path, language, name="CohereLabs/cohere-transcribe-2.0", rate=16000):
    import numpy as np
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768
    proc = AutoProcessor.from_pretrained(name)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(name, dtype=torch.float16).to("cuda")
    words = []
    for at, part in quiet_parts(audio, rate):
        x = proc.apply_transcription_request(part, language=language, transcript_mode="verbatim").to("cuda", dtype=model.dtype)
        with torch.inference_mode():
            out = model.generate(**x, return_alignment_logits=True)
        index = {"audio_chunk_index": x["audio_chunk_index"]} if x.get("audio_chunk_index") is not None else {}
        text = proc.decode(out.sequences, skip_special_tokens=True, **index)
        timed = proc.align_word_timestamps(text, out.alignment_logits, x["attention_mask"], language=language, **index)
        for c in (timed[0] if isinstance(timed, list) else timed)["chunks"]:
            words.append((c["text"], at / rate + c["timestamp"][0], at / rate + c["timestamp"][1]))
    return words, language, len(audio) / rate


def whisper(path, language, name):
    from faster_whisper import WhisperModel
    segments, info = WhisperModel(name, compute_type="auto").transcribe(
        path, language=language, word_timestamps=True, condition_on_previous_text=False)
    return [(w.word, w.start, w.end) for seg in segments for w in seg.words or []], info.language, info.duration


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--edit-dir", default=None, help="output dir (default: <video dir>/edit)")
    ap.add_argument("--model", default="large-v3",
                    help="faster-whisper model: large-v3 (CJK accuracy) | small (speed)")
    ap.add_argument("--language", default=None, help="ISO code; autodetect if omitted")
    ap.add_argument("--engine", choices=("whisper", "cohere"), default="whisper",
                    help="cohere: closer word times and full punctuation; needs CUDA, 5 GB VRAM and --language (SETUP.md 4)")
    args = ap.parse_args()
    if args.engine == "cohere" and not args.language:
        ap.error("--engine cohere needs --language")

    edit = args.edit_dir or os.path.join(os.path.dirname(os.path.abspath(args.video)) or ".", "edit")
    tdir = os.path.join(edit, "transcripts")
    os.makedirs(tdir, exist_ok=True)
    base = os.path.splitext(os.path.basename(args.video))[0]
    out_json = os.path.join(tdir, base + ".json")
    if os.path.exists(out_json):
        print(f"cached: {out_json}  (delete the file to re-transcribe)")
        return

    timed, language, duration = (cohere(args.video, args.language) if args.engine == "cohere"
                                 else whisper(args.video, args.language, args.model))
    words = [{"type": "word", "text": t.strip(), "start": round(float(a), 3), "end": round(float(b), 3)}
             for t, a, b in timed if t.strip()]
    data = {"language": language, "duration": round(duration, 2), "words": words}
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    pack(words, os.path.join(tdir, base + ".packed.md"))
    print(f"{len(words)} words  lang={language}  -> {out_json}")


if __name__ == "__main__":
    main()
