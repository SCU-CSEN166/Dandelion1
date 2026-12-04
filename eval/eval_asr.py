"""Speech-recognition word error rate (WER) of a Whisper model on labeled speech.

Two sources of speech:
- a Hugging Face dataset (default: Swahili-Kenya from Google FLEURS), with the audio and its reference in each row;
- with --audio_dir, a local folder of voice notes (any format ffmpeg reads, as in src/transcribe.py) and --refs, a
  table of reference transcripts. A file is matched to the reference row whose audio_file is its name, or, if the
  table has no audio_file column, by message_id in file-name order (as main.py --audio numbers them).

Writes each clip's transcript ("text") next to its reference and WER; for a dataset with reference summaries (e.g.
SLUE-TED "abstract"), score summaries of the transcripts with eval_summary.py on that CSV.

Run:  python eval/eval_asr.py --audio_dir data/hidden_test_audio --refs data/hidden_test_transcripts.xlsx \
          --normalizer english -o outputs/asr_hidden_test_whisper-small.csv
      python eval/eval_asr.py -m openai/whisper-medium -d edinburghcstr/edacc --config default --split test \
          --ref_col text --accent Kenyan --language english -n 50 -o outputs/edacc_kenyan_whisper-medium.csv
"""
import argparse
import io
import os
import sys

import pandas as pd
from transformers.models.whisper.english_normalizer import BasicTextNormalizer, EnglishTextNormalizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from transcribe import find_audio_files, load_asr, load_audio_file, transcribe  # noqa: E402


def load_clip(audio: dict) -> dict:
    import soundfile as sf  # pip install soundfile
    arr, sr = sf.read(io.BytesIO(audio["bytes"]) if audio.get("bytes") else audio["path"], dtype="float32")
    return {"raw": arr.mean(axis=1) if arr.ndim > 1 else arr, "sampling_rate": sr}  # stereo -> mono


def word_errors(ref: str, hyp: str) -> tuple[int, int, int, int]:
    """(substitutions, deletions, insertions, reference words) of the fewest word edits that turn ref into hyp."""
    r, h = ref.split(), hyp.split()
    # prev[j]: (edits, subs, dels, ins) to turn the first i-1 reference words into the first j hypothesis words
    prev = [(j, 0, 0, j) for j in range(len(h) + 1)]
    for i in range(1, len(r) + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, len(h) + 1):
            e, s, d, n = prev[j - 1]
            best = (e, s, d, n) if r[i - 1] == h[j - 1] else (e + 1, s + 1, d, n)
            e, s, d, n = prev[j]
            if e + 1 < best[0]:
                best = (e + 1, s, d + 1, n)
            e, s, d, n = cur[j - 1]
            if e + 1 < best[0]:
                best = (e + 1, s, d, n + 1)
            cur.append(best)
        prev = cur
    return prev[-1][1], prev[-1][2], prev[-1][3], len(r)


def corpus_wer(refs: list[str], hyps: list[str]) -> tuple[float, int, int, int, int]:
    """(WER, substitutions, deletions, insertions, reference words) over all clips: total edits / total reference
    words, the same as jiwer.wer on lists."""
    s = d = n = words = 0
    for ref, hyp in zip(refs, hyps):
        cs, cd, cn, cw = word_errors(ref, hyp)
        s, d, n, words = s + cs, d + cd, n + cn, words + cw
    return (s + d + n) / max(words, 1), s, d, n, words


def get_normalizer(name: str, spelling: dict | None = None):
    """basic: lowercase, no punctuation (what earlier results used). english: Whisper's English normalizer, which also
    writes numbers as digits ("forty-two" = "42") and uses US spelling ("centre" = "center")."""
    return EnglishTextNormalizer(spelling or {}) if name == "english" else BasicTextNormalizer()


def read_table(path: str) -> pd.DataFrame:
    return pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)


def match_references(files: list[str], refs: pd.DataFrame, ref_col: str) -> list[str]:
    """The reference transcript of each audio file (files sorted by name)."""
    if "audio_file" in refs.columns:
        by_name = dict(zip(refs["audio_file"].astype(str).map(os.path.basename), refs[ref_col]))
        missing = [os.path.basename(f) for f in files if os.path.basename(f) not in by_name]
        if missing:
            raise SystemExit(f"No reference for {', '.join(missing)} in the audio_file column")
        return [by_name[os.path.basename(f)] for f in files]
    if "message_id" not in refs.columns:
        raise SystemExit("The reference table needs an audio_file or a message_id column")
    by_id = dict(zip(refs["message_id"].astype(int), refs[ref_col]))
    if sorted(by_id) != list(range(1, len(files) + 1)):
        raise SystemExit(f"{len(files)} audio files but message_ids {sorted(by_id)}: they must be 1..{len(files)}")
    return [by_id[i] for i in range(1, len(files) + 1)]


def load_local(args) -> tuple[list[dict], list[dict], list[str]]:
    """(decoded clips, other columns, references) from --audio_dir and --refs."""
    files = find_audio_files([args.audio_dir])
    if not files:
        raise SystemExit(f"No audio files in {args.audio_dir}")
    if args.num_samples:
        files = files[:args.num_samples]
    refs = match_references(files, read_table(args.refs), args.ref_col or "transcript")
    info = [{"message_id": i, "audio_file": os.path.basename(f)} for i, f in enumerate(files, 1)]
    return [load_audio_file(f) for f in files], info, refs


def load_hub(args) -> tuple[list[dict], list[dict], list[str]]:
    """(decoded clips, other columns, references) from a Hugging Face dataset."""
    from datasets import Audio, load_dataset
    ref_col = args.ref_col or "transcription"
    # streaming: only downloads the clips we use, instead of every split (sw_ke train alone is ~3 GB)
    ds = load_dataset(args.dataset, args.config, split=args.split, streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))  # decoded below, so skipped rows are never decoded

    def keep(r):
        # EdAcc marks unscored segments (read-aloud passages) with this ref; Whisper transcribes them -> pure insertions
        if "IGNORE_TIME_SEGMENT_IN_SCORING" in (r[ref_col] or ""):
            return False
        return not args.accent or args.accent.lower() in (r.get("accent") or "").lower()

    rows = list(ds.filter(keep).take(args.num_samples) if args.num_samples else ds.filter(keep))
    info = [{k: v for k, v in r.items() if k not in ("audio", ref_col)} for r in rows]
    return [load_clip(r["audio"]) for r in rows], info, [r[ref_col] for r in rows]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("-m", "--model", default="openai/whisper-small", help="e.g. openai/whisper-large-v3")
    p.add_argument("-d", "--dataset", default="google/fleurs", help="Hugging Face dataset (ignored with --audio_dir)")
    p.add_argument("--config", default="sw_ke", help="FLEURS language, e.g. sw_ke (Swahili-Kenya), en_us")
    p.add_argument("--split", default="test")
    p.add_argument("--audio_dir", help="Score a local folder of audio files instead of a Hugging Face dataset")
    p.add_argument("--refs", help="With --audio_dir: CSV or Excel file of reference transcripts")
    p.add_argument("--ref_col", help="Column with the reference text (default: 'transcript' with --refs, else 'transcription')")
    p.add_argument("--language", help="Language Whisper should transcribe in (default: english with --audio_dir, else swahili)")
    p.add_argument("--normalizer", choices=("basic", "english"), default="basic", help="Text normalization before scoring (see get_normalizer)")
    p.add_argument("--gen_config", help="Borrow the generation config of this model, for fine-tunes with an outdated one, e.g. openai/whisper-medium")
    p.add_argument("--accent", help="Keep only rows whose 'accent' column contains this, e.g. 'Kenyan' (EdAcc)")
    p.add_argument("--hints", help="Spelling hints for Whisper (see src/transcribe.py)")
    p.add_argument("-n", "--num_samples", type=int, default=50, help="0 = all")
    p.add_argument("-o", "--output", default="outputs/asr_out.csv")
    args = p.parse_args()
    if bool(args.audio_dir) != bool(args.refs):
        p.error("--audio_dir and --refs go together")
    language = args.language or ("english" if args.audio_dir else "swahili")

    clips, info, ref = load_local(args) if args.audio_dir else load_hub(args)
    asr = load_asr(args.model, args.gen_config)
    hyp = transcribe(asr, clips, language, args.hints)

    norm = get_normalizer(args.normalizer, getattr(asr.tokenizer, "english_spelling_normalizer", None))
    ref_n, hyp_n = [norm(str(r)) for r in ref], [norm(h) for h in hyp]
    rate, s, d, n, words = corpus_wer(ref_n, hyp_n)
    print(f"WER: {rate:.3f} = {s + d + n}/{words} words (substitutions {s}, deletions {d}, insertions {n}); "
          f"{len(ref)} clips, {args.model}, {args.normalizer} normalizer")

    df = pd.DataFrame(info)
    df.insert(0, "text", hyp)
    df.insert(1, "reference", ref)
    df.insert(2, "wer", [round(corpus_wer([r], [h])[0], 4) for r, h in zip(ref_n, hyp_n)])
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
