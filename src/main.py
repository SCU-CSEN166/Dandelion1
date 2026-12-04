"""Turn exported WhatsApp messages / voice-note transcripts into anonymized tables and a field report.

Writes to the --out folder:
  messages.csv    one row per message: anonymized text, relevance, activity type, head count, duplicates,
                  sensitive topic, and confidence with the reasons to review it (see tables.py)
  follow_ups.csv  one row per sentence that asks someone to act
  report.md       with -s: the summary report, written from the anonymized text with sentences about one person
                  in sensitive messages withheld

Run:  python src/main.py -d data/hidden_test_transcripts.xlsx -o outputs/hidden_test --extract_info -s <model>
Voice notes: python src/main.py -d data/hidden_test_audio --audio -o outputs/hidden_test_audio -s <model>
"""
import argparse
import os

import pandas as pd
import torch
from datasets import Dataset

from load_dataset import prepare_dataset
from relevance import is_chitchat
from summarize import summarize_text
from tables import FOLLOWUP_COLUMNS, MESSAGE_COLUMNS, build_followups, build_message_table, write_table
from transcribe import DEFAULT_ASR_MODEL, find_audio_files, transcribe_files


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-d", "--dataset", required=True, help="Local file (.csv, .tsv, .json, .jsonl, .xlsx, .parquet, .txt) or Hugging Face dataset; with --audio, a folder of voice notes")
    parser.add_argument("-o", "--out", required=True, help="Folder for messages.csv, follow_ups.csv and report.md")
    parser.add_argument("-s", "--summarizer", help="Model that writes report.md (e.g. meta-llama/Llama-3.1-8B-Instruct); no report without it")
    parser.add_argument("-l", "--length", type=int, default=100, help="Minimum length of the report in tokens")
    parser.add_argument("-m", "--max_new_tokens", type=int, default=1024, help="Maximum length of the report in tokens")
    parser.add_argument("--filter_relevant", action="store_true", help="Write the report from Event messages only (the tables keep every message)")
    parser.add_argument("--classifier_model", default="facebook/bart-large-mnli", help="Zero-shot model for Event / Chit-chat")
    parser.add_argument("--extract_info", action="store_true", help="Also ask a QA model for each Event's activity and head count")
    parser.add_argument("--qa_model", default="deepset/roberta-base-squad2", help="QA model for --extract_info")
    audio = parser.add_argument_group("voice notes")
    audio.add_argument("--audio", action="store_true", help="-d is a folder (or glob pattern) of audio/video files: transcribe them with Whisper first, one message per file in file-name order")
    audio.add_argument("--asr_model", default=DEFAULT_ASR_MODEL, help="Whisper model for --audio (e.g. openai/whisper-medium)")
    audio.add_argument("--language", default="english", help="Language Whisper should transcribe in")
    audio.add_argument("--hints", help="Spelling hints for Whisper: a text file, or a comma-separated list of local names and places")
    audio.add_argument("--save_transcripts", help="Also save the transcripts to this CSV, to rerun later with -d and no --audio. They are NOT redacted")
    args = parser.parse_args(argv)
    if args.audio:
        if os.path.isfile(args.dataset) and not find_audio_files([args.dataset]):
            parser.error(f"--audio needs a folder of audio files, not {args.dataset}")
    else:
        if os.path.isdir(args.dataset):
            parser.error(f"{args.dataset} is a folder: add --audio to transcribe the voice notes in it")
        if args.hints or args.save_transcripts:
            parser.error("--hints and --save_transcripts need --audio")
    return args


def load_voice_notes(args: argparse.Namespace) -> Dataset:
    """Transcribe every audio file in args.dataset into a dataset with message_id, audio_file and transcript."""
    files = find_audio_files([args.dataset])
    if not files:
        raise SystemExit(f"No audio files found in {args.dataset}")
    transcripts = transcribe_files(files, args.asr_model, args.language, args.hints)
    if args.save_transcripts:
        os.makedirs(os.path.dirname(args.save_transcripts) or ".", exist_ok=True)
        transcripts.to_csv(args.save_transcripts, index=False)
        print(f"Saved {args.save_transcripts} (not redacted)")
    return Dataset.from_pandas(transcripts)


def report_facts(messages: pd.DataFrame) -> list[str]:
    """The message table's activity type and head count, one line per Event, given to the summarizer as extra
    context, so the report states the same facts as messages.csv."""
    facts = []
    for _, row in messages[messages["relevance"] == "Event"].iterrows():
        count = str(row["participants"]).strip()
        fact = f"- Event: {row['activity_type']}" + (f" | Attendees/Participants: {count}" if count else "")
        if row["duplicate_of"] != "none":
            fact += " | possibly the same activity as an earlier report"
        facts.append(fact)
    return facts


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        print("Warning: CUDA is not available")
    os.makedirs(args.out, exist_ok=True)

    source = load_voice_notes(args) if args.audio else args.dataset
    dataset = prepare_dataset(source, classify_relevance=True, classifier_model=args.classifier_model,
                              extract_info=args.extract_info, qa_model=args.qa_model)
    rows = list(dataset)
    messages = build_message_table(rows)
    for name, table, columns in (("messages.csv", messages, MESSAGE_COLUMNS),
                                 ("follow_ups.csv", build_followups(messages), FOLLOWUP_COLUMNS)):
        write_table(table, os.path.join(args.out, name), columns)
        print(f"Saved {os.path.join(args.out, name)}")

    if args.summarizer:
        texts = messages["report_text"]
        if args.filter_relevant:  # only the report is filtered; the tables keep every message
            texts = texts[[not is_chitchat(label) for label in messages["relevance"]]]
        facts = report_facts(messages)
        summary = summarize_text("\n".join(t for t in texts if t and t.strip()), args.summarizer, args.length,
                                 max_new_tokens=args.max_new_tokens, extracted_info=facts or None)
        path = os.path.join(args.out, "report.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(summary)
        print(f"Saved {path}" if summary else f"Warning: the summarizer generated nothing; wrote an empty {path}")


if __name__ == "__main__":
    main()
