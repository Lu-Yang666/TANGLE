"""Export the benchmark's nonempty session histories for native ingestion."""

import argparse
from pathlib import Path

from tangle_protocol import ROOT, read_rows, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the per-persona JSON files")
    args = parser.parse_args()

    personas = read_rows(ROOT / "data/personas/test.jsonl")
    dialogues = read_rows(ROOT / "data/dialogues/test.jsonl")
    histories = {persona["persona_id"]: [] for persona in personas}
    for row in sorted(dialogues, key=lambda row: (row["persona_id"], row["session_id"])):
        turns = row["turns"]
        if row["record_format"] == "memory_notes":
            turns = [note["content"] for note in turns]
        histories[row["persona_id"]].append({
            "session_id": row["session_id"],
            "date": row["date"],
            "record_format": row["record_format"],
            "turns": turns,
        })

    args.output.mkdir(parents=True, exist_ok=False)
    for persona in personas:
        persona_id = persona["persona_id"]
        sessions = histories[persona_id]
        save_json(args.output / f"p{persona_id:02d}_sessions.json", {
            "persona_id": persona_id,
            "persona_name": persona["persona_name"],
            "persona": persona["description"],
            "total_sessions": len(sessions),
            "sessions": sessions,
        })
    print(f"Exported {len(dialogues):,} sessions across {len(personas)} persona histories.")


if __name__ == "__main__":
    main()
