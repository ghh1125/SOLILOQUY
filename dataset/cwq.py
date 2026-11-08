"""The fixed ComplexWebQuestions evaluation split."""
import json
from pathlib import Path

SPLIT_PATH = Path(__file__).parent / "splits" / "cwq-dev.json"


def load_split():
    split = json.loads(SPLIT_PATH.read_text())
    records = split["records"]
    ids = [record["source_id"] for record in records]
    offsets = [record["source_offset"] for record in records]
    if (split["dataset"] != "cwq" or split["split"] != "dev"
            or split["count"] != len(records) or not records
            or len(set(ids)) != len(ids) or len(set(offsets)) != len(offsets)
            or offsets != sorted(offsets) or any(i < 0 for i in offsets)):
        raise ValueError("Invalid CWQ split manifest")
    return split


def select_records(raw, split):
    """Select official records without changing their content or ordering."""
    selected = []
    for record in split["records"]:
        offset = record["source_offset"]
        if offset >= len(raw) or raw[offset]["ID"] != record["source_id"]:
            raise ValueError("CWQ source does not match the fixed split")
        selected.append(raw[offset])
    return selected


def source_rows(path, count):
    split = load_split()
    raw = json.loads(Path(path).read_text())
    if [row["ID"] for row in raw] != [r["source_id"] for r in split["records"]]:
        raise ValueError("CWQ input does not match the fixed split")
    return [{"id": f"cwq:dev_{record['source_offset']}", "source_id": row["ID"],
             "question": row["question"],
             "answers": list(dict.fromkeys(value for answer in row["answers"]
                        for value in [answer["answer"], *answer.get("aliases", [])] if value))}
            for record, row in list(zip(split["records"], raw))[:count]]
