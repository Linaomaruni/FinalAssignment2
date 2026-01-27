import json
from pathlib import Path

TCGA_DIR = "tcga_data"
SPLIT_DIR = "data/splits"
OUTPUT_DIR = "data/vllm_inputs"


def load_reports():
    reports = {}
    with open(f"{TCGA_DIR}/tcga_reports.jsonl") as f:
        for line in f:
            obj = json.loads(line)
            reports[obj["pid"]] = obj["report"]
    return reports


def main():
    reports = load_reports()
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    for split_name in ["train", "val", "test"]:
        split_path = f"{SPLIT_DIR}/{split_name}.json"

        with open(split_path) as f:
            pids = json.load(f)

        output_path = f"{OUTPUT_DIR}/{split_name}.jsonl"
        count = 0

        with open(output_path, "w") as out:
            for pid in pids:
                if pid not in reports:
                    continue
                record = {
                    "pid": pid,
                    "text": reports[pid],
                }
                out.write(json.dumps(record) + "\n")
                count += 1

        print(f"Wrote {count} records to {output_path}")


if __name__ == "__main__":
    main()
