import json

INPUT_PATH = "tcga_data/tcga_reports.jsonl"
OUTPUT_PATH = "vllm/src/data/tcga_decoder_input.jsonl"

PROMPT_PREFIX = (
    "You are an experienced clinical pathologist. "
    "Rewrite the following diagnostic report into concise, structured "
    "histopathological findings. Remove irrelevant administrative details. "
    "Do not add new information or speculate.\n\nREPORT:\n"
)

with open(INPUT_PATH, "r") as fin, open(OUTPUT_PATH, "w") as fout:
    for line in fin:
        obj = json.loads(line)

        pid = obj["pid"]
        report = obj["report"]

        decoder_obj = {
            "pid": pid,
            "prompt": PROMPT_PREFIX + report
        }

        fout.write(json.dumps(decoder_obj) + "\n")

print(" Decoder input written to", OUTPUT_PATH)