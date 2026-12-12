import json
import os
import re
from pathlib import Path

INPUT_DIR = ""  # TODO e.g. "/path/to/datasets_rhqa/SQAFormat"
OUTPUT_DIR = Path(INPUT_DIR).with_name("SQAFormat_woCoT")
def extract_answer(text):
    if not text:
        return text

    match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text

def process_json_file(input_path, output_path):
    print(f"Processing {input_path.name}...")

    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    for entry in data:
        if 'caption' in entry and entry['caption']:
            entry['caption'] = extract_answer(entry['caption'])

        if 'ref_captions' in entry and entry['ref_captions']:
            if isinstance(entry['ref_captions'], list):
                entry['ref_captions'] = [extract_answer(cap) for cap in entry['ref_captions']]
            else:
                entry['ref_captions'] = extract_answer(entry['ref_captions'])

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"  -> Saved to {output_path.name}")

def main():
    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)

    output_dir.mkdir(parents=True, exist_ok=True)

    json_files = list(input_dir.glob('*.json'))

    print(f"Found {len(json_files)} JSON files to process\n")

    for json_file in json_files:
        output_path = output_dir / json_file.name
        try:
            process_json_file(json_file, output_path)
        except Exception as e:
            print(f"Error processing {json_file.name}: {e}")

    print(f"\nProcessing complete! Results saved to {output_dir}")

if __name__ == '__main__':
    main()
