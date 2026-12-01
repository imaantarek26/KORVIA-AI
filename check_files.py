"""Preview how your own files will be read. Nothing is saved or uploaded.

  python check_files.py "C:\\path\\policy.pdf" "C:\\path\\sop.docx"
"""
import sys
from pathlib import Path

from orgllm.agent import extract_procedure
from orgllm.ingest import extract_chunks


def check(path):
    print(f"\n=== {path.name}")
    try:
        chunks = extract_chunks(path.name, path.read_bytes())
    except Exception as error:  # report every unreadable file and carry on
        print(f"  FAILED: {error}")
        return False
    if not chunks:
        print("  FAILED: no readable text (a scanned PDF needs OCR first)")
        return False
    words = sum(len(text.split()) for _, text in chunks)
    procedures = sum(bool(extract_procedure(text)) for _, text in chunks)
    print(f"  OK: {len(chunks)} passage(s), {words} words, {procedures} with steps or forms")
    for section, text in chunks[:3]:
        print(f"  - [{section}] {' '.join(text.split())[:100]}")
    return True


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    results = [check(Path(name)) for name in sys.argv[1:]]
    sys.exit(0 if all(results) else 1)
