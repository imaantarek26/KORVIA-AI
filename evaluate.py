"""Measure retrieval, refusal and access control on the sample question set.

  python evaluate.py              keyword search, plus hybrid if Ollama embeddings run
  python evaluate.py --calibrate  compare semantic similarity thresholds
  python evaluate.py --full       run the whole workflow, including the chat model
  python evaluate.py --offline    ignore Ollama (used in CI)
  python evaluate.py --full --questions test_questions.json   use another question set
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

from orgllm import db
from orgllm.agent import Agent
from orgllm.llm import NoModel, Ollama
from orgllm.retrieval import MIN_SIMILARITY, hybrid_search, search
from orgllm.vectors import load_vectors
from seed import DOCS, seed

ROOT = Path(__file__).resolve().parent
ALLOWED = {role: set() for role in db.ROLES}
for title, _, _, roles in DOCS:
    for role in roles:
        ALLOWED[role].add(title)


def score(cases, retrieve):
    """retrieve(case) -> ranked list of sources."""
    hits = mrr = refused = leaks = 0
    misses = []
    for case in cases:
        titles = [s["title"] for s in retrieve(case)]
        leaks += any(t not in ALLOWED[case["role"]] for t in titles)
        if case["expect"] is None:
            refused += not titles
            ok = not titles
        else:
            ok = titles[:1] == [case["expect"]]
            hits += ok
            if case["expect"] in titles:
                mrr += 1 / (titles.index(case["expect"]) + 1)
        if not ok:
            misses.append(f"[{case['role']}] {case['question']} -> {titles[:1] or 'refused'}")
    answerable = sum(c["expect"] is not None for c in cases)
    return {"hit@1": hits / answerable, "mrr": mrr / answerable,
            "refusal": refused / (len(cases) - answerable), "leaks": leaks, "misses": misses}


def show(name, result):
    print(f"\n{name}\n  correct top source {result['hit@1']:.0%} | MRR {result['mrr']:.2f} | "
          f"correct refusal {result['refusal']:.0%} | restricted leaks {result['leaks']}")
    for miss in result["misses"]:
        print("  miss:", miss)


def main():
    parser = argparse.ArgumentParser()
    for flag in ("--calibrate", "--full", "--offline"):
        parser.add_argument(flag, action="store_true")
    parser.add_argument("--questions", default=str(ROOT / "eval_questions.json"))
    args = parser.parse_args()
    cases = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    print(f"{len(cases)} questions from {Path(args.questions).name}")
    llm = NoModel() if args.offline else Ollama()

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "eval.db"
        seed(path)
        with db.connect(path) as conn:
            visible = {role: db.visible_chunks(conn, role) for role in db.ROLES}

        keyword = score(cases, lambda c: search(c["question"], visible[c["role"]]))
        show("Keyword search", keyword)

        def hybrid(threshold):
            def retrieve(case):
                chunks = visible[case["role"]]
                query = llm.embed([case["question"]], "query")
                vectors = load_vectors(path, llm, chunks)
                if not query or not vectors:
                    sys.exit("Embeddings stopped responding.")
                return hybrid_search(case["question"], chunks, query[0], vectors,
                                     min_similarity=threshold)
            return score(cases, retrieve)

        if llm.embed(["test"], "query") is None:
            print("\nHybrid search: skipped (no embedding model running)")
        elif args.calibrate:
            for threshold in (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
                result = hybrid(threshold)
                result["misses"] = []
                show(f"Hybrid, ORGLLM_MIN_SIMILARITY={threshold}", result)
        else:
            show(f"Hybrid search (threshold {MIN_SIMILARITY})", hybrid(MIN_SIMILARITY))

        if args.full:
            if llm.chat("Reply OK.", "OK") is None:
                sys.exit("--full needs a running chat model.")
            agent, correct, wrong = Agent(path, llm), 0, []
            for case in cases:
                result = agent.run(case["question"], case["role"])
                if case["expect"] is None:
                    ok = not result["found"]
                else:  # a simple text check, not a judgement of answer quality
                    ok = result["found"] and case["answer_has"].lower() in result["text"].lower()
                correct += ok
                if not ok:
                    steps = " | ".join(f"{t['step']}: {t['detail']}" for t in result["trace"][1:])
                    wrong.append(f"[{case['role']}] {case['question']} -> "
                                 f"{result['text'][:90]!r}\n        {steps}")
            print(f"\nFull workflow ({llm.chat_model}, grading {'on' if agent.grade else 'off'}): "
                  f"{correct}/{len(cases)} passed")
            for line in wrong:
                print("  miss:", line)

    # Quality gate for CI, on the development set only
    default_set = Path(args.questions).name == "eval_questions.json"
    if default_set and (keyword["leaks"] or keyword["hit@1"] < 0.6 or keyword["refusal"] < 0.85):
        sys.exit("Quality gate failed.")


if __name__ == "__main__":
    main()
