"""검색 결과끼리 근거 Recall@10(A)을 짝 비교한다. 사용: python -m evaluation.compare_retrieval K1 L40 L40rw (첫 태그가 기준)"""
import json, sys
from math import comb

from evaluation.generation_eval import CORPUS, OUT, load_questions, read_jsonl
from evaluation.score_retrieval import TYPES, score_question

questions = {q["id"]: q for q in load_questions() if q["type"] != "unanswerable"}
file_of = dict(line.split("\t")[:2] for line in (CORPUS / "uploads_P.tsv").read_text().splitlines())
base = None
for tag in sys.argv[1:]:
    rows = read_jsonl(OUT / f"retrieval_P_{tag}_run1.jsonl")
    hit = {i: score_question(q, rows[i]["variants"]["A"], file_of)["strict10"] for i, q in questions.items()}
    base = base or hit
    up, down = (sum(a[i] and not b[i] for i in hit) for a, b in ((hit, base), (base, hit)))
    n = up + down
    p = min(1, 2 * sum(comb(n, x) for x in range(min(up, down) + 1)) / 2**n)
    sizes = sorted(sum(len(s["snippet"]) for s in r["variants"]["A"]) for r in rows.values())
    print(json.dumps({"tag": tag, "recall": round(sum(hit.values()) / len(hit), 4), "hit": sum(hit.values()), "얻음": up, "잃음": down, "p": round(p, 4), "글자 중앙값": sizes[len(sizes) // 2],
                      "문서 최대 글자": max(len(s["snippet"]) for r in rows.values() for s in r["variants"]["A"]), "유형": {t: sum(hit[i] for i in hit if questions[i]["type"] == t) for t in TYPES}}, ensure_ascii=False))
