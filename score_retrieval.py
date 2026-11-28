"""검색 결과(retrieval_*.jsonl)를 사전 등록 기준으로 채점한다.

사용: python -m evaluation.score_retrieval --cond P [--runs 1,2,3]
근거 적중: 정답 문서의 소스가 상위 k에 있고, 그 소스의 snippet(LLM에 넘어가는 본문)에
          근거 인용문의 절반 이상 길이(최소 20자) 연속 구간이 들어 있을 때. 공백은 무시한다.
"""

import argparse
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORPUS = Path(__file__).resolve().parents[2] / "corpus"
TYPES = ["acronym", "named_entity", "numeric", "semantic", "multi_doc"]
K = 10


def strip(text: str) -> str:
    return re.sub(r"\s+", "", text)


def evidence_in(snippet: str, quote: str) -> bool:
    body, target = strip(snippet), strip(quote)
    window = max(20, len(target) // 2)
    if len(target) <= window:
        return target in body
    return any(target[i : i + window] in body for i in range(0, len(target) - window + 1))


def score_question(question: dict, sources: list[dict], file_of: dict) -> dict:
    """소스 순위 목록에서 근거별 적중 순위를 구한다(없으면 None)."""
    ev_rank, doc_rank = [], []
    for evidence in question["evidence"]:
        gold = file_of[str(evidence["doc_id"])]
        e_rank = d_rank = None
        for rank, source in enumerate(sources[:K], start=1):
            if source["resource_id"] != gold:
                continue
            d_rank = rank
            if evidence_in(source["snippet"], evidence["quote"]):
                e_rank = rank
            break  # 리랭커가 문서당 소스 하나로 합치므로 같은 문서는 한 번만 나온다
        ev_rank.append(e_rank)
        doc_rank.append(d_rank)
    hits = [r for r in ev_rank if r is not None]
    dcg = sum(1 / math.log2(r + 1) for r in hits)
    idcg = sum(1 / math.log2(i + 2) for i in range(len(ev_rank)))
    return {
        "strict10": all(r is not None for r in ev_rank),
        "any10": bool(hits),
        "strict5": all(r is not None and r <= 5 for r in ev_rank),
        "doc10": all(r is not None for r in doc_rank),
        "mrr": 1 / min(hits) if hits else 0.0,
        "ndcg": dcg / idcg,
    }


def mcnemar_exact(b: int, c: int) -> float:
    """짝 비교 양측 정확 검정. b, c = 한쪽만 맞은 질문 수."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def bootstrap_diff(a: list[float], b: list[float], seed: int = 20261110, n: int = 10000):
    rng = random.Random(seed)
    size = len(a)
    diffs = []
    for _ in range(n):
        idx = [rng.randrange(size) for _ in range(size)]
        diffs.append(sum(a[i] - b[i] for i in idx) / size)
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cond", choices=["P", "T"], required=True)
    parser.add_argument("--runs", default="1,2,3")
    parser.add_argument("--questions", default=str(ROOT / "eval_set_v2.jsonl"))
    parser.add_argument("--results", default=str(ROOT / "results"))
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    file_of = {}
    for line in (CORPUS / f"uploads_{args.cond}.tsv").read_text().splitlines():
        doc_id, file_id, _ = line.split("\t")
        file_of[doc_id] = file_id
    questions = {
        q["id"]: q
        for q in (json.loads(line) for line in Path(args.questions).read_text().splitlines() if line.strip())
        if q["type"] != "unanswerable"
    }
    runs = [int(r) for r in args.runs.split(",")]
    # scores[variant][run][qid] = 지표 dict
    scores: dict = defaultdict(lambda: defaultdict(dict))
    for run in runs:
        for line in Path(args.results, f"retrieval_{args.cond}{args.tag}_run{run}.jsonl").read_text().splitlines():
            record = json.loads(line)
            if record["id"] not in questions:
                continue
            for variant, sources in record["variants"].items():
                scores[variant][run][record["id"]] = score_question(questions[record["id"]], sources, file_of)

    ids = sorted(questions)
    metrics = ["strict10", "any10", "strict5", "doc10", "mrr", "ndcg"]

    def mean(variant, run, metric, subset):
        return sum(float(scores[variant][run][i][metric]) for i in subset) / len(subset)

    summary = {"cond": args.cond, "n": len(ids), "runs": runs, "overall": {}, "by_type": {}, "by_overlap": {}, "tests": {}}
    for variant in sorted(scores):
        summary["overall"][variant] = {
            m: {"mean": sum(mean(variant, r, m, ids) for r in runs) / len(runs), "per_run": [mean(variant, r, m, ids) for r in runs]}
            for m in metrics
        }
        summary["by_type"][variant] = {}
        for qtype in TYPES:
            subset = [i for i in ids if questions[i]["type"] == qtype]
            if subset:
                summary["by_type"][variant][qtype] = {
                    "n": len(subset),
                    "strict10": sum(mean(variant, r, "strict10", subset) for r in runs) / len(runs),
                }
        summary["by_overlap"][variant] = {}
        for label, keep in (("낮음(<0.25)", lambda v: v < 0.25), ("높음(>=0.25)", lambda v: v >= 0.25)):
            subset = [i for i in ids if keep(questions[i].get("overlap", 0.0))]
            if subset:
                summary["by_overlap"][variant][label] = {
                    "n": len(subset),
                    "strict10": sum(mean(variant, r, "strict10", subset) for r in runs) / len(runs),
                }
    # 판정: A(팀 최종) 대 B(Dense). 회차별 McNemar와, 회차 평균 점수의 부트스트랩 CI.
    if "A" in scores and "B" in scores:
        per_run = []
        for run in runs:
            b = sum(1 for i in ids if scores["A"][run][i]["strict10"] and not scores["B"][run][i]["strict10"])
            c = sum(1 for i in ids if scores["B"][run][i]["strict10"] and not scores["A"][run][i]["strict10"])
            per_run.append({"run": run, "A만 적중": b, "B만 적중": c, "p": mcnemar_exact(b, c)})
        a_avg = [sum(float(scores["A"][r][i]["strict10"]) for r in runs) / len(runs) for i in ids]
        b_avg = [sum(float(scores["B"][r][i]["strict10"]) for r in runs) / len(runs) for i in ids]
        low, high = bootstrap_diff(a_avg, b_avg)
        summary["tests"]["A_vs_B_strict10"] = {"mcnemar": per_run, "A-B 차이 95% CI": [low, high]}
    out = Path(args.results, f"retrieval_{args.cond}{args.tag}_summary.json")
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=1))
    print(json.dumps(summary["tests"], ensure_ascii=False, indent=1))


def _self_check() -> None:
    quote = "가" * 30 + "나" * 30
    assert evidence_in("앞 " + "가 " * 30 + "나" * 5, quote)  # 절반 이상 연속 구간이 있으면 적중
    assert not evidence_in("가" * 10, quote)
    question = {"evidence": [{"doc_id": "1", "quote": quote}, {"doc_id": "2", "quote": "다" * 40}]}
    sources = [{"resource_id": "f1", "snippet": quote}, {"resource_id": "f2", "snippet": "무관"}]
    result = score_question(question, sources, {"1": "f1", "2": "f2"})
    assert result["any10"] and not result["strict10"] and result["doc10"] and result["mrr"] == 1.0
    assert abs(mcnemar_exact(7, 0) - 0.015625) < 1e-9 and mcnemar_exact(0, 0) == 1.0


if __name__ == "__main__":
    _self_check()
    main()
