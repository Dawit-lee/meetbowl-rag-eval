"""사후 진단(사전 등록 지표 아님): 근거 청크가 어디서 빠지는지 단계별로 센다.
1) 후보 30개(청크) 안에 근거 청크가 있는가  2) 리랭커가 문서별로 합친 상위 10 소스 본문에 남는가.
사용: python -m evaluation.diagnose_candidates --cond P
"""
import argparse, asyncio, json
from pathlib import Path
from uuid import UUID, uuid4

from evaluation.retrieval_eval import COND, CORPUS, ROOT, make_variant_retriever, single_pass_provider, team_final_settings
from evaluation.score_retrieval import evidence_in


async def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--cond", required=True); args = parser.parse_args()
    from app.container import build_container
    from app.schemas.chat import ChatCommand
    cond = COND[args.cond]
    provider = single_pass_provider(build_container(team_final_settings(cond["collection"])))
    owner = json.loads((CORPUS / "owners.json").read_text())[cond["login"]]
    file_of = dict(line.split("\t")[:2] for line in (CORPUS / f"uploads_{args.cond}.tsv").read_text().splitlines())
    questions = {q["id"]: q for q in map(json.loads, (ROOT / "eval_set_v2.jsonl").read_text().splitlines()) if q["type"] not in ("unanswerable", "multi_doc")}
    records = {r["id"]: r for r in map(json.loads, (ROOT / "results" / f"retrieval_{args.cond}_run1.jsonl").read_text().splitlines())}
    retrievers = {"A": provider._retriever, "B": make_variant_retriever(provider._retriever, "dense")}
    sem = asyncio.Semaphore(6)
    counts = {v: {"후보30에 근거 청크 있음": 0, "상위10 본문에 근거 남음": 0, "정답 문서가 상위10": 0} for v in retrievers}

    async def one(qid, q):
        async with sem:
            command = ChatCommand(request_id=uuid4(), correlation_id=uuid4(), user_id=UUID(owner), question=q["question"])
            evidence = q["evidence"][0]; gold = file_of[str(evidence["doc_id"])]
            for name, retriever in retrievers.items():
                in_pool = False
                for query in records[qid]["expanded"]:
                    vector = await provider._embedding_provider.embed(query)
                    for source in await retriever.search(vector=vector, query=query, command=command, limit=provider._candidate_pool):
                        if str(source.resource_id) == gold and evidence_in(source.snippet, evidence["quote"]):
                            in_pool = True
                final = records[qid]["variants"][name]
                counts[name]["후보30에 근거 청크 있음"] += in_pool
                counts[name]["정답 문서가 상위10"] += any(s["resource_id"] == gold for s in final)
                counts[name]["상위10 본문에 근거 남음"] += any(s["resource_id"] == gold and evidence_in(s["snippet"], evidence["quote"]) for s in final)

    await asyncio.gather(*(one(i, q) for i, q in questions.items()))
    out = {"cond": args.cond, "n(단일 근거 질문)": len(questions), "counts": counts}
    (ROOT / "results" / f"diagnose_{args.cond}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False))

asyncio.run(main())
