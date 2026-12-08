"""사후 진단(사전 등록 지표 아님): K1 Hybrid 검색에서 근거 청크가 후보 몇 위에 있는지 센다.
질문의 근거가 여러 개면 가장 낮은 순위를, 검색어가 여러 개면 근거마다 가장 높은 순위를 쓴다.
사용: SPARSE_TOKENIZER=kiwi python -m evaluation.diagnose_ranks
"""
import asyncio, json
from uuid import UUID, uuid4

from evaluation.retrieval_eval import CORPUS, ROOT, single_pass_provider, team_final_settings
from evaluation.score_retrieval import evidence_in


async def main():
    from app.container import build_container
    from app.schemas.chat import ChatCommand
    provider = single_pass_provider(build_container(team_final_settings("meetbowl-eval-pdf-kiwi", 20000)))
    owner = json.loads((CORPUS / "owners.json").read_text())["user1"]
    file_of = dict(line.split("\t")[:2] for line in (CORPUS / "uploads_P.tsv").read_text().splitlines())
    load = lambda name: {r["id"]: r for r in map(json.loads, (ROOT / name).read_text().splitlines())}
    questions = {i: q for i, q in load("eval_set_v2.jsonl").items() if q["type"] != "unanswerable"}
    records = load("results/retrieval_P_K1_run1.jsonl")
    sem = asyncio.Semaphore(4)
    ranks = {}

    async def one(qid, q):
        async with sem:
            command = ChatCommand(request_id=uuid4(), correlation_id=uuid4(), user_id=UUID(owner), question=q["question"])
            best = [None] * len(q["evidence"])
            for query in records[qid]["expanded"]:
                vector = await provider._embedding_provider.embed(query)
                sources = await provider._retriever.search(vector=vector, query=query, command=command, limit=200)
                for k, e in enumerate(q["evidence"]):
                    hit = next((n for n, s in enumerate(sources, 1) if str(s.resource_id) == file_of[str(e["doc_id"])] and evidence_in(s.snippet, e["quote"])), None)
                    if hit and (best[k] is None or hit < best[k]):
                        best[k] = hit
            ranks[qid] = None if None in best else max(best)

    await asyncio.gather(*(one(i, q) for i, q in questions.items()))
    (ROOT / "results" / "diagnose_ranks_K1.json").write_text(json.dumps(dict(sorted(ranks.items()))))


asyncio.run(main())
