"""L1 검색층 평가: 앱의 실제 객체(질의 확장기·임베딩·retriever·VectorScoreReranker)를 그대로 써서
리랭커가 LLM에 넘기는 상위 top_n 소스를 질문마다 기록한다. 앱 코드는 수정하지 않는다.

사용: python -m evaluation.retrieval_eval --cond P --run 1 [--questions path] [--variants A,B,C,D]
  cond P = PDF 그대로 색인(meetbowl-eval-pdf, 소유자 user1), T = 텍스트 색인(meetbowl-eval-txt, user2)
변형: A 팀 최종(Hybrid RRF) / B Dense 단독 / C A에서 질의 확장 끔 / D Sparse 단독
"""

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from uuid import UUID, uuid4

import httpx

ROOT = Path(__file__).resolve().parent
COND = {
    "P": {"collection": "meetbowl-eval-pdf", "login": "user1", "uploads": "uploads_P.tsv"},
    "T": {"collection": "meetbowl-eval-txt", "login": "user2", "uploads": "uploads_T.tsv"},
}
CORPUS = Path(__file__).resolve().parents[2] / "corpus"  # 원래 폴더 구조: <루트>/ai/evaluation, <루트>/corpus
SECRET_KEYS = ("GEMINI_API_KEY", "OPENAI_API_KEY")


def eval_env() -> dict:
    """평가용 키를 읽는다. `.env.eval-openai`(git 제외)가 있으면 그 파일의 OPENAI_API_KEY가 `.env`의 팀 키보다 우선한다."""
    env = {}
    for name in (".env", ".env.eval-openai"):
        path = ROOT.parent / name
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                if name == ".env" or key.strip() == "OPENAI_API_KEY":
                    env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def team_final_settings(collection: str, context_char_budget: int = 0):
    """팀 최종 코드의 기본값을 쓴다. 로컬 .env는 키만 읽고 나머지 설정(임계값 등)은 무시한다."""
    from app.core.config import Settings

    env = eval_env()
    for key in SECRET_KEYS:
        os.environ[key] = env[key]
    return Settings(
        _env_file=None,
        llm_provider="gemini",
        qdrant_url="http://localhost:6333",
        qdrant_collection=collection,
        chatbot_mode="single_pass",  # 검색층만 재므로 single-pass 경로의 객체를 꺼내 쓴다
        chat_context_char_budget=context_char_budget,  # 0 = 팀 최종 병합, 양수 = M1
    )


def single_pass_provider(container):
    provider = container.chat_workflow._provider
    return getattr(provider, "_single_pass", provider)


def make_variant_retriever(base, mode: str):
    """B/D용: 앱 retriever와 같은 필터·payload 변환을 쓰되 prefetch 한쪽만 질의한다."""
    from app.rag.access_filter import build_chat_access_filter

    class OneSided(type(base)):
        async def search(self, *, vector, query, command, source_types=None, limit=10):
            access_filter = build_chat_access_filter(command, source_types=source_types)
            if mode == "dense":
                body = {"query": vector, "using": "dense"}
            else:
                body = {"query": self._sparse_encoder.encode(query), "using": "sparse"}
            body.update({"filter": access_filter, "limit": limit, "with_payload": True})
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.post(
                    f"{self._qdrant_url}/collections/{self._qdrant_collection}/points/query",
                    json=body,
                )
                response.raise_for_status()
            result = response.json().get("result", {})
            points = result.get("points", result if isinstance(result, list) else [])
            for point in points:
                # ChatSource.score는 0~1만 허용한다. sparse 점수는 1을 넘을 수 있어 순위만 보존해 눌러 담는다.
                if mode == "sparse":
                    point["score"] = point["score"] / (1.0 + point["score"])
            return self._to_sources(points)

    variant = OneSided.__new__(OneSided)
    variant.__dict__.update(base.__dict__)
    return variant


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cond", choices=["P", "T"], required=True)
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--questions", default=str(ROOT / "eval_set_v2.jsonl"))
    parser.add_argument("--variants", default="A,B,C,D")
    parser.add_argument("--out", default=str(ROOT / "results"))
    parser.add_argument("--budget", type=int, default=0, help="M1: CHAT_CONTEXT_CHAR_BUDGET")
    parser.add_argument("--merge-max", type=int, default=0, help="M2: 문서당 병합 한도(기본 2,000)")
    parser.add_argument("--tag", default="", help="결과 파일 이름 접미사")
    parser.add_argument("--collection", default="", help="cond의 기본 컬렉션 대신 쓸 컬렉션(Kiwi 변형 등)")
    parser.add_argument("--expansions", default="", help="이전 결과 jsonl의 질의 확장을 재사용(짝 비교에서 확장 잡음 제거)")
    args = parser.parse_args()

    from app.container import build_container
    from app.rag.multi_query_search import search_queries_in_parallel
    from app.schemas.chat import ChatCommand

    cond = COND[args.cond]
    if args.merge_max:
        import app.rag.source_merge as source_merge

        source_merge._MAX_SNIPPET_CHARS = args.merge_max
    collection = args.collection or cond["collection"]
    settings = team_final_settings(collection, args.budget)
    reused = {}
    if args.expansions:
        reused = {r["id"]: r["expanded"] for r in (json.loads(l) for l in Path(args.expansions).read_text().splitlines() if l.strip())}
    provider = single_pass_provider(build_container(settings))
    retrievers = {
        "A": provider._retriever,
        "C": provider._retriever,
        "B": make_variant_retriever(provider._retriever, "dense"),
        "D": make_variant_retriever(provider._retriever, "sparse"),
    }
    owner = json.loads((CORPUS / "owners.json").read_text())[cond["login"]]
    questions = [json.loads(line) for line in Path(args.questions).read_text().splitlines() if line.strip()]
    variants = args.variants.split(",")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"retrieval_{args.cond}{args.tag}_run{args.run}"
    out_path = out_dir / f"{name}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.read_text().splitlines() if line.strip()}

    semaphore = asyncio.Semaphore(4)

    async def one(question: dict) -> dict:
        async with semaphore:
            command = ChatCommand(
                request_id=uuid4(), correlation_id=uuid4(), user_id=UUID(owner), question=question["question"]
            )
            started = time.perf_counter()
            # 질의 확장은 질문당 한 번만 하고 A/B/D가 같은 확장 결과를 쓴다(짝 비교를 공정하게).
            expanded = reused.get(question["id"]) or await provider._query_expander.search_queries(question["question"])
            record = {"id": question["id"], "expanded": expanded, "variants": {}}
            for name in variants:
                queries = [question["question"]] if name == "C" else expanded
                sources = await search_queries_in_parallel(
                    queries=queries,
                    command=command,
                    embedding_provider=provider._embedding_provider,
                    retriever=retrievers[name],
                    reranker=provider._reranker,
                    source_types=None,
                    candidate_pool=provider._candidate_pool,
                    top_n=provider._top_n,
                )
                record["variants"][name] = [
                    {"resource_id": str(s.resource_id), "score": s.score, "snippet": s.snippet} for s in sources
                ]
            record["seconds"] = round(time.perf_counter() - started, 2)
            return record

    pending = [q for q in questions if q["id"] not in done]
    with out_path.open("a") as handle:
        for coroutine in asyncio.as_completed([one(q) for q in pending]):
            record = await coroutine
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
    meta = {
        "cond": args.cond,
        "run": args.run,
        "collection": collection,
        "sparse_tokenizer": os.getenv("SPARSE_TOKENIZER", "regex"),
        "expansions": args.expansions or "live",
        "questions": len(questions),
        "candidate_pool": provider._candidate_pool,
        "top_n": provider._top_n,
        "score_threshold": settings.chat_score_threshold,
        "context_char_budget": settings.chat_context_char_budget,
        "merge_max": args.merge_max or 2000,
        "query_expansion": f"{settings.query_expansion_provider}/{settings.query_expansion_model}",
        "query_embedding": f"{settings.query_embedding_model}/{settings.query_embedding_dimensions}",
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out_dir / f"{name}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
