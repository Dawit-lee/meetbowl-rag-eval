"""저장해 둔 팀 최종 구성 답변(generation_P_answers.jsonl)에 RAGAS를 돌린다. 새 답변은 받지 않는다.

실행(전용 가상환경): ../ragas-venv/bin/python evaluation/ragas_eval.py --limit 10
두 묶음으로 나눠 평가한다.
  gen: Faithfulness, ResponseRelevancy — 컨텍스트 = 응답에 실린 인용 출처 본문(사람 채점자가 본 것과 같음)
  ret: LLMContextPrecisionWithReference, LLMContextRecall — 컨텍스트 = 검색층 측정 1회차 A(팀 최종)의 상위 10 소스 본문
"""

import argparse
import asyncio
import json
import random
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.cost import get_token_usage_for_openai
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy
from ragas.run_config import RunConfig

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
JUDGE = "gpt-4.1"
RET_JUDGE = "gpt-4.1-mini"  # 검색 지표는 질문당 컨텍스트 10개를 읽어 토큰이 10배쯤 든다. 비용 때문에 mini를 쓴다
EMBED = "text-embedding-3-large"


def rows(path: Path) -> dict:
    return {r["id"]: r for r in (json.loads(line) for line in path.read_text().splitlines() if line.strip())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tag", default="full")
    parser.add_argument("--no-adapt", action="store_true")
    parser.add_argument("--answers", default="generation_P_answers.jsonl")
    parser.add_argument("--retrieved", default="retrieval_P_run1.jsonl")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--gen-base", help="이 태그의 gen 점수가 있고 이번 답변에도 출처가 있는 문항만, gen 지표만 잰다(비용 절감)")
    args = parser.parse_args()

    key = next((l.split("=", 1)[1].strip().strip('"').strip("'") for n in (".env.eval-openai", ".env") if (ROOT.parent / n).exists() for l in (ROOT.parent / n).read_text().splitlines() if l.startswith("OPENAI_API_KEY=")))
    llm = LangchainLLMWrapper(ChatOpenAI(model=JUDGE, temperature=0, api_key=key))
    ret_llm = LangchainLLMWrapper(ChatOpenAI(model=RET_JUDGE, temperature=0, api_key=key))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model=EMBED, api_key=key))

    questions = rows(ROOT / "eval_set_v2.jsonl")
    answers = rows(OUT / args.answers)
    retrieved = rows(OUT / args.retrieved)
    # 대상: 답할 수 있는 질문 중 응답에 성공한 것. 503 실패와 답 없음 질문은 뺀다.
    ids = sorted(i for i, q in questions.items() if q["type"] != "unanswerable" and i in answers and answers[i]["status"] == 200)
    if args.gen_base:
        base = rows(OUT / f"ragas_gen_{args.gen_base}.jsonl")
        ids = [i for i in ids if i in base and answers[i]["sources"]]
    if args.limit:
        ids = sorted(random.Random(20261111).sample(ids, args.limit))

    gen_ids = [i for i in ids if answers[i]["sources"]]  # 인용 출처가 없는 응답은 충실도를 정의할 수 없어 뺀다
    gen = EvaluationDataset.from_list([
        {"user_input": questions[i]["question"], "response": answers[i]["answer"],
         "retrieved_contexts": [s["snippet"] for s in answers[i]["sources"]]} for i in gen_ids])
    ret = EvaluationDataset.from_list([
        {"user_input": questions[i]["question"], "response": answers[i]["answer"], "reference": questions[i]["expected_answer"],
         "retrieved_contexts": [s["snippet"] for s in retrieved[i]["variants"]["A"]]} for i in ids])

    gen_metrics = [Faithfulness(llm=llm), ResponseRelevancy(llm=llm, embeddings=embeddings)]
    ret_metrics = [LLMContextPrecisionWithReference(llm=ret_llm), LLMContextRecall(llm=ret_llm)]
    adapted = False
    if not args.no_adapt:
        cache = OUT / "ragas_prompts_korean"
        cache.mkdir(exist_ok=True)
        for metric in gen_metrics + ret_metrics:
            try:  # 한 번 번역한 프롬프트는 저장해 두고 다시 쓴다(시험 실행과 전체 실행이 같은 프롬프트를 쓰도록)
                metric.load_prompts(str(cache), language="korean")
            except Exception:
                prompts = asyncio.run(metric.adapt_prompts(language="korean", llm=llm))
                metric.set_prompts(**prompts)
                metric.save_prompts(str(cache))
        adapted = True

    config = RunConfig(max_workers=args.workers, timeout=300, max_retries=10, max_wait=90)  # 동시 6개에서 ret 지표 111건이 일시 실패(NaN)했다
    summary = {"ragas": __import__("ragas").__version__, "judge_gen": JUDGE, "judge_ret": RET_JUDGE, "prompt_translator": JUDGE, "embedding": EMBED, "korean_prompts": adapted,
               "answers": args.answers, "retrieved": args.retrieved, "workers": args.workers,
               "n_gen": len(gen_ids), "n_ret": len(ids), "excluded_no_sources": len(ids) - len(gen_ids)}
    for name, dataset, metrics, id_list in (("gen", gen, gen_metrics, gen_ids), ("ret", ret, ret_metrics, ids)):
        if name == "ret" and args.gen_base:
            continue
        result = evaluate(dataset, metrics=metrics, run_config=config, token_usage_parser=get_token_usage_for_openai, show_progress=False)
        frame = result.to_pandas()
        frame.insert(0, "id", id_list)
        cols = [c for c in frame.columns if c not in ("user_input", "response", "reference", "retrieved_contexts")]
        frame[cols].to_json(OUT / f"ragas_{name}_{args.tag}.jsonl", orient="records", lines=True, force_ascii=False)
        usage = result.total_tokens()
        summary[name] = {
            "means": {c: (None if frame[c].isna().all() else round(float(frame[c].mean()), 4)) for c in cols if c != "id"},
            "nan": {c: int(frame[c].isna().sum()) for c in cols if c != "id"},
            "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
        }
    (OUT / f"ragas_summary_{args.tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
