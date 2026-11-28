"""ragas_ret_full.jsonl에서 계산에 실패한(NaN) 문항만 동시 실행 수를 낮춰 다시 계산해 채운다."""
import json, math, warnings
from pathlib import Path
warnings.filterwarnings("ignore", category=DeprecationWarning)
from langchain_openai import ChatOpenAI
from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import LLMContextPrecisionWithReference, LLMContextRecall
from ragas.run_config import RunConfig
from ragas_eval import OUT, RET_JUDGE, ROOT, rows

key = next((l.split("=", 1)[1].strip().strip('"').strip("'") for n in (".env.eval-openai", ".env") if (ROOT.parent / n).exists() for l in (ROOT.parent / n).read_text().splitlines() if l.startswith("OPENAI_API_KEY=")))
llm = LangchainLLMWrapper(ChatOpenAI(model=RET_JUDGE, temperature=0, api_key=key))
path = OUT / "ragas_ret_full.jsonl"
scores = rows(path)
questions, answers, retrieved = rows(ROOT / "eval_set_v2.jsonl"), rows(OUT / "generation_P_answers.jsonl"), rows(OUT / "retrieval_P_run1.jsonl")
bad = lambda v: v is None or (isinstance(v, float) and math.isnan(v))
names = {"llm_context_precision_with_reference": LLMContextPrecisionWithReference, "context_recall": LLMContextRecall}
for name, cls in names.items():
    ids = [i for i, r in scores.items() if bad(r[name])]
    if not ids:
        continue
    metric = cls(llm=llm)
    metric.load_prompts(str(OUT / "ragas_prompts_korean"), language="korean")
    data = EvaluationDataset.from_list([
        {"user_input": questions[i]["question"], "response": answers[i]["answer"], "reference": questions[i]["expected_answer"],
         "retrieved_contexts": [s["snippet"] for s in retrieved[i]["variants"]["A"]]} for i in ids])
    frame = evaluate(data, metrics=[metric], run_config=RunConfig(max_workers=2, timeout=300, max_retries=10, max_wait=90), show_progress=False, raise_exceptions=False).to_pandas()
    for i, value in zip(ids, frame[name]):
        scores[i][name] = None if bad(value) else float(value)
    print(name, "재시도", len(ids), "여전히 실패", sum(bad(scores[i][name]) for i in ids))
path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in scores.values()))
