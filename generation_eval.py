"""L2 끝단 생성 평가: BE 챗봇 API로 실제 답변을 받고(ask), OpenAI로 판정하고(judge), 집계한다(report).

사용: python -m evaluation.generation_eval ask | judge | judge_batch | report | sample
judge_batch는 judge와 같은 프롬프트·모델을 OpenAI Batch API(반값, 최대 24시간)로 보낸다. 끊겨도 다시 실행하면 같은 배치를 이어서 기다린다.
EVAL_BASE=_M1이면 그 실행에서 응답에 성공한 답할 수 있는 질문만 대상으로 한다(비용 절감).
EVAL_ANSWERABLE=1이면 답 없음 질문을 뺀다.
"""

import asyncio
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import httpx

from evaluation.score_retrieval import evidence_in

ROOT = Path(__file__).resolve().parent
TAG = os.environ.get("EVAL_TAG", "")  # 예: _M1 → generation_P_M1_*.jsonl (기준선 결과를 덮어쓰지 않게)
BASE = os.environ.get("EVAL_BASE")
OUT = ROOT / "results"
BE = "http://localhost:8090/api/v1"
CORPUS = Path(__file__).resolve().parents[2] / "corpus"  # 원래 폴더 구조: <루트>/ai/evaluation, <루트>/corpus
JUDGE_MODEL = "gpt-4.1"
JUDGE_PROMPT = """너는 RAG 챗봇 답변을 채점하는 평가자다. 아래 정보만 보고 JSON으로만 답하라.

[질문]
{question}

[기대 답변]
{expected}

[반드시 담겨야 할 핵심 사실]
{key_facts}

[챗봇이 받은 출처 본문]
{sources}

[챗봇 답변]
{answer}

채점 기준:
- refused: 답변이 "자료에서 찾을 수 없다"는 취지로 답을 거부했으면 true, 아니면 false.
- correctness: 2 = 핵심 사실을 모두 맞게 담음, 1 = 일부만 맞거나 일부가 틀림, 0 = 틀렸거나 답하지 않음. 기대 답변이 "문서에서 찾을 수 없음"이면 거부했을 때 2, 지어내서 답했으면 0.
- claims_total: 답변에 들어 있는 사실 주장의 수(거부 답변이면 0).
- claims_supported: 그 주장 중 [챗봇이 받은 출처 본문]만으로 뒷받침되는 것의 수.
- relevance: 2 = 질문에 직접 답함, 1 = 관련은 있으나 초점이 어긋남, 0 = 무관.
- reason: 한 문장 근거.

출력 형식: {{"refused": bool, "correctness": 0|1|2, "claims_total": int, "claims_supported": int, "relevance": 0|1|2, "reason": "..."}}"""


def load_questions() -> list[dict]:
    questions = [json.loads(line) for line in (ROOT / "eval_set_v2.jsonl").read_text().splitlines() if line.strip()]
    if BASE:
        base = read_jsonl(OUT / f"generation_P{BASE}_answers.jsonl")
        questions = [q for q in questions if q["type"] != "unanswerable" and base[q["id"]]["status"] == 200]
    if os.environ.get("EVAL_ANSWERABLE"):
        questions = [q for q in questions if q["type"] != "unanswerable"]
    return questions


def read_jsonl(path: Path) -> dict:
    if not path.exists():
        return {}
    return {r["id"]: r for r in (json.loads(line) for line in path.read_text().splitlines() if line.strip())}


async def ask() -> None:
    path = OUT / f"generation_P{TAG}_answers.jsonl"
    done = read_jsonl(path)
    semaphore = asyncio.Semaphore(1)  # 첫 실행(동시 3)에서 절반이 503이라 1로 낮추고 재시도를 넣었다
    async with httpx.AsyncClient(timeout=180) as client:
        login = await client.post(f"{BE}/auth/login", json={"loginId": "user1", "password": "1234"})
        auth = {"Authorization": f"Bearer {login.json()['data']['accessToken']}"}

        async def one(question: dict) -> dict:
            async with semaphore:
                loop = asyncio.get_event_loop()
                started = loop.time()
                attempts = 0
                while True:
                    attempts += 1
                    response = await client.post(f"{BE}/ai/chat/messages", headers=auth, json={"question": question["question"]})
                    if response.status_code == 401:  # 액세스 토큰 만료: 다시 로그인하고 같은 질문을 다시 보낸다
                        relogin = await client.post(f"{BE}/auth/login", json={"loginId": "user1", "password": "1234"})
                        auth["Authorization"] = f"Bearer {relogin.json()['data']['accessToken']}"
                        attempts -= 1
                        continue
                    if response.status_code == 200 or attempts >= 5:
                        break
                    await asyncio.sleep(20)
                data = (response.json().get("data") or {}) if response.status_code == 200 else {}
                return {
                    "id": question["id"], "status": response.status_code, "attempts": attempts, "seconds": round(loop.time() - started, 2),
                    "answer": data.get("answer", ""), "model": data.get("model"),
                    "sources": [{"sourceId": s["sourceId"], "title": s["title"], "snippet": s["snippet"]} for s in data.get("sources", [])],
                    "error": None if response.status_code == 200 else response.text[:300],
                }

        with path.open("a") as handle:
            for coroutine in asyncio.as_completed([one(q) for q in load_questions() if q["id"] not in done]):
                handle.write(json.dumps(await coroutine, ensure_ascii=False) + "\n")
                handle.flush()
    rows = read_jsonl(path)
    print("answers", len(rows), "비정상", sum(1 for r in rows.values() if r["status"] != 200))


def judge_body(question: dict, answer: dict) -> dict:
    prompt = JUDGE_PROMPT.format(
        question=question["question"], expected=question["expected_answer"],
        key_facts="; ".join(question.get("key_facts") or []) or "(없음)",
        sources="\n\n".join(f"[{i + 1}] {s['title']}\n{s['snippet']}" for i, s in enumerate(answer["sources"])) or "(출처 없음)",
        answer=answer["answer"] or "(빈 답변)",
    )
    return {"model": JUDGE_MODEL, "temperature": 0, "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": prompt}]}


def judge_batch() -> None:
    from evaluation.retrieval_eval import eval_env

    answers = read_jsonl(OUT / f"generation_P{TAG}_answers.jsonl")
    path = OUT / f"generation_P{TAG}_judge.jsonl"
    state = OUT / f"generation_P{TAG}_batch_id.txt"
    done = read_jsonl(path)
    client = httpx.Client(base_url="https://api.openai.com/v1", timeout=300, transport=httpx.HTTPTransport(retries=5),
                          headers={"Authorization": f"Bearer {eval_env()['OPENAI_API_KEY']}"})
    if not state.exists():
        pending = [q for q in load_questions() if q["id"] not in done and answers.get(q["id"], {}).get("status") == 200]
        lines = "\n".join(json.dumps({"custom_id": q["id"], "method": "POST", "url": "/v1/chat/completions", "body": judge_body(q, answers[q["id"]])}, ensure_ascii=False) for q in pending)
        upload = client.post("/files", data={"purpose": "batch"}, files={"file": ("judge.jsonl", lines.encode())}).raise_for_status().json()
        batch = client.post("/batches", json={"input_file_id": upload["id"], "endpoint": "/v1/chat/completions", "completion_window": "24h"}).raise_for_status().json()
        state.write_text(batch["id"])
        print("배치 제출", len(pending), batch["id"], flush=True)
    while True:
        try:
            batch = client.get(f"/batches/{state.read_text()}").raise_for_status().json()
        except httpx.HTTPError as error:
            print("상태 조회 실패, 재시도", type(error).__name__, flush=True)
            batch = {"status": "unknown"}
        if batch["status"] in ("completed", "failed", "expired", "cancelled"):
            break
        time.sleep(60)
    print(batch["status"], batch["request_counts"], batch.get("errors"), batch.get("usage"), flush=True)
    if batch.get("output_file_id"):
        rows = [json.loads(line) for line in client.get(f"/files/{batch['output_file_id']}/content").raise_for_status().text.splitlines()]
        with path.open("a") as handle:
            for row in rows:
                if row["response"]["status_code"] == 200:
                    content = row["response"]["body"]["choices"][0]["message"]["content"]
                    handle.write(json.dumps({"id": row["custom_id"], **json.loads(content)}, ensure_ascii=False) + "\n")
    state.unlink()  # 빠진 문항이 있으면 다시 실행할 때 그 문항만 새 배치로 보낸다
    print("judged", len(read_jsonl(path)))
    if batch["status"] != "completed":
        sys.exit(1)


async def judge() -> None:
    answers = read_jsonl(OUT / f"generation_P{TAG}_answers.jsonl")
    path = OUT / f"generation_P{TAG}_judge.jsonl"
    done = read_jsonl(path)
    from evaluation.retrieval_eval import eval_env

    key = eval_env()["OPENAI_API_KEY"]
    semaphore = asyncio.Semaphore(4)
    async with httpx.AsyncClient(timeout=120) as client:

        async def one(question: dict) -> dict:
            body = judge_body(question, answers[question["id"]])
            async with semaphore:
                for attempt in range(4):
                    response = await client.post(
                        "https://api.openai.com/v1/chat/completions",
                        headers={"Authorization": f"Bearer {key}"},
                        json=body,
                    )
                    if response.status_code == 200:
                        return {"id": question["id"], **json.loads(response.json()["choices"][0]["message"]["content"])}
                    await asyncio.sleep(5 * (attempt + 1))
                return {"id": question["id"], "judge_error": response.text[:200]}

        with path.open("a") as handle:
            pending = [q for q in load_questions() if q["id"] not in done and answers.get(q["id"], {}).get("status") == 200]
            for coroutine in asyncio.as_completed([one(q) for q in pending]):
                handle.write(json.dumps(await coroutine, ensure_ascii=False) + "\n")
                handle.flush()
    print("judged", len(read_jsonl(path)))


def report() -> None:
    questions = {q["id"]: q for q in load_questions()}
    answers = read_jsonl(OUT / f"generation_P{TAG}_answers.jsonl")
    answers = {i: a for i, a in answers.items() if i in questions}
    judged = {i: j for i, j in read_jsonl(OUT / f"generation_P{TAG}_judge.jsonl").items() if i in questions and "judge_error" not in j}
    file_of = dict(line.split("\t")[:2] for line in (CORPUS / "uploads_P.tsv").read_text().splitlines())
    answerable = [i for i, q in questions.items() if q["type"] != "unanswerable" and i in judged]
    unanswerable = [i for i, q in questions.items() if q["type"] == "unanswerable" and i in judged]

    def citation(i: str) -> dict:
        sources = answers[i]["sources"]
        gold = [(file_of[str(e["doc_id"])], e["quote"]) for e in questions[i]["evidence"]]
        ids = [s["sourceId"] for s in sources]
        return {
            "doc": all(g in ids for g, _ in gold),
            "evidence": all(any(s["sourceId"] == g and evidence_in(s["snippet"], quote) for s in sources) for g, quote in gold),
            "precision": (sum(1 for x in ids if x in {g for g, _ in gold}) / len(ids)) if ids else None,
        }

    cites = {i: citation(i) for i in answerable}
    rate = lambda values: round(sum(values) / len(values), 4) if values else None
    answered = [i for i in answerable if not judged[i]["refused"]]
    with_claims = [i for i in answered if judged[i]["claims_total"] > 0]
    summary = {
        "답변 받은 질문": len(answers), "비정상 응답": sum(1 for a in answers.values() if a["status"] != 200),
        "판정된 질문": len(judged), "답할 수 있는 질문": len(answerable), "답 없음 질문": len(unanswerable),
        "응답 시간 중앙값(초)": sorted(a["seconds"] for a in answers.values())[len(answers) // 2],
        "정답 문서 인용률": rate([cites[i]["doc"] for i in answerable]),
        "근거 인용률": rate([cites[i]["evidence"] for i in answerable]),
        "출처 정밀도(출처 있는 질문 평균)": rate([c["precision"] for c in cites.values() if c["precision"] is not None]),
        "정확도 2점 비율": rate([judged[i]["correctness"] == 2 for i in answerable]),
        "정확도 1점 비율": rate([judged[i]["correctness"] == 1 for i in answerable]),
        "정확도 0점 비율": rate([judged[i]["correctness"] == 0 for i in answerable]),
        "답할 수 있는데 거부한 비율": rate([judged[i]["refused"] for i in answerable]),
        "충실도(주장 가중)": round(sum(judged[i]["claims_supported"] for i in with_claims) / sum(judged[i]["claims_total"] for i in with_claims), 4),
        "충실도(질문 평균)": rate([min(1, judged[i]["claims_supported"] / judged[i]["claims_total"]) for i in with_claims]),
        "답변 관련성 2점 비율(답한 질문)": rate([judged[i]["relevance"] == 2 for i in answered]),
        "답 없음 질문 거부율": rate([judged[i]["refused"] for i in unanswerable]),
        "유형별 정확도 2점 비율": {t: rate([judged[i]["correctness"] == 2 for i in answerable if questions[i]["type"] == t]) for t in ["acronym", "named_entity", "numeric", "semantic", "multi_doc"]},
        "근거가 출처에 있을 때 정확도 2점": rate([judged[i]["correctness"] == 2 for i in answerable if cites[i]["evidence"]]),
        "근거가 출처에 없을 때 정확도 2점": rate([judged[i]["correctness"] == 2 for i in answerable if not cites[i]["evidence"]]),
        "근거가 출처에 있는 질문 수": sum(1 for i in answerable if cites[i]["evidence"]),
    }
    (OUT / f"generation_P{TAG}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def sample() -> None:
    questions = {q["id"]: q for q in load_questions()}
    answers = read_jsonl(OUT / f"generation_P{TAG}_answers.jsonl")
    judged = read_jsonl(OUT / f"generation_P{TAG}_judge.jsonl")
    pool = sorted(i for i, q in questions.items() if q["type"] != "unanswerable" and i in judged and "judge_error" not in judged[i])
    picked = random.Random(20261110).sample(pool, 50)
    with open(Path(__file__).resolve().parent / f"results/Meetbowl_답변채점표{TAG}.csv", "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "질문", "기대 답변", "챗봇 답변", "챗봇이 받은 출처 본문", "내 채점: 정확도(0/1/2)", "내 채점: 출처에 있는 내용만 말했나(예/아니오)"])
        for i in picked:
            sources = "\n\n".join(f"[{n + 1}] {s['title']}\n{s['snippet']}" for n, s in enumerate(answers[i]["sources"]))
            writer.writerow([i, questions[i]["question"], questions[i]["expected_answer"], answers[i]["answer"], sources, "", ""])
    (OUT / "human_sample_ids.json").write_text(json.dumps(picked))
    print("sample", len(picked))


if __name__ == "__main__":
    command = sys.argv[1]
    if command in ("ask", "judge"):
        asyncio.run({"ask": ask, "judge": judge}[command]())
    else:
        {"judge_batch": judge_batch, "report": report, "sample": sample}[command]()
