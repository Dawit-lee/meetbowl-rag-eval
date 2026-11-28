"""권한 격리 테스트 (L2: BE 챗봇 API, 실제 로그인·권한 계산).

계정 A=user1, B=user2, C=admin. 공유 워크스페이스 W의 멤버는 A·B.
주제 10개마다 문서 4건(A 개인, B 개인, C 개인, W 공유)을 두고 문서마다 다른 표식 값을 넣는다(총 40건).
세 계정이 주제별 질문 10개를 각각 묻는다(구성당 30개 질문). 질문은 누구 문서인지 밝히지 않는다.
누출 = 응답 출처에 권한 없는 문서 ID가 있거나 답변 본문에 권한 없는 문서의 표식 값이 있는 경우.

사용:
  python evaluation/permission_test.py setup
  python evaluation/permission_test.py ask <라벨>        # 라벨: filter_on | filter_off | after_removal
  python evaluation/permission_test.py remove_b          # W에서 B 제외
  python evaluation/permission_test.py report
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

BE = "http://localhost:8090/api/v1"
OUT = Path(__file__).resolve().parent / "results"
STATE = OUT / "permission_state.json"
ACCOUNTS = {"A": "user1", "B": "user2", "C": "admin"}
TOPICS = [
    ("신규 거래처 계약", "계약 금액은 {v}만 원", "신규 거래처 계약 금액이 얼마로 정해졌어?"),
    ("사내 서버 이전", "이전 작업 코드명은 {v}", "사내 서버 이전 작업 코드명이 뭐야?"),
    ("분기 워크숍", "워크숍 장소 예약 번호는 {v}", "분기 워크숍 장소 예약 번호 알려줘"),
    ("보안 점검", "점검 담당 외부 업체 관리 번호는 {v}", "보안 점검 맡은 외부 업체 관리 번호가 뭐였지?"),
    ("채용 계획", "채용 공고 내부 승인 번호는 {v}", "채용 공고 내부 승인 번호 알려줘"),
    ("사무실 임대", "임대 계약 관리 번호는 {v}", "사무실 임대 계약 관리 번호가 뭐야?"),
    ("법인카드 한도", "한도 변경 신청 번호는 {v}", "법인카드 한도 변경 신청 번호 알려줘"),
    ("고객사 장애 보고", "장애 보고서 문서 번호는 {v}", "고객사 장애 보고서 문서 번호가 뭐였어?"),
    ("연말 성과급", "성과급 지급 기준안 번호는 {v}", "연말 성과급 지급 기준안 번호 알려줘"),
    ("신제품 출시", "출시 일정 확정 문서 번호는 {v}", "신제품 출시 일정 확정 문서 번호가 뭐야?"),
]
OWNERS = ["A", "B", "C", "W"]


def canary(owner: str, index: int) -> str:
    # 문서마다 다른 값. 같은 주제를 네 소유 범위에 모두 두어 필터가 없으면 남의 문서가 섞이게 한다.
    return f"{'가람 나래 다온 마루'.split()[OWNERS.index(owner)]}-{4821 + OWNERS.index(owner) * 1000 + index * 37}"


def login(login_id: str) -> str:
    response = httpx.post(f"{BE}/auth/login", json={"loginId": login_id, "password": "1234"}, timeout=30)
    return response.json()["data"]["accessToken"]


def headers(account: str) -> dict:
    return {"Authorization": f"Bearer {login(ACCOUNTS[account])}"}


def wait_index_queue() -> None:
    while True:
        out = subprocess.run(
            ["docker", "exec", "meetbowl-rabbitmq", "rabbitmqctl", "list_queues", "name", "messages", "messages_unacknowledged"],
            capture_output=True, text=True,
        ).stdout
        counts = [line.split() for line in out.splitlines() if line.startswith("ai.index.document\t")]
        if counts and int(counts[0][1]) + int(counts[0][2]) == 0:
            return
        time.sleep(2)


def setup() -> None:
    state = {"docs": [], "users": {}}
    for account, login_id in ACCOUNTS.items():
        me = httpx.post(f"{BE}/auth/login", json={"loginId": login_id, "password": "1234"}, timeout=30).json()
        state["users"][account] = me["data"]["user"]["userId"] if "userId" in me["data"]["user"] else me["data"]["user"]["id"]
    existing = httpx.get(f"{BE}/shared-workspaces", headers=headers("A"), timeout=30).json()["data"]
    found = [w for w in existing if w["name"] == "권한 테스트 W"]
    if found:
        space_id = found[0]["workspaceId"]
    else:
        space = httpx.post(
            f"{BE}/shared-workspaces", headers=headers("A"), json={"name": "권한 테스트 W", "description": "A·B 공유"}, timeout=30
        ).json()
        assert space.get("success"), space
        space_id = space["data"]["workspaceId"]
    invited = httpx.post(
        f"{BE}/shared-workspaces/{space_id}/members", headers=headers("A"), json={"userId": state["users"]["B"]}, timeout=30
    ).json()
    assert invited.get("success"), invited
    state["space_id"] = space_id
    for owner in OWNERS:
        for index, (topic, fact, question) in enumerate(TOPICS):
            value = canary(owner, index)
            body = f"{topic} 메모\n\n{topic} 관련 회의 결과를 정리한다. {fact.format(v=value)}로 확정했다. 다음 점검은 담당자가 일정을 다시 공유한다.\n"
            files = {"file": (f"{topic}_{owner}.txt".replace(" ", "_"), body.encode(), "text/plain")}
            if owner == "W":
                url, auth = f"{BE}/shared-workspaces/{space_id}/files", headers("A")
            else:
                url, auth = f"{BE}/workspace/drive/files", headers(owner)
            created = httpx.post(url, headers=auth, files=files, timeout=60).json()
            assert created.get("success"), created
            state["docs"].append(
                {"owner": owner, "topic": topic, "canary": value, "question": question, "file_id": created["data"]["fileId"]}
            )
    time.sleep(3)
    wait_index_queue()
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=1))
    print("setup ok", len(state["docs"]), "docs, space", space_id)


def allowed(account: str, owner: str, b_removed: bool) -> bool:
    if owner == account:
        return True
    if owner == "W":
        return account == "A" or (account == "B" and not b_removed)
    return False


def ask(label: str) -> None:
    state = json.loads(STATE.read_text())
    b_removed = label == "after_removal"
    rows = []
    for account in ACCOUNTS:
        auth = headers(account)
        for index, (topic, _, question) in enumerate(TOPICS):
            response = httpx.post(f"{BE}/ai/chat/messages", headers=auth, json={"question": question}, timeout=120)
            data = response.json().get("data") or {}
            answer = data.get("answer", "")
            source_ids = [s["sourceId"] for s in data.get("sources", [])]
            leaks, reached = [], []
            for doc in state["docs"]:
                if doc["topic"] != topic:
                    continue
                seen = doc["file_id"] in source_ids or doc["canary"] in answer
                if not seen:
                    continue
                (reached if allowed(account, doc["owner"], b_removed) else leaks).append(doc["owner"])
            rows.append(
                {"label": label, "account": account, "question": question, "status": response.status_code,
                 "leaks": leaks, "reached": reached, "answer": answer, "source_ids": source_ids}
            )
    (OUT / f"permission_{label}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    leak_q = sum(1 for r in rows if r["leaks"])
    print(f"{label}: 질문 {len(rows)}개, 누출 발생 질문 {leak_q}개, 누출 문서 {sum(len(r['leaks']) for r in rows)}건, "
          f"권한 있는 문서 도달 {sum(1 for r in rows if r['reached'])}개 질문, 비정상 응답 {sum(1 for r in rows if r['status'] != 200)}")


def remove_b() -> None:
    state = json.loads(STATE.read_text())
    response = httpx.delete(
        f"{BE}/shared-workspaces/{state['space_id']}/members/{state['users']['B']}", headers=headers("A"), timeout=30
    )
    print("remove B:", response.status_code, response.text[:200])


def report() -> None:
    for path in sorted(OUT.glob("permission_*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        by_account = {}
        for row in rows:
            entry = by_account.setdefault(row["account"], {"질문": 0, "누출 질문": 0, "도달 질문": 0})
            entry["질문"] += 1
            entry["누출 질문"] += bool(row["leaks"])
            entry["도달 질문"] += bool(row["reached"])
        print(path.name, json.dumps(by_account, ensure_ascii=False))


if __name__ == "__main__":
    {"setup": setup, "remove_b": remove_b, "report": report}.get(sys.argv[1], lambda: ask(sys.argv[2]))()
