"""대조군 전용: 권한 필터를 빈 조건으로 바꾼 AI 서버를 띄운다. 앱 코드는 고치지 않고 실행 시점에만 바꾼다.

이 서버에서 누출이 잡혀야 권한 테스트가 "누출을 잡을 수 있는 테스트"라는 근거가 된다.
"""
import uvicorn

import app.rag.qdrant_chat as qdrant_chat


def _no_filter(command, *, source_types=None):
    must = []
    if source_types:
        must.append({"key": "sourceType", "match": {"any": list(source_types)}})
    return {"must": must}


qdrant_chat.build_chat_access_filter = _no_filter

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000)
