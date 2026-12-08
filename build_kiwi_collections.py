"""PDF 평가 컬렉션(meetbowl-eval-pdf)을 복사해 Kiwi 변형 컬렉션 두 개를 만든다. 원본은 건드리지 않는다.

  K1 meetbowl-eval-pdf-kiwi   : 본문·dense 그대로, sparse만 Kiwi 형태소 토큰
  K2 meetbowl-eval-pdf-kiwisp : 본문 띄어쓰기를 Kiwi로 복원 → dense 재임베딩(제목+본문, 앱과 같은 형식) + Kiwi sparse

청크 경계는 원본 그대로다(띄어쓰기는 청크 단위로 복원). 실행: python -m evaluation.build_kiwi_collections [--only K1|K2]
"""

import argparse
import json
import time
from pathlib import Path

import httpx
from kiwipiepy import Kiwi

from app.rag.sparse import SparseEncoder
from evaluation.retrieval_eval import eval_env

QDRANT = "http://localhost:6333"
SOURCE = "meetbowl-eval-pdf"
TARGETS = {"K1": "meetbowl-eval-pdf-kiwi", "K2": "meetbowl-eval-pdf-kiwisp"}
EMBED_MODEL, EMBED_DIM, EMBED_BATCH = "text-embedding-3-large", 1536, 64
OUT = Path(__file__).resolve().parent / "results"


def scroll_all(client: httpx.Client) -> list[dict]:
    points, offset = [], None
    while True:
        body = {"limit": 256, "with_payload": True, "with_vector": True}
        if offset is not None:
            body["offset"] = offset
        result = client.post(f"{QDRANT}/collections/{SOURCE}/points/scroll", json=body).raise_for_status().json()["result"]
        points += result["points"]
        offset = result.get("next_page_offset")
        if offset is None:
            return points


def recreate(client: httpx.Client, name: str) -> None:
    source = client.get(f"{QDRANT}/collections/{SOURCE}").raise_for_status().json()["result"]
    client.delete(f"{QDRANT}/collections/{name}")
    params = source["config"]["params"]
    client.put(f"{QDRANT}/collections/{name}", json={"vectors": params["vectors"], "sparse_vectors": params["sparse_vectors"]}).raise_for_status()
    for field, schema in source["payload_schema"].items():
        client.put(f"{QDRANT}/collections/{name}/index", params={"wait": "true"}, json={"field_name": field, "field_schema": schema["data_type"]}).raise_for_status()


def embed(client: httpx.Client, key: str, texts: list[str]) -> list[list[float]]:
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH):
        for attempt in range(6):
            response = client.post(
                "https://api.openai.com/v1/embeddings",
                headers={"Authorization": f"Bearer {key}"},
                json={"input": texts[start:start + EMBED_BATCH], "model": EMBED_MODEL, "dimensions": EMBED_DIM, "encoding_format": "float"},
                timeout=120,
            )
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            response.raise_for_status()
            vectors += [row["embedding"] for row in sorted(response.json()["data"], key=lambda r: r["index"])]
            break
        else:
            raise SystemExit(f"임베딩 실패: batch {start}")
    return vectors


def upsert(client: httpx.Client, name: str, points: list[dict]) -> None:
    for start in range(0, len(points), 128):
        client.put(f"{QDRANT}/collections/{name}/points", params={"wait": "true"}, json={"points": points[start:start + 128]}, timeout=120).raise_for_status()
    count = client.post(f"{QDRANT}/collections/{name}/points/count", json={"exact": True}).raise_for_status().json()["result"]["count"]
    assert count == len(points), (name, count, len(points))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=list(TARGETS))
    args = parser.parse_args()
    started, kiwi, encoder = time.time(), Kiwi(), SparseEncoder("kiwi")
    meta = {"source": SOURCE, "embedding": f"{EMBED_MODEL}/{EMBED_DIM}"}
    with httpx.Client(timeout=60) as client:
        source = scroll_all(client)
        meta["points"] = len(source)
        for variant in [args.only] if args.only else list(TARGETS):
            name = TARGETS[variant]
            points = []
            if variant == "K1":
                for p in source:
                    points.append({"id": p["id"], "payload": p["payload"],
                                   "vector": {"dense": p["vector"]["dense"], "sparse": encoder.encode(str(p["payload"].get("content", "")))}})
            else:
                spaced = [kiwi.space(str(p["payload"].get("content", ""))) for p in source]
                dense = embed(client, eval_env()["OPENAI_API_KEY"], [f"{p['payload'].get('title', '')}\n\n{text}" for p, text in zip(source, spaced)])
                for p, text, vector in zip(source, spaced, dense):
                    points.append({"id": p["id"], "payload": {**p["payload"], "content": text},
                                   "vector": {"dense": vector, "sparse": encoder.encode(text)}})
                meta["K2_chars_before"] = sum(len(str(p["payload"].get("content", ""))) for p in source)
                meta["K2_chars_after"] = sum(len(t) for t in spaced)
            recreate(client, name)
            upsert(client, name, points)
            meta[variant] = name
            print(variant, name, len(points), f"{time.time() - started:.0f}s", flush=True)
    meta["seconds"] = round(time.time() - started)
    (OUT / "kiwi_collections.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
