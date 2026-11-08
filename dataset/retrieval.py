"""BM25 retrieval over DPR passages, following the ReGrad retrieval protocol."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class BM25Retriever:
    def __init__(self, endpoint, index):
        self.endpoint, self.index = endpoint.rstrip("/"), index

    def request(self, method, path, payload=None, *, ndjson=False):
        body = payload.encode() if ndjson else json.dumps(payload).encode() if payload is not None else None
        request = Request(self.endpoint + path, data=body, method=method,
                          headers={"Content-Type": "application/x-ndjson" if ndjson else "application/json"})
        with urlopen(request, timeout=180) as response:
            return json.load(response)

    def search(self, question, top_k):
        if not isinstance(question, str) or not question.strip() or top_k < 1:
            raise ValueError("Retrieval requires a nonempty question and positive top_k")
        result = self.request("POST", f"/{self.index}/_search?search_type=dfs_query_then_fetch", {
            "size": top_k, "query": {"multi_match": {"query": question,
            "fields": ["title", "txt"], "type": "best_fields", "tie_breaker": 0.5}},
            "sort": [{"_score": "desc"}, {"passage_id": "asc"}]})
        return [{"id": item["_id"], "score": item["_score"], **item["_source"]}
                for item in result["hits"]["hits"]]

    def count(self):
        return self.request("GET", f"/{self.index}/_count")["count"]

    def build(self, archive, manifest_path, *, expected_count=21015324):
        manifest_path = Path(manifest_path)
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest["index"] != self.index or self.count() != manifest["documents"] or manifest["documents"] != expected_count:
                raise ValueError("Existing index differs from its complete-corpus manifest")
            return manifest
        try:
            self.request("GET", f"/{self.index}")
        except HTTPError as error:
            if error.code != 404:
                raise
            self.request("PUT", f"/{self.index}", {"settings": {
                "number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1"},
                "mappings": {"properties": {"title": {"type": "text", "analyzer": "english"},
                    "txt": {"type": "text", "analyzer": "english"},
                    "passage_id": {"type": "keyword"}}}})
        # Stable IDs allow interrupted indexing to resume by idempotent upserts.
        started, count, batch = time.time(), 0, []
        def flush():
            if not batch:
                return
            response = self.request("POST", "/_bulk", "\n".join(batch) + "\n", ndjson=True)
            if response.get("errors"):
                failures = [v for item in response["items"] for v in item.values() if v.get("error")]
                raise RuntimeError(f"Indexing failed: {failures[:3]}")
            batch.clear()
        for document in dpr_passages(archive):
            batch.extend([json.dumps({"index": {"_index": self.index, "_id": document["passage_id"]}}),
                          json.dumps(document)])
            count += 1
            if len(batch) >= 2000:
                flush()
            if count % 100000 == 0:
                print(json.dumps({"event": "indexing", "documents": count,
                                  "elapsed_seconds": round(time.time()-started)}), flush=True)
        flush()
        self.request("PUT", f"/{self.index}/_settings", {"index": {"refresh_interval": "1s"}})
        self.request("POST", f"/{self.index}/_refresh")
        actual = self.count()
        if actual != expected_count or count != expected_count:
            raise ValueError(f"Incomplete corpus: read={count}, indexed={actual}, expected={expected_count}")
        sha = hashlib.sha256()
        with open(archive, "rb") as stream:
            for block in iter(lambda: stream.read(1024*1024), b""):
                sha.update(block)
        manifest = {"index": self.index, "documents": actual, "archive_sha256": sha.hexdigest(),
                    "retriever": "Elasticsearch BM25; English analyzer; title/txt best_fields; tie_breaker=0.5; dfs_query_then_fetch",
                    "elapsed_seconds": time.time()-started, "corpus": "DPR Wikipedia 100-word passages",
                    "reference_repository": "https://github.com/oneal2000/ReGrad",
                    "reference_commit": "e6b8384ea8b357c5ff6c7f11d8a90edfb75913b2"}
        manifest_path.write_text(json.dumps(manifest, indent=2))
        return manifest


def dpr_passages(archive):
    """Stream the original TSV without creating an uncompressed corpus copy."""
    with gzip.open(archive, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        if next(reader) != ["id", "text", "title"]:
            raise ValueError("Unexpected DPR TSV header")
        for position, row in enumerate(reader, 1):
            if len(row) != 3 or not row[0] or not row[1]:
                raise ValueError(f"Malformed DPR passage at row {position}")
            yield {"passage_id": row[0], "txt": row[1], "title": row[2]}
