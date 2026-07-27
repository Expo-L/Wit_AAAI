"""本地 OpenAI 兼容 embeddings 服务（给 Mem0 用）。

设计约束：跑在 Fairness_and_LLM conda 环境（已有 torch+sentence-transformers），
只用 stdlib 起 HTTP 服务，不向该环境安装任何包。

用法: E:/Anaconda_envs/envs/Fairness_and_LLM/python.exe scripts/embed_server.py [port]
端点: POST /v1/embeddings  {"input": "text" | ["texts"...], "model": "..."}
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from sentence_transformers import SentenceTransformer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if not self.path.endswith("/embeddings"):
            self.send_error(404)
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        texts = body["input"]
        if isinstance(texts, str):
            texts = [texts]
        vecs = MODEL.encode(texts, normalize_embeddings=True).tolist()
        resp = {
            "object": "list",
            "data": [{"object": "embedding", "index": i, "embedding": v}
                     for i, v in enumerate(vecs)],
            "model": body.get("model", "all-MiniLM-L6-v2"),
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
        }
        out = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"embed server ready on 127.0.0.1:{PORT} (dim={MODEL.get_sentence_embedding_dimension()})")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
