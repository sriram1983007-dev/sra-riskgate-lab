"""Results storage: a Hugging Face dataset (results/<round>.jsonl), or a local folder when no token is set."""
from __future__ import annotations

import io
import json
import os
import threading
from typing import List, Optional


class Store:
    def __init__(self, repo: str, token: Optional[str], local_dir: str = "arena_results"):
        self.repo, self.token, self.local = repo, token, local_dir
        self._lock = threading.Lock()
        self._api = None
        if token:
            from huggingface_hub import HfApi
            self._api = HfApi(token=token)
            self._api.create_repo(repo, repo_type="dataset", exist_ok=True, private=False)
        os.makedirs(local_dir, exist_ok=True)

    def _path(self, rid: str) -> str:
        return f"results/{rid}.jsonl"

    def rows(self, rid: str) -> List[dict]:
        text = ""
        if self._api:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.utils import EntryNotFoundError
            try:
                p = hf_hub_download(self.repo, self._path(rid), repo_type="dataset", token=self.token,
                                    force_download=True)
                text = open(p, encoding="utf-8").read()
            except EntryNotFoundError:
                text = ""
        else:
            p = os.path.join(self.local, self._path(rid))
            text = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
        return [json.loads(l) for l in text.splitlines() if l.strip()]

    def count(self, rid: str, name: str) -> int:
        return sum(1 for r in self.rows(rid) if r["name"].lower() == name.strip().lower())

    def append(self, rid: str, row: dict) -> None:
        with self._lock:
            rows = self.rows(rid) + [row]
            data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
            if self._api:
                self._api.upload_file(path_or_fileobj=io.BytesIO(data.encode()), path_in_repo=self._path(rid),
                                      repo_id=self.repo, repo_type="dataset",
                                      commit_message=f"Arena {rid}: {row['name']}")
            else:
                p = os.path.join(self.local, self._path(rid))
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "w", encoding="utf-8") as f:
                    f.write(data)

    def rounds(self) -> List[str]:
        if self._api:
            files = self._api.list_repo_files(self.repo, repo_type="dataset")
        else:
            d = os.path.join(self.local, "results")
            files = [f"results/{f}" for f in os.listdir(d)] if os.path.isdir(d) else []
        return sorted({f[8:-6] for f in files if f.startswith("results/") and f.endswith(".jsonl")}, reverse=True)
