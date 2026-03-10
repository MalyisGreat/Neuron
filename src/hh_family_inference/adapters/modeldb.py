from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class ModelDBClient:
    API_BASE = "https://modeldb.science/api/v1"
    MIRROR_BASE = "https://github.com/ModelDBRepository"
    USER_AGENT = "hh-family-inference/0.1"

    def _load_json(self, url: str) -> Any:
        request = Request(url, headers={"User-Agent": self.USER_AGENT})
        with urlopen(request) as response:
            return json.load(response)

    def search_models(self, **filters: Any) -> Any:
        query = {key: value for key, value in filters.items() if value not in (None, "", [])}
        url = f"{self.API_BASE}/models"
        if query:
            url = f"{url}?{urlencode(query, doseq=True)}"
        return self._load_json(url)

    def get_model(self, model_id: int | str) -> dict[str, Any]:
        payload = self._load_json(f"{self.API_BASE}/models/{model_id}")
        if isinstance(payload, dict):
            return payload
        return {"id": model_id, "payload": payload}

    def _result_items(self, payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            for key in ("data", "results", "items"):
                items = payload.get(key)
                if isinstance(items, list):
                    return [item for item in items if isinstance(item, dict)]
            if "id" in payload:
                return [payload]
        return []

    def search_neuron_models(self, query: str = "", page: int = 1) -> Any:
        return self.search_models(q=query, page=page, modeling_application="NEURON")

    def build_retrieval_manifest(self, query: str, limit: int = 5) -> dict[str, Any]:
        payload = self.search_neuron_models(query=query)
        items = self._result_items(payload)
        manifest = []
        for item in items[:limit]:
            model_id = item.get("id") or item.get("model_id")
            manifest.append(
                {
                    "model_id": model_id,
                    "name": item.get("name", ""),
                    "url": item.get("url", ""),
                    "github_mirror": self.model_mirror_url(model_id) if model_id is not None else "",
                    "api_url": f"{self.API_BASE}/models/{model_id}" if model_id is not None else "",
                }
            )
        payload = {"query": query, "limit": limit, "result_count": len(manifest), "results": manifest}
        if not manifest:
            payload["warning"] = "ModelDB returned no matching NEURON models for this query and filter combination."
        return payload

    def model_mirror_url(self, model_id: int | str) -> str:
        return f"{self.MIRROR_BASE}/{model_id}"
