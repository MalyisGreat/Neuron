from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class DandiPublicClient:
    API_BASE = "https://api.dandiarchive.org/api"
    USER_AGENT = "hh-family-inference/0.1"

    def _load_json(self, url: str) -> Any:
        request = Request(url, headers={"User-Agent": self.USER_AGENT})
        with urlopen(request) as response:
            return json.load(response)

    def list_assets(self, dandiset_id: str, version: str = "draft", *, page_size: int = 100) -> list[dict[str, Any]]:
        url = f"{self.API_BASE}/dandisets/{dandiset_id}/versions/{version}/assets/?{urlencode({'page_size': page_size})}"
        items: list[dict[str, Any]] = []
        while url:
            payload = self._load_json(url)
            results = payload.get("results", []) if isinstance(payload, dict) else []
            items.extend(item for item in results if isinstance(item, dict))
            url = payload.get("next") if isinstance(payload, dict) else None
        return items

    def download_url(self, asset_id: str) -> str:
        return f"{self.API_BASE}/assets/{asset_id}/download/"

    def api_url(self, asset_id: str) -> str:
        return f"{self.API_BASE}/assets/{asset_id}/"

    def find_nwb_asset(
        self,
        dandiset_id: str,
        version: str = "draft",
        *,
        path: str | None = None,
        max_size_bytes: int | None = None,
    ) -> dict[str, Any]:
        assets = self.list_assets(dandiset_id, version)
        candidates = []
        for asset in assets:
            asset_path = str(asset.get("path", ""))
            if not asset_path.endswith(".nwb"):
                continue
            if path is not None and asset_path != path:
                continue
            size = int(asset.get("size", 0) or 0)
            if max_size_bytes is not None and size > max_size_bytes:
                continue
            candidates.append(asset)
        if not candidates:
            raise ValueError("DANDI returned no matching NWB assets for the requested selection.")
        if path is not None:
            return candidates[0]
        return min(candidates, key=lambda item: (int(item.get("size", 0) or 0), str(item.get("path", ""))))

    def build_download_manifest(
        self,
        dandiset_id: str,
        version: str = "draft",
        *,
        path: str | None = None,
        max_size_bytes: int | None = None,
    ) -> dict[str, Any]:
        asset = self.find_nwb_asset(dandiset_id, version, path=path, max_size_bytes=max_size_bytes)
        asset_id = str(asset["asset_id"])
        return {
            "source": "dandi",
            "dandiset_id": dandiset_id,
            "version": version,
            "asset_id": asset_id,
            "path": asset.get("path", ""),
            "size": int(asset.get("size", 0) or 0),
            "api_url": self.api_url(asset_id),
            "download_url": self.download_url(asset_id),
        }

    def download_asset(
        self,
        asset_id: str,
        output_path: str | Path,
        *,
        expected_size: int | None = None,
    ) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists() and expected_size is not None and output_path.stat().st_size == expected_size:
            return output_path
        request = Request(self.download_url(asset_id), headers={"User-Agent": self.USER_AGENT})
        with urlopen(request) as response, output_path.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
        return output_path
