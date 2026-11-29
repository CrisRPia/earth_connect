"""Authenticated pack operations through the R2 upload worker."""

import time
import urllib.error
import urllib.request
from pathlib import Path


class R2PackClient:
    def __init__(self, *, for_earth: bool) -> None:
        self.for_earth = for_earth

    def exists(self, upload_url: str, token: str, key: str) -> bool:
        req = self._request(upload_url, token, key, "HEAD")
        try:
            with urllib.request.urlopen(req, timeout=20 if self.for_earth else 15) as response:
                return response.status == 200 and (
                    not self.for_earth or int(response.headers.get("Content-Length", "0")) > 1024
                )
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return False
            raise

    def upload(self, upload_url: str, token: str, key: str, path: Path) -> None:
        data = path.read_bytes()
        attempts, timeout, statuses = (5, 300, range(200, 202)) if self.for_earth else (4, 180, range(200, 300))
        for attempt in range(attempts):
            try:
                req = self._request(upload_url, token, key, "PUT", data)
                with urllib.request.urlopen(req, timeout=timeout) as response:
                    if response.status in statuses:
                        return
                    if self.for_earth:
                        raise RuntimeError(f"Upload failed HTTP {response.status}")
                    raise OSError(f"Upload HTTP {response.status}")
            except Exception as error:
                if attempt == attempts - 1:
                    raise
                if self.for_earth:
                    print(f"  [upload retry {attempt + 1}] {key}: {error}", flush=True)
                time.sleep(2.0 * (attempt + 1))

    def _request(
        self, upload_url: str, token: str, key: str, method: str, data: bytes | None = None
    ) -> urllib.request.Request:
        headers = {"Authorization": f"Bearer {token}", "User-Agent": "EarthConnect-ECV3-Packer/1.0"}
        if not self.for_earth:
            key = key.lstrip("/")
        if data is not None:
            headers["Content-Type"] = "application/octet-stream"
            if not self.for_earth:
                headers["Content-Length"] = str(len(data))
        return urllib.request.Request(f"{upload_url.rstrip('/')}/{key}", method=method, headers=headers, data=data)


EARTH_R2 = R2PackClient(for_earth=True)
PLANET_R2 = R2PackClient(for_earth=False)
