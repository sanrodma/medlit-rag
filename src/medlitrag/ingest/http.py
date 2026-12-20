import hashlib
import json
import os
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen

from medlitrag import __version__


class FetchError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def safe_url(url: str) -> str:
    parts = urlsplit(url)
    safe_query = [
        (key, "[redacted]" if key.casefold() in {"api_key", "email", "tool_email"} else value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(safe_query), ""))


class CachedHTTPClient:
    def __init__(
        self,
        raw_root: Path,
        contact_email: str | None = None,
        refresh: bool = False,
        minimum_gaps: dict[str, float] | None = None,
        retries: int = 4,
        timeout_seconds: int = 30,
        opener=urlopen,
        sleep=time.sleep,
        clock=time.monotonic,
    ):
        self.raw_root = Path(raw_root)
        self.raw_root.mkdir(parents=True, exist_ok=True)
        self.contact_email = contact_email or os.getenv("MEDLIT_CONTACT_EMAIL", "")
        self.refresh = refresh
        self.minimum_gaps = minimum_gaps or {"eutils.ncbi.nlm.nih.gov": 0.5}
        self.retries = retries
        self.timeout_seconds = timeout_seconds
        self.opener = opener
        self.sleep = sleep
        self.clock = clock
        self.last_request: dict[str, float] = {}
        self.request_count = 0
        self.cache_hits = 0
        self.total_bytes = 0
        self.total_seconds = 0.0
        self.user_agent = (
            f"medlit-rag/{__version__} (portfolio demo; contact: {self.contact_email})"
            if self.contact_email
            else ""
        )
        self.log_path = self.raw_root / "fetch_log.jsonl"

    def fetch(
        self,
        url: str,
        relative_path: str | Path,
        expected_md5: str | None = None,
    ) -> bytes:
        if not self.user_agent:
            raise FetchError("Set MEDLIT_CONTACT_EMAIL before fetching source data.")

        destination = self.raw_root / relative_path
        metadata_path = destination.with_suffix(destination.suffix + ".cache.json")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not self.refresh and destination.is_file():
            contents = destination.read_bytes()
            cached_md5 = hashlib.md5(contents).hexdigest()
            cached_size = len(contents)
            if expected_md5 and cached_md5.casefold() != expected_md5.casefold():
                pass
            else:
                cached = {}
                if metadata_path.is_file():
                    cached = json.loads(metadata_path.read_text(encoding="utf-8"))
                if cached.get("url") == safe_url(url) and (
                    not cached.get("md5") or cached["md5"] == cached_md5
                ):
                    self._log(url, "cache", cached_size, 0.0, True)
                    return contents

        parts = urlsplit(url)
        gap = self.minimum_gaps.get(parts.hostname or "", self.minimum_gaps.get("default", 0.2))
        elapsed = self.clock() - self.last_request.get(parts.hostname or "", float("-inf"))
        if elapsed < gap:
            self.sleep(gap - elapsed)

        start = self.clock()
        request = Request(url, headers={"User-Agent": self.user_agent})
        response = None
        for attempt in range(self.retries + 1):
            try:
                response = self.opener(request, timeout=self.timeout_seconds)
                break
            except HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == self.retries:
                    self._log(url, str(exc.code), 0, self.clock() - start, False)
                    raise FetchError(
                        f"HTTP {exc.code} while fetching {safe_url(url)}",
                        status_code=exc.code,
                    ) from exc
                retry_after = self._retry_after(exc.headers.get("Retry-After"))
                self.sleep(retry_after if retry_after is not None else 2**attempt)
            except URLError as exc:
                if attempt == self.retries:
                    self._log(url, "network_error", 0, self.clock() - start, False)
                    raise FetchError(f"Network error while fetching {safe_url(url)}") from exc
                self.sleep(2**attempt)
            finally:
                self.last_request[parts.hostname or ""] = self.clock()

        if response is None:
            raise FetchError(f"No response received from {safe_url(url)}")
        with response:
            contents = response.read()
            status = getattr(response, "status", 200)
            response_headers = response.headers
        elapsed_seconds = self.clock() - start
        if status >= 400:
            self._log(url, str(status), len(contents), elapsed_seconds, False)
            raise FetchError(
                f"HTTP {status} while fetching {safe_url(url)}",
                status_code=status,
            )

        actual_md5 = hashlib.md5(contents).hexdigest()
        if expected_md5 and actual_md5.casefold() != expected_md5.casefold():
            self._log(url, "md5_mismatch", len(contents), elapsed_seconds, False)
            raise FetchError(f"MD5 mismatch for {safe_url(url)}")
        destination.write_bytes(contents)
        metadata = {
            "url": safe_url(url),
            "size": len(contents),
            "md5": actual_md5,
            "last_modified": response_headers.get("Last-Modified"),
        }
        metadata_path.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
        self._log(url, str(status), len(contents), elapsed_seconds, False)
        return contents

    @staticmethod
    def _retry_after(value: str | None) -> float | None:
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                moment = parsedate_to_datetime(value)
                return max(0.0, (moment - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError):
                return None

    def _log(self, url: str, status: str, size: int, elapsed: float, cache_hit: bool) -> None:
        self.request_count += 1
        self.cache_hits += int(cache_hit)
        self.total_bytes += size
        self.total_seconds += elapsed
        record = {
            "url": safe_url(url),
            "status": status,
            "bytes": size,
            "seconds": round(elapsed, 3),
            "cache": "hit" if cache_hit else "miss",
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def write_summary(self) -> dict:
        summary = {
            "event": "run_summary",
            "requests": self.request_count,
            "cache_hits": self.cache_hits,
            "bytes": self.total_bytes,
            "seconds": round(self.total_seconds, 3),
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(summary, sort_keys=True) + "\n")
        return summary
