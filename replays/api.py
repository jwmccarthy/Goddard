import hashlib
import json
import time
from pathlib import Path
from threading import Lock, local
from typing import Any, Callable, Iterator
from urllib.parse import parse_qs, urlparse
from uuid import UUID

import requests
from dotenv import load_dotenv
from tenacity import retry, retry_if_exception_type, stop_after_attempt

from replays.utils import write_json

load_dotenv()


API_URL = "https://ballchasing.com/api"
API_RETRIES = 5
REQUEST_INTERVAL = 0.5
REQUEST_TIMEOUT = 30
RETRY_STATUSES = (429, 500, 502, 503, 504)

retry_transient = retry(
    retry=retry_if_exception_type((requests.ConnectionError, requests.Timeout)),
    stop=stop_after_attempt(API_RETRIES),
    reraise=True
)


def _retry_delay(response: requests.Response, attempt: int) -> float:
    retry_after = response.headers.get("Retry-After")

    if retry_after:
        return float(retry_after)

    return float(2**attempt)


def _send_with_backoff(
    send: Callable[[], requests.Response]
) -> requests.Response:
    for attempt in range(API_RETRIES):
        response = send()

        if response.status_code not in RETRY_STATUSES:
            break

        time.sleep(_retry_delay(response, attempt))

    return response


class BallchasingClient:

    def __init__(
        self,
        token:     str,
        directory: Path,
        refresh:   bool
    ) -> None:
        self.headers = {"Authorization": token}
        self.session = requests.Session()
        self.session.headers.update(self.headers)

        self.cache = directory
        self.cache.mkdir(parents=True, exist_ok=True)
        self.refresh = refresh

        self._download_lock = Lock()
        self._next_download_at = time.monotonic()
        self._download_sessions = local()

    @retry_transient
    def get_json(self, url: str, **params: Any) -> dict[str, Any]:
        if url != API_URL and not url.startswith(f"{API_URL}/"):
            raise ValueError(
                "refusing to send Ballchasing credentials to another endpoint"
            )

        key = json.dumps([url, params], sort_keys=True)
        path = self.cache / (hashlib.sha256(key.encode()).hexdigest() + ".json")

        if path.exists() and not self.refresh:
            return json.loads(path.read_text())

        time.sleep(REQUEST_INTERVAL)
        params = {key.replace("_", "-"): value for key, value in params.items()}

        response = _send_with_backoff(
            lambda: self.session.get(url, params=params, timeout=REQUEST_TIMEOUT)
        )

        response.raise_for_status()
        result = response.json()
        write_json(path, result)

        return result

    def entries(self, resource: str, **params: Any) -> Iterator[dict[str, Any]]:
        page = self.get_json(f"{API_URL}/{resource}", **params)

        while True:
            yield from page["list"]
            url = page.get("next")

            if not url:
                return

            query = parse_qs(urlparse(url).query)
            missing = {
                key: value for key, value in params.items()
                if key.replace("_", "-") not in query
            }
            page = self.get_json(url, **missing)

    def _download_session(self) -> requests.Session:
        session = getattr(self._download_sessions, "session", None)

        if session is None:
            session = requests.Session()
            session.headers.update(self.headers)
            self._download_sessions.session = session

        return session

    def _fetch_file(self, replay_id: str) -> requests.Response:
        with self._download_lock:
            now = time.monotonic()
            download_at = max(now, self._next_download_at)
            self._next_download_at = download_at + REQUEST_INTERVAL

        time.sleep(max(0.0, download_at - now))

        return self._download_session().get(
            f"{API_URL}/replays/{replay_id}/file",
            timeout=REQUEST_TIMEOUT
        )

    @retry_transient
    def download_replay(self, replay_id: str, output_dir: Path) -> bool:
        replay_id = str(UUID(replay_id))
        response = _send_with_backoff(lambda: self._fetch_file(replay_id))

        if response.status_code == 404:
            return False

        response.raise_for_status()

        path = output_dir / f"{replay_id}.replay"

        temporary = path.with_suffix(".replay.part")
        temporary.write_bytes(response.content)
        temporary.replace(path)

        return True
