from __future__ import annotations

import logging
import random
import time
from abc import ABC, abstractmethod
from typing import Any

import requests
from bs4 import BeautifulSoup
from requests import Response
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


DEFAULT_USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_6) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 15_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/127.0.0.0 Safari/537.36",
]


class BaseScraper(ABC):
    def __init__(
        self,
        timeout: int = 20,
        max_retries: int = 3,
        backoff_factor: float = 1.0,
        user_agents: list[str] | None = None,
    ) -> None:
        self.logger = logging.getLogger(self.__class__.__name__)
        self.timeout = timeout
        self.user_agents = user_agents or DEFAULT_USER_AGENTS
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": random.choice(self.user_agents),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
                "Accept-Encoding": "gzip, deflate, br",
                "Connection": "keep-alive",
                "Upgrade-Insecure-Requests": "1",
                "Sec-Fetch-Dest": "document",
                "Sec-Fetch-Mode": "navigate",
                "Sec-Fetch-Site": "none",
                "Sec-Fetch-User": "?1",
                "Cache-Control": "max-age=0",
                "Pragma": "no-cache",
            }
        )
        self._setup_retry_strategy(max_retries=max_retries, backoff_factor=backoff_factor)

    def _setup_retry_strategy(self, max_retries: int, backoff_factor: float) -> None:
        retry_strategy = Retry(
            total=max_retries,
            connect=max_retries,
            read=max_retries,
            status=max_retries,
            backoff_factor=backoff_factor,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset(["GET"]),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def _build_headers(self, extra_headers: dict[str, str] | None = None) -> dict[str, str]:
        headers = dict(self.session.headers)
        headers.update(
            {
                "User-Agent": random.choice(self.user_agents),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
                "Cache-Control": "no-cache",
                "Pragma": "no-cache",
                "Connection": "keep-alive",
                "Upgrade-Insecure-Requests": "1",
                "Sec-Fetch-Dest": "document",
                "Sec-Fetch-Mode": "navigate",
                "Sec-Fetch-Site": "none",
                "Sec-Fetch-User": "?1",
            }
        )
        if extra_headers:
            headers.update(extra_headers)
        return headers

    def _throttle(self) -> None:
        time.sleep(random.uniform(1.0, 3.0))

    def get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Response | None:
        self._throttle()
        request_headers = self._build_headers(extra_headers=headers)
        try:
            response = self.session.get(
                url,
                params=params,
                headers=request_headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
            self.logger.info("GET request succeeded: %s [%s]", url, response.status_code)
            return response
        except requests.exceptions.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else "unknown"
            self.logger.error("HTTP error for %s [status=%s]: %s", url, status_code, exc)
        except requests.exceptions.Timeout as exc:
            self.logger.error("Timeout for %s: %s", url, exc)
        except requests.exceptions.RequestException as exc:
            self.logger.error("Request exception for %s: %s", url, exc)
        return None

    def get_soup(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> BeautifulSoup | None:
        response = self.get(url=url, params=params, headers=headers)
        if response is None:
            return None
        try:
            return BeautifulSoup(response.text, "html.parser")
        except Exception as exc:
            self.logger.error("Unable to parse HTML response from %s: %s", url, exc)
            return None

    def close(self) -> None:
        self.session.close()

    @abstractmethod
    def parse(self, response: Response) -> Any:
        pass