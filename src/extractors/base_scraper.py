from __future__ import annotations

import logging
import random
import time
from abc import ABC, abstractmethod
from typing import Any

from curl_cffi import requests
from curl_cffi.requests import AsyncSession, Response
from bs4 import BeautifulSoup


class BaseScraper(ABC):
    def __init__(
        self,
        timeout: int = 20,
        max_retries: int = 3,
        backoff_factor: float = 1.0,
        user_agents: list[str] | None = None,
    ) -> None:
        _ = (max_retries, backoff_factor, user_agents)
        self.logger = logging.getLogger(self.__class__.__name__)
        self.timeout = timeout
        self.session = requests.Session(impersonate="chrome")

    def _throttle(self) -> None:
        time.sleep(random.uniform(1.0, 3.0))

    def get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
    ) -> Response | None:
        self._throttle()
        try:
            response = self.session.get(
                url,
                params=params,
                timeout=self.timeout,
            )
            response.raise_for_status()
            self.logger.info("GET request succeeded: %s [%s]", url, response.status_code)
            return response
        except Exception as exc:
            self.logger.error("Network error for %s: %s", url, exc)
        return None

    async def get_async(self, url: str) -> Response | None:
        try:
            async with AsyncSession(impersonate="chrome110") as session:
                response = await session.get(url, timeout=self.timeout)
                response.raise_for_status()
                self.logger.info("GET request succeeded: %s [%s]", url, response.status_code)
                return response
        except Exception as exc:
            self.logger.error("Network error for %s: %s", url, exc)
        return None

    def get_soup(
        self,
        url: str,
        params: dict[str, Any] | None = None,
    ) -> BeautifulSoup | None:
        response = self.get(url=url, params=params)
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
