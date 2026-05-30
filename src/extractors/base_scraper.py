from __future__ import annotations

import asyncio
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

    async def get_async(
        self,
        url: str,
        headers: dict[str, str] | None = None,
    ) -> Response | None:
        max_retries = 3
        last_error: str | None = None

        for attempt in range(max_retries):
            try:
                async with AsyncSession(impersonate="chrome110") as session:
                    response = await session.get(url, headers=headers, timeout=30)

                if 200 <= response.status_code < 300:
                    self.logger.info("GET request succeeded: %s [%s]", url, response.status_code)
                    return response

                last_error = f"HTTP status {response.status_code}"
                self.logger.warning("Attempt %s failed for %s. Retrying...", attempt + 1, url)
                await asyncio.sleep(3 ** attempt)
            except Exception as exc:
                last_error = str(exc)
                self.logger.warning("Attempt %s failed for %s. Retrying...", attempt + 1, url)
                await asyncio.sleep(3 ** attempt)

        self.logger.error(
            "Network error for %s after %s attempts: %s",
            url,
            max_retries,
            last_error,
        )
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
