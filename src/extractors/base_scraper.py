from __future__ import annotations

import logging
import random
import time
from abc import ABC, abstractmethod
from typing import Any

import cloudscraper
import requests
from bs4 import BeautifulSoup
from requests import Response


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
        self.session = cloudscraper.create_scraper(
            browser={
                "browser": "chrome",
                "platform": "darwin",
                "desktop": True,
            }
        )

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
