"""Minimal standard-library client for TypeSafe's Jev HTTP API (POST /v1/systemone)."""

import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .rubric import QUESTIONS
from .validation import validate_response

DEFAULT_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
RETRYABLE = {429, 500, 502, 503, 504}


class JudgeError(RuntimeError):
    """The judge could not produce a valid evaluation. Never treat this as a pass."""


class JevClient:
    def __init__(self, api_key=None, model=None, endpoint=None, timeout=30.0, retries=2):
        self.api_key = api_key or os.environ.get("TYPESAFE_API_KEY", "")
        if not self.api_key or self.api_key == "replace-me":
            raise ValueError("Set TYPESAFE_API_KEY to run live evaluations")
        self.model = model or os.environ.get("JEV_MODEL", "jev-latest")
        self.endpoint = endpoint or os.environ.get("JEV_ENDPOINT", DEFAULT_ENDPOINT)
        self.timeout = timeout
        self.retries = retries

    def _post(self, payload: dict) -> dict:
        req = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        with urlopen(req, timeout=self.timeout) as resp:
            return json.load(resp)

    def evaluate(self, state: dict, questions: dict = QUESTIONS) -> dict:
        """Send one state with every rubric question; return a validated response.

        Jev answers the independent questions in parallel within this one request.
        Auth and other 4xx errors are not retried. Server bodies are never echoed,
        because they can contain the submitted trace.
        """
        payload = {"model": self.model, "state": state, "questions": questions}
        for attempt in range(self.retries + 1):
            try:
                return validate_response(self._post(payload))
            except HTTPError as exc:
                if exc.code not in RETRYABLE or attempt == self.retries:
                    raise JudgeError(f"Jev request failed (HTTP {exc.code})") from None
            except (URLError, TimeoutError):
                if attempt == self.retries:
                    raise JudgeError("Jev request failed: network error or timeout") from None
            except (ValueError, TypeError, KeyError):
                raise JudgeError("Jev returned an invalid response; nothing recorded") from None
            time.sleep(min(2**attempt, 4))
        raise JudgeError("Jev retries exhausted")
