"""Pluggable vision-LLM backends for the agent loop.

The pipeline only needs one capability from the model: given some text and one
or more images, return text (which we then parse as JSON). Everything else --
retries, transcript logging, JSON repair -- lives here so the agent code stays
about geometry rather than plumbing.

Backends
--------
``anthropic``
    Anthropic Messages API (``api.anthropic.com``, or another endpoint speaking
    the same format via ``PHYSDEC_LLM_BASE_URL``).
``openai``
    OpenAI ``/chat/completions`` with image_url content parts; ``gpt-*`` models
    always get this client.
``offline``
    A deterministic test double. It does **not** approximate what Claude does;
    it exists so the loop, renderer and I/O can be exercised without network
    access. Runs marked ``offline`` are not meaningful results.

Configuration is environment-first::

    ANTHROPIC_API_KEY=...              # Claude
    OPENAI_API_KEY=...                 # GPT models (the VLM judge)
    PHYSDEC_LLM_BACKEND=anthropic|openai|offline
    PHYSDEC_LLM_MODEL=claude-opus-5-5
    PHYSDEC_LLM_API_KEY=...            # optional: one key for every call, over the two above
    PHYSDEC_LLM_BASE_URL=...           # optional: another endpoint speaking the same API
    PHYSDEC_LLM_AUTH_STYLE=x-api-key|bearer
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"  # the paper's task model (evolve/config.py TASK_MODEL)
DEFAULT_OPENAI_MODEL = "gpt-4o"


# -- message construction --------------------------------------------------


@dataclass
class Image:
    """An image to attach to a prompt, carried as PNG bytes."""

    data: bytes
    media_type: str = "image/png"
    label: str = ""

    @classmethod
    def from_path(cls, path: str | Path, label: str = "") -> "Image":
        path = Path(path)
        suffix = path.suffix.lower()
        media = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                 ".gif": "image/gif", ".webp": "image/webp"}.get(suffix, "image/png")
        return cls(path.read_bytes(), media, label or path.name)

    @classmethod
    def from_array(cls, arr: np.ndarray, label: str = "") -> "Image":
        from PIL import Image as PILImage

        if arr.dtype != np.uint8:
            arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
        buf = io.BytesIO()
        PILImage.fromarray(arr).save(buf, format="PNG")
        return cls(buf.getvalue(), "image/png", label)

    @classmethod
    def from_pil(cls, img, label: str = "") -> "Image":
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return cls(buf.getvalue(), "image/png", label)

    def b64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")


@dataclass
class Turn:
    """One conversational turn: text plus any number of images."""

    role: str  # "user" | "assistant"
    text: str
    images: list[Image] = field(default_factory=list)


class LLMError(RuntimeError):
    pass


class TransportError(LLMError):
    """The request never got a model answer: API errors after retries, a
    rejected request, a timeout. Distinct from a model answering badly, because
    an evaluator must not score a 502 as a worse candidate."""


class ContentRefusal(TransportError):
    """The provider's content filter rejected the input. Unlike an outage this
    will not change on a retry, so a caller may record it and move on."""


_REFUSAL_MARKERS = ("content_policy", "ContentPolicyViolation", "content safety system")


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, turns: Sequence[Turn], max_tokens: int = 4096) -> str: ...


# -- transcript ------------------------------------------------------------


class Transcript:
    """Append-only JSONL log of every model call, for auditing a run."""

    def __init__(self, path: Path | None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("")

    def log(self, **record: Any) -> None:
        if not self.path:
            return
        record.setdefault("ts", time.time())
        with self.path.open("a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")


# -- HTTP backends ---------------------------------------------------------


class _HTTPBackend:
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        auth_style: str = "x-api-key",
        timeout: float = 300.0,
        # Four attempts back off for only ~8s in total, which is not enough for
        # an API briefly 502-ing under a batch of long reasoning requests.
        max_retries: int = 6,
        transcript: Transcript | None = None,
        extra_headers: dict[str, str] | None = None,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.auth_style = auth_style
        self.timeout = timeout
        self.max_retries = max_retries
        self.transcript = transcript
        self.extra_headers = extra_headers or {}
        self._calls = 0

    def _url(self, path: str) -> str:
        """Join ``path`` onto the base URL without duplicating a version segment.

        A base URL may already end in the version, so both ``https://host/api``
        and ``https://host/api/v1`` reach the same endpoint.
        """
        path = path.lstrip("/")
        head = path.split("/", 1)[0]
        if head.startswith("v") and self.base_url.endswith(f"/{head}"):
            path = path[len(head):].lstrip("/")
        return f"{self.base_url}/{path}"

    def _headers(self) -> dict[str, str]:
        h = {"content-type": "application/json", **self.extra_headers}
        if self.auth_style == "bearer":
            h["authorization"] = f"Bearer {self.api_key}"
        else:
            h["x-api-key"] = self.api_key
        return h

    def _post(self, url: str, payload: dict) -> dict:
        import httpx

        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, headers=self._headers(), json=payload)
                if resp.status_code in (429, 500, 502, 503, 504, 529):
                    raise LLMError(f"HTTP {resp.status_code}: {resp.text[:400]}")
                if resp.status_code < 400:
                    return resp.json()
            except Exception as exc:  # noqa: BLE001 - retry on anything transient
                last = exc
                if attempt == self.max_retries - 1:
                    break
                time.sleep(min(2**attempt, 20) + 0.25 * attempt)
                continue
            # Any other 4xx is the request itself being wrong -- an expired token,
            # an unsupported parameter -- and asking again cannot fix it.
            if any(m in resp.text for m in _REFUSAL_MARKERS):
                raise ContentRefusal(f"HTTP {resp.status_code}: {resp.text[:800]}")
            raise TransportError(f"HTTP {resp.status_code}: {resp.text[:800]}")
        raise TransportError(f"request to {url} failed after {self.max_retries} attempts: {last}")


class AnthropicClient(_HTTPBackend):
    """Anthropic Messages API (or another endpoint speaking the same format)."""

    name = "anthropic"

    # Reasoning models spend the output budget on thinking before they write
    # anything. Opus 5 put all 4096 tokens of a default budget into thinking on
    # an eleven-part airplane, hit stop_reason=max_tokens and returned a
    # response whose only content block was an empty thinking block. Once a
    # model is seen to think, every later call gets room for both.
    THINKING_MIN_TOKENS = 16000

    def __init__(self, model: str = DEFAULT_ANTHROPIC_MODEL,
                 base_url: str = "https://api.anthropic.com", **kw):
        kw.setdefault("extra_headers", {})
        kw["extra_headers"].setdefault("anthropic-version", "2023-06-01")
        super().__init__(model=model, base_url=base_url, **kw)
        self._thinks = False

    def complete(self, system: str, turns: Sequence[Turn], max_tokens: int = 4096) -> str:
        messages = []
        for turn in turns:
            content: list[dict] = []
            for img in turn.images:
                if img.label:
                    content.append({"type": "text", "text": f"[{img.label}]"})
                content.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": img.media_type,
                            "data": img.b64(),
                        },
                    }
                )
            if turn.text:
                content.append({"type": "text", "text": turn.text})
            messages.append({"role": turn.role, "content": content})

        def ask(budget: int) -> tuple[dict, str]:
            payload = {
                "model": self.model,
                "max_tokens": budget,
                "system": system,
                "messages": messages,
            }
            self._calls += 1
            d = self._post(self._url("/v1/messages"), payload)
            blocks = d.get("content", [])
            if any(b.get("type") == "thinking" for b in blocks):
                self._thinks = True
            return d, "".join(b.get("text", "") for b in blocks if b.get("type") == "text")

        started = time.time()
        budget = max(max_tokens, self.THINKING_MIN_TOKENS) if self._thinks else max_tokens
        data, text = ask(budget)
        if not text and data.get("stop_reason") == "max_tokens" and self._thinks:
            # first call from this client: it thought the whole budget away
            data, text = ask(max(budget, self.THINKING_MIN_TOKENS) * 2)
        if self.transcript:
            self.transcript.log(
                call=self._calls, backend=self.name, model=self.model,
                elapsed_s=round(time.time() - started, 2),
                usage=data.get("usage"), system=system,
                turns=[{"role": t.role, "text": t.text,
                        "images": [i.label or "<image>" for i in t.images]} for t in turns],
                response=text,
            )
        if not text:
            usage = data.get("usage", {}).get("output_tokens_details", {})
            raise LLMError(
                f"no text in response (stop_reason={data.get('stop_reason')}, "
                f"thinking_tokens={usage.get('thinking_tokens')}, budget={budget})"
            )
        return text


class OpenAICompatClient(_HTTPBackend):
    """OpenAI-compatible ``/chat/completions`` with image content parts."""

    name = "openai"

    # A reasoning model (one that takes max_completion_tokens) spends that budget on reasoning
    # before it writes anything, as an Anthropic model spends max_tokens on thinking; a default
    # 4096 can leave no answer. The budget is a cap, not a charge.
    REASONING_MIN_TOKENS = 16000

    def __init__(self, model: str = DEFAULT_OPENAI_MODEL,
                 base_url: str = "https://api.openai.com",
                 token_param: str = "max_tokens", reasoning_effort: str | None = None, **kw):
        kw.setdefault("auth_style", "bearer")
        super().__init__(model=model, base_url=base_url, **kw)
        # Newer OpenAI models reject max_tokens and want max_completion_tokens.
        self.token_param = token_param
        self.reasoning_effort = reasoning_effort

    def complete(self, system: str, turns: Sequence[Turn], max_tokens: int = 4096) -> str:
        messages: list[dict] = [{"role": "system", "content": system}]
        for turn in turns:
            content: list[dict] = []
            for img in turn.images:
                if img.label:
                    content.append({"type": "text", "text": f"[{img.label}]"})
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{img.media_type};base64,{img.b64()}"},
                    }
                )
            if turn.text:
                content.append({"type": "text", "text": turn.text})
            messages.append({"role": turn.role, "content": content})

        def ask(budget: int) -> tuple[dict, str]:
            payload = {"model": self.model, self.token_param: budget, "messages": messages}
            if self.reasoning_effort:
                payload["reasoning_effort"] = self.reasoning_effort
            self._calls += 1
            d = self._post(self._url("/v1/chat/completions"), payload)
            try:
                return d, d["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError) as exc:
                raise LLMError(f"unexpected response shape: {json.dumps(d)[:500]}") from exc

        started = time.time()
        reasons = self.token_param == "max_completion_tokens"
        budget = max(max_tokens, self.REASONING_MIN_TOKENS) if reasons else max_tokens
        data, text = ask(budget)
        if not text and reasons and data["choices"][0].get("finish_reason") == "length":
            data, text = ask(budget * 2)  # it reasoned the whole budget away
        if self.transcript:
            self.transcript.log(
                call=self._calls, backend=self.name, model=self.model,
                elapsed_s=round(time.time() - started, 2), usage=data.get("usage"),
                system=system,
                turns=[{"role": t.role, "text": t.text,
                        "images": [i.label or "<image>" for i in t.images]} for t in turns],
                response=text,
            )
        return text


class RelayClient:
    """Drive the pipeline from any chat window, with no API credentials.

    Each model call is written to ``<dir>/step_NN/`` as a markdown prompt plus
    the attached images, and the client blocks until a ``response.json`` (or
    ``response.txt``) appears beside them. Paste the prompt and images into
    Claude, save its reply, and the run continues.

    This is also how the prompts get regression-tested against a real model
    without an API key.
    """

    name = "relay"

    def __init__(
        self,
        relay_dir: str | Path,
        poll_s: float = 2.0,
        timeout_s: float = 3600.0,
        transcript: Transcript | None = None,
        announce=None,
    ):
        # The caller is usually watching a log file, so flush on every notice.
        announce = announce or (lambda m: print(m, flush=True))
        self.dir = Path(relay_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.poll_s = poll_s
        self.timeout_s = timeout_s
        self.transcript = transcript
        self.announce = announce or (lambda _m: None)
        self.model = "relay"
        self._calls = 0

    def complete(self, system: str, turns: Sequence[Turn], max_tokens: int = 4096) -> str:
        self._calls += 1
        step = self.dir / f"step_{self._calls:02d}"
        step.mkdir(parents=True, exist_ok=True)

        image_names: list[str] = []
        for i, img in enumerate(turns[-1].images if turns else []):
            ext = {"image/jpeg": "jpg", "image/png": "png"}.get(img.media_type, "png")
            fname = f"image_{i + 1}_{_slug(img.label) or 'attachment'}.{ext}"
            (step / fname).write_bytes(img.data)
            image_names.append(fname)

        history = "\n\n".join(
            f"### {t.role}\n{t.text}" for t in turns[:-1]
        )
        prompt = [
            "# SYSTEM", system,
            "\n# CONVERSATION SO FAR", history or "_(none)_",
            "\n# YOUR TASK", turns[-1].text if turns else "",
        ]
        if image_names:
            prompt.append("\n# ATTACHED IMAGES (in this directory)")
            prompt.extend(f"- `{n}`" for n in image_names)
        prompt.append(
            "\n# HOW TO REPLY\nWrite your JSON answer to `response.json` in this "
            "directory. The pipeline is blocked until that file appears."
        )
        (step / "PROMPT.md").write_text("\n".join(prompt))

        self.announce(
            f"  [relay] waiting for {step}/response.json"
            + (f"  (images: {', '.join(image_names)})" if image_names else "")
        )

        deadline = time.time() + self.timeout_s
        while time.time() < deadline:
            for candidate in ("response.json", "response.txt"):
                path = step / candidate
                if path.exists() and path.stat().st_size > 0:
                    time.sleep(0.2)  # let a slow writer finish
                    text = path.read_text()
                    if self.transcript:
                        self.transcript.log(
                            call=self._calls, backend=self.name, step=str(step),
                            system=system, response=text,
                            turns=[{"role": t.role, "text": t.text,
                                    "images": [i.label for i in t.images]} for t in turns],
                        )
                    return text
            time.sleep(self.poll_s)
        raise LLMError(f"no response at {step} within {self.timeout_s:.0f}s")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")[:40]


class OfflineClient:
    """Deterministic stand-in so the loop can run with no network.

    Emits a coarse category template on the first call and nudges it toward the
    target silhouette's aspect ratio on later calls. This is scaffolding for
    testing the machinery, not a decomposition method.
    """

    name = "offline"

    def __init__(self, transcript: Transcript | None = None):
        self.transcript = transcript
        self._calls = 0

    def complete(self, system: str, turns: Sequence[Turn], max_tokens: int = 4096) -> str:
        from .templates import offline_response

        self._calls += 1
        text = offline_response(system, turns, self._calls)
        if self.transcript:
            self.transcript.log(
                call=self._calls, backend=self.name, model="offline-template",
                turns=[{"role": t.role, "text": t.text[:2000],
                        "images": [i.label or "<image>" for i in t.images]} for t in turns],
                response=text,
            )
        return text


# -- factory ---------------------------------------------------------------


def build_client(
    backend: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    auth_style: str | None = None,
    transcript: Transcript | None = None,
    relay_dir: str | Path | None = None,
) -> LLMClient:
    """Resolve a client from explicit arguments, then environment, then defaults."""
    backend = (backend or os.environ.get("PHYSDEC_LLM_BACKEND") or "").strip().lower()
    base_url = base_url or os.environ.get("PHYSDEC_LLM_BASE_URL") or ""
    model = model or os.environ.get("PHYSDEC_LLM_MODEL") or ""
    # Each vendor's own key, so one process can call Claude and a GPT judge.
    openai_style = backend == "openai" or model.startswith("gpt-")
    vendor_key = "OPENAI_API_KEY" if openai_style else "ANTHROPIC_API_KEY"
    api_key = api_key or os.environ.get("PHYSDEC_LLM_API_KEY") or os.environ.get(vendor_key) or ""
    auth_style = auth_style or os.environ.get("PHYSDEC_LLM_AUTH_STYLE") or ""

    if not backend:
        backend = "anthropic" if api_key else "offline"

    if backend == "offline":
        return OfflineClient(transcript=transcript)
    if backend == "relay":
        return RelayClient(
            relay_dir or os.environ.get("PHYSDEC_RELAY_DIR") or "relay",
            transcript=transcript,
        )
    if not api_key:
        raise LLMError(
            f"backend {backend!r} needs credentials; set {vendor_key} "
            "(or PHYSDEC_LLM_API_KEY), or use --backend offline"
        )
    if model.startswith("gpt-") and backend in ("anthropic", "openai"):
        # A GPT model takes OpenAI-style calls whichever backend was named, and
        # rejects max_tokens for max_completion_tokens.
        return OpenAICompatClient(
            model=model,
            base_url=base_url or "https://api.openai.com",
            api_key=api_key,
            auth_style="bearer",
            token_param="max_completion_tokens",
            transcript=transcript,
        )
    if backend == "anthropic":
        return AnthropicClient(
            model=model or DEFAULT_ANTHROPIC_MODEL,
            base_url=base_url or "https://api.anthropic.com",
            api_key=api_key,
            auth_style=auth_style or "x-api-key",
            transcript=transcript,
        )
    if backend == "openai":
        return OpenAICompatClient(
            model=model or DEFAULT_OPENAI_MODEL,
            base_url=base_url or "https://api.openai.com",
            api_key=api_key,
            auth_style=auth_style or "bearer",
            transcript=transcript,
        )
    raise LLMError(f"unknown backend {backend!r}")


# -- JSON extraction -------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> Any:
    """Pull the first JSON object/array out of a model response.

    Models wrap JSON in prose or fences and occasionally leave a trailing
    comma, so try the cheap parses before the forgiving ones.
    """
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    candidates: list[str] = [m.group(1).strip() for m in _FENCE_RE.finditer(text)]
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            candidates.append(text[start : end + 1])

    for cand in candidates:
        for attempt in (cand, _strip_trailing_commas(cand)):
            try:
                return json.loads(attempt)
            except json.JSONDecodeError:
                continue
    raise LLMError(f"no parsable JSON in response:\n{text[:1200]}")


def _strip_trailing_commas(s: str) -> str:
    return re.sub(r",(\s*[}\]])", r"\1", s)
