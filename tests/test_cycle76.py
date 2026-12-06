"""Cycle 76 regression tests: OLLAMA_HOST normalization & xAI Grok reasoning model detection."""

from __future__ import annotations

from pairsort.backends import make_backend
from pairsort.backends.providers import OpenAICompatJudge, _normalize_ollama_host


def test_ollama_host_normalization_covers_docker_and_go_listen_forms(monkeypatch):
    cases = {
        "0.0.0.0": "http://127.0.0.1:11434/v1",
        "0.0.0.0:11435": "http://127.0.0.1:11435/v1",
        ":11434": "http://127.0.0.1:11434/v1",
        ":9999": "http://127.0.0.1:9999/v1",
        "[::]:11434": "http://127.0.0.1:11434/v1",
        "http://[::]:11434": "http://127.0.0.1:11434/v1",
        "http://0.0.0.0": "http://127.0.0.1:11434/v1",
        "gpu-box": "http://gpu-box:11434/v1",
        "gpu-box:11434": "http://gpu-box:11434/v1",
        "https://ollama.example.com": "https://ollama.example.com/v1",
        "http://proxy.internal/ollama": "http://proxy.internal/ollama/v1",
        "http://127.0.0.1:11434/v1": "http://127.0.0.1:11434/v1",
        "http://127.0.0.1:11434/v1/chat/completions": "http://127.0.0.1:11434/v1/chat/completions",
    }
    for raw, expected in cases.items():
        assert _normalize_ollama_host(raw) == expected, f"failed on {raw!r}"

    monkeypatch.setenv("OLLAMA_HOST", ":11435")
    j = make_backend("ollama:llama3.2", cache_dir=None)
    assert isinstance(j, OpenAICompatJudge)
    assert j.base_url == "http://127.0.0.1:11435/v1"


def test_xai_grok_reasoning_model_detection():
    # Default xai preset (grok-3-mini) and grok-4 skip doomed 1-token probe & get >=1024 verbal headroom
    j_mini = make_backend("xai", cache_dir=None)
    assert isinstance(j_mini, OpenAICompatJudge)
    assert j_mini._is_mandatory_thinking_model() is True
    assert j_mini._logprobs_ok is False
    assert j_mini._verbal_body("prompt", 2)["max_tokens"] >= 1024

    j_g4 = make_backend("xai:grok-4", cache_dir=None)
    assert isinstance(j_g4, OpenAICompatJudge)
    assert j_g4._is_mandatory_thinking_model() is True
    assert j_g4._logprobs_ok is False

    # Non-reasoning grok-3 and grok-4-fast-non-reasoning stay on fast 1-token logprobs probe
    j_g3 = make_backend("xai:grok-3", cache_dir=None)
    assert isinstance(j_g3, OpenAICompatJudge)
    assert j_g3._is_thinking_model() is False
    assert j_g3._logprobs_ok is None

    j_g4_nr = make_backend("xai:grok-4-fast-non-reasoning", cache_dir=None)
    assert isinstance(j_g4_nr, OpenAICompatJudge)
    assert j_g4_nr._is_thinking_model() is False
    assert j_g4_nr._logprobs_ok is None
