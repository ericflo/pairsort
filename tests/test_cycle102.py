"""Cycle 102 regression tests: RFC 9112 HTTP framing guards in serve.py, handle_decisions id=0/question_id,
handle_insert focus_top_k, untrusted agent jury nesting/amplification guards, and make_backend() normalization."""

from __future__ import annotations

import email.message
import io

import pytest

import pairsort
from pairsort.backends import FallbackJudge, OpenRouterJevJudge, make_backend
from pairsort.backends.mock import SyntheticJudge
from pairsort.result import Item
from pairsort.serve import _read_request_body, handle_decisions, handle_insert, serve
from pairsort.tools import _resolve_judge_arg, _validate_tool_judge_spec


def test_serve_read_request_body_rejects_duplicate_and_non_rfc_content_length_and_chunk_sizes() -> None:
    # Duplicate Content-Length headers must be rejected (RFC 9112 §6.3)
    hdrs_dup = email.message.Message()
    hdrs_dup.add_header("Content-Length", "5")
    hdrs_dup.add_header("Content-Length", "5")
    with pytest.raises(ValueError, match="duplicate Content-Length"):
        _read_request_body(io.BytesIO(b"hello"), hdrs_dup, 1024)

    # Non-RFC Content-Length values (underscores, sign, Unicode digits) must be rejected
    for bad_cl in ("1_0", "+5", "-1", "١٠", " 5.0 "):
        h = email.message.Message()
        h.add_header("Content-Length", bad_cl)
        with pytest.raises(ValueError, match="invalid Content-Length"):
            _read_request_body(io.BytesIO(b"hello"), h, 1024)

    # Non-RFC chunk sizes (underscores, plus sign) must be rejected
    for bad_chunk in (b"1_0\r\nhello\r\n0\r\n\r\n", b"+5\r\nhello\r\n0\r\n\r\n"):
        h = email.message.Message()
        h.add_header("Transfer-Encoding", "chunked")
        with pytest.raises(ValueError, match="invalid chunk size"):
            _read_request_body(io.BytesIO(bad_chunk), h, 1024)

    # Valid Content-Length and chunked still succeed
    h_ok = email.message.Message()
    h_ok.add_header("Content-Length", "5")
    assert _read_request_body(io.BytesIO(b"hello"), h_ok, 1024) == b"hello"

    h_ch = email.message.Message()
    h_ch.add_header("Transfer-Encoding", "chunked")
    assert _read_request_body(io.BytesIO(b"5\r\nhello\r\n0\r\n\r\n"), h_ch, 1024) == b"hello"


def test_serve_guards_decisions_id_zero_and_insert_focus_top_k() -> None:
    judge = SyntheticJudge({"a": {"q": 1.0}, "b": {"q": 2.0}, "c": {"q": 3.0}, "d": {"q": 4.0}}, seed=0)

    # serve() validates backend type and boolean cors
    with pytest.raises(TypeError, match="JudgeBackend"):
        serve("not-a-backend")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cors must be a boolean"):
        serve(judge, cors="false")  # type: ignore[arg-type]

    # handle_decisions preserves id=0 and supports question_id
    out = handle_decisions(
        judge,
        {
            "input": "ctx",
            "questions": [
                {"id": 0, "type": "choice", "instructions": "pick", "criteria": {"A": "[a]", "B": "[b]"}},
                {"question_id": "qid_1", "type": "choice", "instructions": "pick", "criteria": {"A": "[a]", "B": "[b]"}},
            ],
        },
    )
    assert "0" in out["results"]
    assert "qid_1" in out["results"]

    # handle_insert forwards focus_top_k cleanly
    base_items = [Item("a", "A"), Item("b", "B"), Item("c", "C")]
    base_res = pairsort.sort(base_items, {"q": "Which?"}, judge=judge)
    ins_out = handle_insert(
        judge,
        {
            "result": base_res.to_dict(),
            "new_items": [{"id": "d", "text": "D"}],
            "focus_top_k": 2,
            "pairs_per_item": 2,
        },
    )
    assert len(ins_out["items"]) == 4
    assert ins_out["config"]["focus_top_k"] == 2


def test_tools_blocks_nested_or_oversized_juries_and_make_backend_strips_whitespace_model() -> None:
    # Nested juries and 'auto' inside jury/list rejected
    with pytest.raises(ValueError, match="not allowed inside a jury"):
        _validate_tool_judge_spec("jury:jury:openai+anthropic")
    with pytest.raises(ValueError, match="not allowed inside a jury"):
        _validate_tool_judge_spec("jury:auto+openai")
    with pytest.raises(ValueError, match="not allowed inside a jury"):
        _resolve_judge_arg(["openai", "jury:anthropic+gemini"], None)
    with pytest.raises(ValueError, match="not allowed inside a jury"):
        _resolve_judge_arg(["auto", "openai"], None)

    # Oversized jury amplification rejected (>16 members)
    with pytest.raises(ValueError, match="exceeds maximum 16"):
        _validate_tool_judge_spec("jury:" + "+".join(["openai"] * 17))
    with pytest.raises(ValueError, match="exceeds maximum 16"):
        _resolve_judge_arg(["openai"] * 17, None)

    # Normal jury still allowed
    assert _validate_tool_judge_spec("jury:openai+anthropic") == "jury:openai+anthropic"
    assert _resolve_judge_arg(["openai", "anthropic"], None) == ["openai", "anthropic"]

    # make_backend strips whitespace-only model so openrouter still selects Jev, and validates fallback/model types
    b = make_backend("openrouter", model="   ", fallback=False)
    assert isinstance(b, OpenRouterJevJudge)
    b_fb = make_backend("openrouter", model="   ", fallback=True)
    assert isinstance(b_fb, FallbackJudge)
    assert isinstance(b_fb.primary, OpenRouterJevJudge)

    with pytest.raises(TypeError, match="model must be a string"):
        make_backend("openrouter", model=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fallback must be a boolean"):
        make_backend("openrouter", fallback="false")  # type: ignore[arg-type]
