"""A synthetic judge with known ground truth — for tests, evals and demos.

Each item has a latent quality per dimension. For a pairwise Choice the judge
answers::

    P(first option wins) = sigmoid( beta * overconfidence * (x_a - x_b)
                                    + position_bias + opinion_ab + call_noise )

* ``overconfidence`` > 1 mimics LLM judges (fixable by temperature scaling),
* ``position_bias`` favours whichever option is shown first (fixable by
  asking both orders),
* ``opinion_ab`` is a persistent per-pair error — repeated calls do not
  average it out, which produces genuine intransitive cycles (only coupling
  can fix those),
* ``call_noise`` is fresh per call.

Items are recognised in option text either as an ``[id]`` tag or an
``items.<id>`` reference (shared-state mode); the dimension is recognised by
its question text. Multi-option questions (the meta-judge) use a softmax.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading

import numpy as np

from ..calibrate import sigmoid
from .base import JudgeBackend

_TAG = re.compile(r"\[([A-Za-z0-9_.:-]+)\]|items\.([A-Za-z0-9_.:-]+)|candidates\.([A-Za-z0-9_.:-]+)")


class SyntheticJudge(JudgeBackend):
    name = "synthetic"
    max_concurrency = 1

    def __init__(
        self,
        latent: dict,
        questions: dict[str, str] | None = None,
        beta: float = 1.0,
        overconfidence: float = 3.0,
        position_bias: float = 0.6,
        opinion_noise: float = 0.5,
        call_noise: float = 0.3,
        seed: int = 0,
        overall: dict | None = None,
        *,
        cache_dir=None,
        max_cost_usd: float | None = None,
        max_requests: int | None = None,
    ):
        """``latent``: {item_id: {dim: value}}. ``questions``: {dim: question text}.
        ``overall``: {item_id: value} used for "overall" / meta questions."""
        super().__init__(cache_dir=cache_dir, max_cost_usd=max_cost_usd, max_requests=max_requests)
        if not isinstance(latent, dict):
            raise TypeError(f"latent must be a dict, got {type(latent).__name__}")
        if overall is not None and not isinstance(overall, dict):
            raise TypeError(f"overall must be a dict or None, got {type(overall).__name__}")
        for pname, pval in (
            ("beta", beta),
            ("overconfidence", overconfidence),
            ("position_bias", position_bias),
            ("opinion_noise", opinion_noise),
            ("call_noise", call_noise),
        ):
            if isinstance(pval, bool) or not math.isfinite(float(pval)):
                raise ValueError(f"{pname} must be a finite number, got {pval!r}")
        if float(opinion_noise) < 0.0:
            raise ValueError(f"opinion_noise must be >= 0, got {opinion_noise!r}")
        if float(call_noise) < 0.0:
            raise ValueError(f"call_noise must be >= 0, got {call_noise!r}")
        if isinstance(seed, (bool, float)) or int(seed) < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
        self.latent = latent
        self.questions = questions or {}
        self.beta = float(beta)
        self.overconfidence = float(overconfidence)
        self.position_bias = float(position_bias)
        self.opinion_noise = float(opinion_noise)
        self.call_noise = float(call_noise)
        self.seed = int(seed)
        self.overall = overall
        self._rng = np.random.default_rng(self.seed)
        self._rng_lock = threading.Lock()

    @property
    def cache_id(self) -> str:
        sig = json.dumps(
            {
                "beta": self.beta,
                "overconfidence": self.overconfidence,
                "position_bias": self.position_bias,
                "opinion_noise": self.opinion_noise,
                "call_noise": self.call_noise,
                "latent": self.latent,
                "overall": self.overall,
                "questions": self.questions,
            },
            sort_keys=True,
            default=str,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:12]
        return f"synthetic:{self.seed}:{digest}"

    def _dim(self, instructions) -> str | None:
        text = instructions if isinstance(instructions, str) else json.dumps(instructions)
        for d, q in self.questions.items():
            if q and q in text:
                return d
        return None

    def _value(self, item: str, dim: str | None) -> float:
        if dim is None:
            if self.overall is not None:
                val = self.overall[item]
                if isinstance(val, bool) or not math.isfinite(float(val)):
                    raise ValueError(f"synthetic judge overall[{item!r}] must be a finite number, got {val!r}")
                return float(val)
            entry = self.latent[item]
            if isinstance(entry, dict):
                if not entry:
                    raise ValueError(f"synthetic judge latent[{item!r}] has no dimensions")
                vals: list[float] = []
                for dv in entry.values():
                    if isinstance(dv, bool) or not math.isfinite(float(dv)):
                        raise ValueError(f"synthetic judge latent[{item!r}] contains non-finite value {dv!r}")
                    vals.append(float(dv))
                return float(sum(vals) / len(vals))
            if isinstance(entry, bool) or not math.isfinite(float(entry)):
                raise ValueError(f"synthetic judge latent[{item!r}] must be a finite number or dict, got {entry!r}")
            return float(entry)
        entry = self.latent[item]
        val = entry[dim] if isinstance(entry, dict) else entry
        if isinstance(val, bool) or not math.isfinite(float(val)):
            raise ValueError(f"synthetic judge latent[{item!r}][{dim!r}] must be a finite number, got {val!r}")
        return float(val)

    def _opinion(self, a: str, b: str, dim) -> float:
        """Persistent antisymmetric per-pair error."""
        lo, hi = sorted((a, b))
        h = hashlib.sha256(f"{self.seed}|{lo}|{hi}|{dim}".encode()).digest()
        u = np.random.default_rng(int.from_bytes(h[:8], "little")).normal(0, self.opinion_noise)
        return u if a == lo else -u

    def _item(self, text) -> str:
        text = text if isinstance(text, str) else json.dumps(text)
        m = _TAG.search(text)
        if not m:
            raise ValueError(f"synthetic judge cannot identify an item in option {text[:80]!r}")
        return next(g for g in m.groups() if g)

    def _referee(self, state, q):
        """Simulated referee: prefers high-information pairs; says STOP once the
        ranking has been stable (Kendall tau vs previous >= 0.97 twice)."""
        stab = state.get("stability") if isinstance(state, dict) else None
        taus: list[float] = []
        if isinstance(stab, (list, tuple)):
            for h in stab:
                if not isinstance(h, dict):
                    continue
                raw_t = h.get("kendall_tau_vs_previous")
                if raw_t is None or isinstance(raw_t, bool):
                    continue
                try:
                    ft = float(raw_t)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(ft):
                    taus.append(ft)
        stable = len(taus) >= 2 and min(taus[-2:]) >= 0.97
        infos: dict[str, float] = {}
        bridge_keys: list[str] = []
        for k, v in q.options.items():
            sv = str(v)
            if "info=high" in sv:
                bridge_keys.append(k)
                continue
            m = re.search(r"info=([0-9.eE+-]+)", sv)
            if m:
                try:
                    val = float(m.group(1))
                except ValueError:
                    continue
                if math.isfinite(val) and val >= 0.0:
                    infos[k] = val
        if bridge_keys:
            high_w = max((max(infos.values()) * 10.0) if infos else 0.0, 100.0)
            for bk in bridge_keys:
                infos[bk] = high_w
        p_stop = 0.9 if stable else 0.05
        others = [k for k in q.options if k != "STOP"]
        tot = sum(infos.get(k, 0.0) for k in others)
        if tot > 0.0:
            out = {k: (1.0 - p_stop) * infos.get(k, 0.0) / tot for k in others}
        elif others:
            out = {k: (1.0 - p_stop) / len(others) for k in others}
        else:
            out = {}
        out["STOP"] = p_stop if others else 1.0
        self.usage.add(requests=1)
        return out

    def _answer(self, state, questions):
        out = {}
        for key, q in questions.items():
            if not q.options:
                out[key] = {}
                continue
            if "STOP" in q.options:
                out[key] = self._referee(state, q)
                continue
            dim = self._dim(q.instructions)
            items = [self._item(v if v is not None else k) for k, v in q.options.items()]
            vals = np.array([self._value(it, dim) for it in items])
            scale = self.beta * self.overconfidence
            if len(items) == 2:
                with self._rng_lock:
                    noise = float(self._rng.normal(0, self.call_noise))
                z = scale * (vals[0] - vals[1]) + self.position_bias + self._opinion(items[0], items[1], dim) + noise
                p = float(sigmoid(z))
                probs = [p, 1 - p]
            else:
                with self._rng_lock:
                    noise_vec = self._rng.normal(0, self.call_noise, len(vals))
                z = scale * vals + noise_vec
                z[0] += self.position_bias
                z = np.exp(z - z.max())
                probs = z / z.sum()
            out[key] = {k: float(p) for k, p in zip(q.options, probs)}
            self.usage.add(requests=1)
        return out
