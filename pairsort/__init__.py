"""pairsort — rank anything with AI judges.

    import pairsort
    result = pairsort.sort(["idea one", "idea two", "idea three"], "Which idea has more impact?")
    pairsort.sort(ideas, useful="Which is more useful?", easy="Which is easier to build?")   # several questions
    result.sorted        # best first
    pairsort.compare("draft A", "draft B", "Which is clearer?")   # -> P(A is better)
    pairsort.sorter().by("Which is clearer?").judge("llm").budget(60).meta().sort(items)   # builder

PKPD pairwise sorting on Jev-style judges.

Sort anything by asking a calibrated judge many small pairwise questions
("which of A or B has stronger evidence?"), coupling the pairwise posteriors
into global posteriors (Price–Knerr–Personnaz–Dreyfus 1994, Eq. 7, or
Bradley–Terry), and blending several dimensions — optionally with the judge
itself as meta-judge and referee.
"""

from .api import (
    FunctionJudge,
    Sorter,
    acompare,
    ainsert,
    as_dimensions,
    as_items,
    as_judge,
    asort,
    compare,
    estimate,
    insert,
    reserved_names,
    resolve_default_judge,
    sort,
    sort_dataframe,
    sorter,
)
from .backends import (
    AnthropicJudge,
    BackendUnavailable,
    BudgetExceededError,
    Choice,
    CloudflareClefJudge,
    DecisionsJudge,
    FastinoJudge,
    GeminiJudge,
    JudgeBackend,
    JuryJudge,
    OpenAICompatJudge,
    OpenAIDecisionsJudge,
    VLLMJudge,
    fetch_decision_index,
    make_backend,
)
from .blend import LinearBlend
from .calibrate import Profile, adaptive_ece, apply_temperature, calibrate_profile, ece, fit_temperature
from .couple import Coupled, bradley_terry, couple, pkpd, wlw
from .eval import audit_judge, format_audit
from .pairwise import PairwiseMatrix, clip, position_bias, symmetrize
from .sorter import PAPER_DIMENSIONS, Dimension, Item, PairSorter, SortResult

__version__ = "0.3.0"

__all__ = [
    "sort",
    "asort",
    "insert",
    "ainsert",
    "sort_dataframe",
    "compare",
    "acompare",
    "audit_judge",
    "format_audit",
    "estimate",
    "sorter",
    "reserved_names",
    "resolve_default_judge",
    "Sorter",
    "FunctionJudge",
    "as_dimensions",
    "as_items",
    "as_judge",
    "BackendUnavailable",
    "BudgetExceededError",
    "Choice",
    "CloudflareClefJudge",
    "DecisionsJudge",
    "OpenAIDecisionsJudge",
    "VLLMJudge",
    "FastinoJudge",
    "JudgeBackend",
    "JuryJudge",
    "OpenAICompatJudge",
    "AnthropicJudge",
    "GeminiJudge",
    "fetch_decision_index",
    "make_backend",
    "LinearBlend",
    "Profile",
    "adaptive_ece",
    "apply_temperature",
    "calibrate_profile",
    "ece",
    "fit_temperature",
    "Coupled",
    "bradley_terry",
    "couple",
    "pkpd",
    "wlw",
    "PairwiseMatrix",
    "clip",
    "position_bias",
    "symmetrize",
    "PAPER_DIMENSIONS",
    "Dimension",
    "Item",
    "PairSorter",
    "SortResult",
]
