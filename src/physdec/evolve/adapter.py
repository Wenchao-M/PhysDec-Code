"""GEPA adapter: candidates in, offline-evaluator scores and feedback out.

A candidate holds only ``propose.structure`` and ``propose.construction``; the
analyse and self-check texts stay as in ``SEED_ROUND1``. Each evaluation is
``evaluate_serving`` at the GT tier with the library, run in parallel; an API
that will not answer raises, so GEPA skips the iteration instead of scoring the
outage. Reflection uses GEPA's own instruction-proposal template, and every text
it writes must pass four guards before it can replace its parent: it may not
redefine a frozen term, may not grow past twice its seed, may not name or point
at a particular object, and the prompt it assembles into must keep every frozen
block intact. A text that fails twice is replaced by the parent's.
"""

from __future__ import annotations

import json
import random
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import config as C
from .evaluator import CONSTRUCTION_SECTIONS, STRUCTURE_SECTIONS, evaluate_serving
from .library.exemplars import compact_primitives
from .library.insights import instance_reason
from .prompt_blocks import (COMPONENTS, SEED_ROUND1, VARIANTS, assemble, components_hash, frozen_blocks,
                            frozen_violations)

EVOLVED = ("propose.structure", "propose.construction")
FIXED = {k: SEED_ROUND1[k] for k in COMPONENTS if k not in EVOLVED}
FEEDBACK_SECTIONS = {"propose.structure": STRUCTURE_SECTIONS, "propose.construction": CONSTRUCTION_SECTIONS}
ROLE = {"propose.structure": "rules for how the parts connect, rest on the floor and stay standing",
        "propose.construction": "guidance on choosing, sizing and placing primitives to match the object's shape"}
# GEPA's default template asks for every task fact to go into the new instruction,
# so without this the reflection model rewrites the whole prompt -- frame,
# parameter definitions and all -- into one block (round 1, first three iterations).
CONTEXT_NOTE = """\
Context: the instruction above is ONE block of a larger prompt. The rest of that prompt \
already defines the coordinate frame and axes, what every primitive parameter means \
(sizes, exponents, rotations), the shape families, the materials menu and the JSON output \
format, and those definitions are fixed. Do not restate, paraphrase or redefine any of them. \
Text containing any of these phrases is discarded, even in passing: "half-extent", \
"semi-axis", "full length", "full extent", "Z-up", "+X is" (or any "+X/+Y/+Z is/means/points/\
faces"), "e1 controls" (or shapes/governs/defines), "density", "kg/m", "radius 0.5", \
"hole =", "waist =", "screen-right". Say "size" for a primitive's extent instead. \
Write only this block: {role}. Keep it under {limit} characters; longer text is discarded. \
Do not mention particular objects from the examples; write rules that carry over to objects \
you have not seen.{rejected}"""


class ProposalRejected(Exception):
    """Both attempts at a new text failed the guards; GEPA skips the iteration."""
_SAMPLE_ANALYSIS = {"category": "chair", "support": "free_standing",
                    "parts": [{"name": "seat", "count": 1}, {"name": "leg", "count": 4}]}


# -- guards -------------------------------------------------------------------------


def prompt_checks(components: dict[str, str]) -> list[str]:
    """What the prompt tests guarantee, checked on one assembled candidate: both
    variants assemble, and every frozen block appears in them verbatim."""
    problems = []
    for variant in VARIANTS:
        try:
            ps = assemble(components, None, variant)
            whole = "\n".join((ps.system, ps.analyse, ps.propose(_SAMPLE_ANALYSIS, 14)))
        except Exception as exc:  # noqa: BLE001 -- any failure to assemble is the finding
            problems.append(f"{variant}: does not assemble ({exc})")
            continue
        for name, block in frozen_blocks(variant).items():
            if block.strip() and block.strip() not in whole:
                problems.append(f"{variant}: frozen block {name} is not intact")
    return problems


def guard_violations(component: str, text: str, seed_text: str, components: dict[str, str],
                     forbidden_ids: set[str]) -> list[str]:
    """Why an evolved text may not be used (empty: it may)."""
    out = [f"redefines a frozen term ({p})" for p in frozen_violations(text)]
    if len(text) > 2 * len(seed_text):
        out.append(f"longer than twice the seed ({len(text)} > {2 * len(seed_text)} characters)")
    reason = instance_reason(text, forbidden_ids)
    if reason:
        out.append(reason)
    if not text.strip():
        out.append("empty")
    out += prompt_checks({**components, component: text})
    return out


# -- minibatches --------------------------------------------------------------------


class StratifiedBatchSampler:
    """Minibatches of ``size`` objects from ``size`` different categories.

    Seeded by the iteration number, so a resumed run draws what the uninterrupted
    run would have drawn."""

    def __init__(self, categories: list[str], size: int = C.GEPA_MINIBATCH, seed: int = C.GEPA_SEED):
        self.categories, self.size, self.seed = list(categories), size, seed
        self._calls: dict[int, int] = {}

    def next_minibatch_ids(self, loader, state) -> list:
        ids = list(loader.all_ids())
        i = int(getattr(state, "i", 0))
        k = self._calls.get(i, 0)
        self._calls[i] = k + 1
        rng = random.Random(f"{self.seed}/{i}/{k}")
        by_cat: dict[str, list] = {}
        for d in ids:
            by_cat.setdefault(self.categories[d], []).append(d)
        cats = rng.sample(sorted(by_cat), min(self.size, len(by_cat)))
        return [rng.choice(by_cat[c]) for c in cats]


class InfraFailureStopper:
    """Stops the run after ``limit`` iterations in a row lost to the API, or
    ``limit`` proposals in a row refused by the guards (the reflection prompt,
    not the candidates, would then be what needs fixing), or ``idle_limit``
    iterations in a row without a single evaluation. GEPA logs an exception in
    an iteration and moves on without charging the budget, so one that recurs
    every iteration would otherwise spin forever."""

    def __init__(self, adapter: "PhysDecAdapter", limit: int = 5, idle_limit: int = 20):
        self.adapter, self.limit, self.idle_limit = adapter, limit, idle_limit
        self._last_evals, self.idle = None, 0

    def __call__(self, gepa_state) -> bool:
        evals = getattr(gepa_state, "total_num_evals", None)
        self.idle = self.idle + 1 if evals is not None and evals == self._last_evals else 0
        self._last_evals = evals
        return (self.adapter.consecutive_failures >= self.limit
                or self.adapter.consecutive_rejections >= self.limit
                or self.idle >= self.idle_limit)


def positive_merge_weights() -> None:
    """GEPA's merge draws a common ancestor with its aggregate score as the weight,
    which must be positive; our scores are negative. Shift them for that draw only
    (the comparisons around it do not change under a shift)."""
    from gepa.proposer import merge

    original = merge.find_common_ancestor_pair
    if getattr(original, "shifted", False):
        return

    def shifted(*args, **kwargs):
        args = list(args)
        scores = kwargs["agg_scores"] if "agg_scores" in kwargs else args[4]
        lo = min(scores)
        moved = [s - lo + 0.01 for s in scores]
        if "agg_scores" in kwargs:
            kwargs["agg_scores"] = moved
        else:
            args[4] = moved
        return original(*args, **kwargs)

    shifted.shifted = True
    merge.find_common_ancestor_pair = shifted


# -- the adapter --------------------------------------------------------------------


class PhysDecAdapter:
    def __init__(self, library, *, reflection: Callable[[str], str], serve_cfg=None, judge_cfg=None,
                 workers: int = 6, forbidden_ids: set[str] = frozenset(), log_dir: Path | None = None,
                 references: dict | None = None, evaluate_fn=evaluate_serving,
                 seed_texts: dict[str, str] = SEED_ROUND1):
        self.library, self.reflection = library, reflection
        self.serve_cfg, self.judge_cfg, self.workers = serve_cfg, judge_cfg, workers
        self.forbidden_ids, self.references, self.evaluate_fn = set(forbidden_ids), references, evaluate_fn
        self.seed_texts = seed_texts
        self.log_dir = Path(log_dir) if log_dir else None
        self.consecutive_failures = 0
        self.consecutive_rejections = 0
        # gepa 0.1.4 scores the seed on the whole valset before it loads a saved
        # state, then throws that away; on resume the first call is answered
        # with placeholders instead of 18 paid evaluations.
        self.skip_first_eval = False
        self._log_lock = threading.Lock()

    def _log(self, name: str, record: dict) -> None:
        if self.log_dir is None:
            return
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with self._log_lock, (self.log_dir / name).open("a") as fh:
            fh.write(json.dumps({"time": round(time.time(), 1), **record}, default=str) + "\n")

    def components(self, candidate: dict[str, str]) -> dict[str, str]:
        return {**FIXED, **{k: candidate[k] for k in EVOLVED}}

    def evaluate(self, batch: list[dict], candidate: dict[str, str], capture_traces: bool = False):
        from gepa import EvaluationBatch

        comps = self.components(candidate)
        chash = components_hash(comps)
        if self.skip_first_eval:
            self.skip_first_eval = False
            self._log("evals.jsonl", {"candidate": chash, "skipped_on_resume": len(batch)})
            empty = {k: 0.0 for k in ("geometry", "image", "structure", "semantics")}
            return EvaluationBatch(outputs=[{"obj_id": o["obj_id"], "score": 0.0} for o in batch],
                                   scores=[0.0] * len(batch), trajectories=None,
                                   objective_scores=[dict(empty) for _ in batch])

        def one(obj):
            return self.evaluate_fn(obj, comps, self.library, "gt", self.judge_cfg, variant="serving",
                                    serve_cfg=self.serve_cfg, references=self.references)

        try:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                results = list(pool.map(one, batch))
        except Exception:
            self.consecutive_failures += 1
            raise
        self.consecutive_failures = 0
        trajectories = []
        for obj, r in zip(batch, results):
            m = r.trace.get("metrics") or {}
            self._log("evals.jsonl", {"candidate": chash, "obj_id": obj["obj_id"], "score": r.score,
                                      "objectives": r.objectives, "retrieved": r.trace.get("retrieved"),
                                      "error": r.trace.get("error", "")})
            trajectories.append({
                "obj_id": obj["obj_id"], "category": obj.get("category", ""),
                "support_ref": m.get("support_ref", ""), "analysis": r.trace.get("analysis") or {},
                "primitives": r.trace.get("primitives") or [], "sections": m.get("feedback_sections") or {},
                "error": r.trace.get("error", ""), "score": r.score})
        return EvaluationBatch(
            outputs=[{"obj_id": t["obj_id"], "score": t["score"]} for t in trajectories],
            scores=[r.score for r in results],
            trajectories=trajectories if capture_traces else None,
            objective_scores=[dict(r.objectives) for r in results])

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        out = {}
        for comp in components_to_update:
            records = []
            for t in eval_batch.trajectories or []:
                fb = "\n".join(t["sections"][s] for s in FEEDBACK_SECTIONS.get(comp, ()) if t["sections"].get(s))
                if t["error"]:
                    fb = f"[Output] The reply could not be used: {t['error']}"
                records.append({
                    "Inputs": {"category": t["category"], "reference support": t["support_ref"] or "unknown",
                               "analysis": json.dumps(t["analysis"], indent=1)},
                    "Generated Outputs": json.dumps({"primitives": compact_primitives(t["primitives"])}),
                    "Feedback": (fb or "No problems found.") + f"\nScore: {t['score']:.3f}"})
            out[comp] = records
        return out

    def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
        from gepa.strategies.instruction_proposal import InstructionProposalSignature as Sig

        out = {}
        for comp in components_to_update:
            chosen, bad, text = None, [], ""
            limit = 2 * len(self.seed_texts[comp])
            for attempt in (1, 2):
                rejected = ("" if attempt == 1 else
                            f"\n\nYour previous rewrite ({len(text)} characters) was discarded because: "
                            + "; ".join(bad) + ". Write it again without these problems.")
                note = CONTEXT_NOTE.format(role=ROLE[comp], limit=int(0.9 * limit), rejected=rejected)
                template = Sig.default_prompt_template.replace(
                    "Provide the new instructions within ``` blocks.",
                    note + "\n\nProvide the new instructions within ``` blocks.")
                if note not in template:
                    raise RuntimeError("gepa's reflection template changed; the context note has nowhere to go")
                prompt = Sig.prompt_renderer({"current_instruction_doc": candidate[comp],
                                              "dataset_with_feedback": reflective_dataset[comp],
                                              "prompt_template": template})
                try:
                    raw = self.reflection(prompt)
                except Exception:
                    self.consecutive_failures += 1
                    raise
                text = Sig.output_extractor(raw.strip())["new_instruction"]
                bad = guard_violations(comp, text, self.seed_texts[comp], self.components(candidate),
                                       self.forbidden_ids)
                self._log("proposals.jsonl", {"component": comp, "attempt": attempt, "parent_chars": len(candidate[comp]),
                                              "text": text, "violations": bad})
                if not bad:
                    chosen = text
                    break
            if chosen is None:
                # Keeping the parent's text is "no change this time"; evaluating an
                # identical candidate would only spend budget on noise.
                self.consecutive_rejections += 1
                raise ProposalRejected(f"{comp}: both proposals failed the guards ({'; '.join(bad)})")
            self.consecutive_rejections = 0
            out[comp] = chosen
        return out

    def get_adapter_state(self) -> dict[str, Any]:
        usage = getattr(self.library, "usage", None)
        return {"library_usage": json.loads(json.dumps(usage)) if usage else {}}

    def set_adapter_state(self, state: dict[str, Any]) -> None:
        if self.library is not None and hasattr(self.library, "usage"):
            self.library.usage = dict(state.get("library_usage") or {})


# -- reflection models --------------------------------------------------------------


def reflection_lm(model: str, backend: str | None, transcript: Path | None) -> Callable[[str], str]:
    from ..llm import Transcript, Turn, build_client

    client = build_client(backend=backend, model=model, transcript=Transcript(transcript) if transcript else None)

    def call(prompt) -> str:
        text = prompt if isinstance(prompt, str) else "\n".join(
            part.get("text", "") for m in prompt for part in (m.get("content") or []) if isinstance(part, dict))
        return client.complete("You rewrite instructions for an AI assistant.", [Turn("user", text)], max_tokens=8192)

    return call


class OfflineReflection:
    """Stand-in reflection model for dry runs: the current text plus one sentence."""

    def __init__(self):
        self.n = 0

    def __call__(self, prompt) -> str:
        self.n += 1
        text = prompt if isinstance(prompt, str) else str(prompt)
        start = text.find("```\n") + 4
        current = text[start:text.find("\n```", start)]
        return f"```\n{current}\nKeep every part attached to the main body (offline edit {self.n}).\n```"


# -- after the run --------------------------------------------------------------------


def jump_alarms(val_scores: list[float], min_jump: float = C.JUMP_MIN) -> list[int]:
    """Candidates whose val mean beat the best before them by more than every
    earlier improvement put together (and by more than ``min_jump``)."""
    flagged, total, best = [], 0.0, val_scores[0] if val_scores else 0.0
    for i, s in enumerate(val_scores[1:], 1):
        gain = s - best
        if gain > 0:
            if gain > max(total, min_jump):
                flagged.append(i)
            total += gain
            best = s
    return flagged


def frontier_top(result, k: int, exclude: set[int]) -> list[int]:
    """The ``k`` best candidates by val mean among those on any Pareto front,
    counting candidates with identical texts once (the best-scoring copy)."""
    front: set[int] = set()
    for s in (result.per_val_instance_best_candidates or {}).values():
        front |= set(s)
    for s in (getattr(result, "per_objective_best_candidates", None) or {}).values():
        front |= set(s)
    pool = sorted((i for i in front if i not in exclude), key=lambda i: -result.val_aggregate_scores[i]) or [0]
    texts = getattr(result, "candidates", None)
    seen, out = set(), []
    for i in pool:
        key = json.dumps(texts[i], sort_keys=True) if texts else i
        if key not in seen:
            seen.add(key)
            out.append(i)
    return out[:k]
