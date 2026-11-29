"""Explicit, auditable user decisions for a LAS run (loaded from a JSON file or built in Python).

Why a decisions file instead of "Are you sure? [y/n]" prompts
------------------------------------------------------------
A decision is a record: "for this file, I chose curve ILD for RDEP". A JSON file can be read, kept, diffed and
re-applied later, and the run manifest stores exactly what was applied. An interactive prompt leaves no trace and
tempts people to press Enter. Decisions are only INPUTS to the safety rules already built in prepare.py: they can
select a curve, confirm a unit that the file did not declare, or review a suspicious sentinel, but they can never
override a contradictory declared unit, a refused resistivity, or a held-back curve (those rules raise errors).

Format (all keys optional; a value of null means "not decided yet" and is ignored):
{
  "schema": 1,
  "mapping_choices":    {"RDEP": "ILD"},            # feature -> curve mnemonic in the file
  "unit_confirmations": {"CALI": "mm"},             # feature -> unit, ONLY where the file declared no usable unit
  "sentinel_reviews":   {"RDEP": "null"},           # curve mnemonic -> "null" | "measurement"
  "exclude_features":   ["NPHI"]                    # acknowledge that a pending feature stays unavailable
}
Keys that start with "_" (for example "_pending", "_instructions" in a generated template) are comments.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..force_v1 import FEATURES

SCHEMA = 1
_KEYS = {"schema", "mapping_choices", "unit_confirmations", "sentinel_reviews", "exclude_features"}


class DecisionsError(ValueError):
    """The decisions file/object is malformed."""


@dataclass(frozen=True)
class Decisions:
    mapping_choices: dict = field(default_factory=dict)
    unit_confirmations: dict = field(default_factory=dict)
    sentinel_reviews: dict = field(default_factory=dict)
    exclude_features: tuple = ()

    @classmethod
    def empty(cls) -> "Decisions":
        return cls()

    @classmethod
    def from_dict(cls, d: dict | None) -> "Decisions":
        if d is None:
            return cls()
        if not isinstance(d, dict):
            raise DecisionsError("decisions must be a JSON object")
        unknown = [k for k in d if k not in _KEYS and not str(k).startswith("_")]
        if unknown:
            raise DecisionsError(f"unknown decision keys {unknown}; allowed: {sorted(_KEYS - {'schema'})}")
        if d.get("schema", SCHEMA) != SCHEMA:
            raise DecisionsError(f"unsupported decisions schema {d.get('schema')}")

        def section(name, value_ok):
            raw = d.get(name) or {}
            if not isinstance(raw, dict):
                raise DecisionsError(f"{name} must be an object")
            out = {}
            for k, v in raw.items():
                if v is None:                       # undecided placeholder from a template
                    continue
                if not isinstance(v, str) or not v.strip():
                    raise DecisionsError(f"{name}[{k!r}] must be a non-empty string, got {v!r}")
                if not value_ok(k, v):
                    raise DecisionsError(f"{name}[{k!r}] has an invalid value {v!r}")
                out[k] = v.strip()
            return out

        feat_ok = lambda k, v: k in FEATURES
        mc = section("mapping_choices", lambda k, v: k in FEATURES)
        uc = section("unit_confirmations", lambda k, v: k in FEATURES)
        sr = section("sentinel_reviews", lambda k, v: v in ("null", "measurement"))
        ex = d.get("exclude_features") or []
        if not isinstance(ex, list) or any(e not in FEATURES for e in ex):
            raise DecisionsError(f"exclude_features must be a list of {FEATURES}")
        return cls(mc, uc, sr, tuple(sorted(set(ex), key=FEATURES.index)))

    @classmethod
    def from_json(cls, path: Path) -> "Decisions":
        try:
            raw = json.loads(Path(path).read_text())
        except json.JSONDecodeError as e:
            raise DecisionsError(f"decisions file is not valid JSON: {e}") from e
        return cls.from_dict(raw)

    @property
    def is_empty(self) -> bool:
        return not (self.mapping_choices or self.unit_confirmations or self.sentinel_reviews or self.exclude_features)

    def to_dict(self) -> dict:
        return {"schema": SCHEMA, "mapping_choices": dict(self.mapping_choices),
                "unit_confirmations": dict(self.unit_confirmations), "sentinel_reviews": dict(self.sentinel_reviews),
                "exclude_features": list(self.exclude_features)}

    def prepare_kwargs(self) -> dict:
        """Keyword arguments for prepare_las_for_inference (no logic is duplicated here)."""
        return {"mapping_choices": dict(self.mapping_choices) or None,
                "unit_confirmations": dict(self.unit_confirmations) or None,
                "sentinel_reviews": dict(self.sentinel_reviews) or None}


def coerce(decisions) -> Decisions:
    if decisions is None:
        return Decisions()
    if isinstance(decisions, Decisions):
        return decisions
    if isinstance(decisions, dict):
        return Decisions.from_dict(decisions)
    raise TypeError(f"decisions must be Decisions, dict or None, got {type(decisions).__name__}")


def template_from_actions(actions: list[dict]) -> dict:
    """A decisions file to edit: pending items are listed as null placeholders (never pre-filled)."""
    t = {"schema": SCHEMA,
         "_instructions": ("Replace null with your decision, or list a feature in exclude_features to accept that it stays "
                           "unavailable. Decisions cannot override a contradictory declared unit, a refused resistivity "
                           "or a held-back (label/location) curve. See _pending for what is needed."),
         "_pending": actions, "mapping_choices": {}, "unit_confirmations": {}, "sentinel_reviews": {}, "exclude_features": []}
    for a in actions:                       # driven ONLY by the structured fields; `detail` text is never parsed
        section, key = a.get("section"), a.get("key")
        if section in ("mapping_choices", "unit_confirmations", "sentinel_reviews") and key:
            t[section][key] = None
    return t
