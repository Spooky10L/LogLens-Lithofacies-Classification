"""`inspect`: read a LAS, run the approved preparation/QC and say what a person still has to decide.

No model is loaded and no prediction is made here (the module does not even import the model store).
"""
from __future__ import annotations

from dataclasses import dataclass

from .decisions import Decisions, coerce, template_from_actions
from .predict import pending_actions
from .prepare import PreparedLas, prepare_las_for_inference


@dataclass
class Inspection:
    prepared: PreparedLas
    decisions: Decisions
    pending: list          # decisions still required (blocking prediction)
    template: dict         # decisions file to edit

    @property
    def can_predict_now(self) -> bool:
        return self.prepared.ready and not self.pending


def inspect_las(source, *, source_name: str | None = None, decisions=None) -> Inspection:
    dec = coerce(decisions)
    prepared = prepare_las_for_inference(source, source_name=source_name, **dec.prepare_kwargs())
    pending = pending_actions(prepared, dec)
    return Inspection(prepared, dec, pending, template_from_actions(pending))
