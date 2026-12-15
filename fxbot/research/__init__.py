"""Research, strategy discovery and validation foundation for K FX Signals."""

from .governance import assess_promotion
from .models import (
    can_process_source,
    stable_source_id,
    validate_candidate,
    validate_concept,
    validate_experiment,
    validate_source,
)
from .store import list_records, load_record, research_status, save_record

__all__ = [
    "assess_promotion",
    "can_process_source",
    "stable_source_id",
    "validate_candidate",
    "validate_concept",
    "validate_experiment",
    "validate_source",
    "list_records",
    "load_record",
    "research_status",
    "save_record",
]
