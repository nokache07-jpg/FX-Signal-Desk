"""Research, strategy discovery and validation foundation for K FX Signals."""

from .content import load_source_content
from .governance import assess_promotion
from .ingest import extract_local_file, import_local_file, import_webpage\nfrom .extraction import extract_source\nfrom .providers import OpenAICompatibleProvider, provider_from_env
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
    "extract_local_file",\n    "extract_source",\n    "OpenAICompatibleProvider",\n    "provider_from_env",
    "import_local_file",
    "import_webpage",
    "load_source_content",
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
