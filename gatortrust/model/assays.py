"""Assay counts supported by the spatial field and its evidence cache."""

_COUNT_NAMES = {2: "two", 3: "three", 4: "four", 5: "five"}
SUPPORTED_ASSAY_COUNTS = tuple(_COUNT_NAMES)
FIELD_KINDS = {m: f"{name}-assay-spatial-field" for m, name in _COUNT_NAMES.items()}
EVIDENCE_SCHEMAS = {m: f"GatorTrust-{name}-assay-evidence" for m, name in _COUNT_NAMES.items()}


def resolve_field_kind(assays, requested):
    if assays not in FIELD_KINDS:
        raise ValueError("Expected 2 to 5 aligned assays")
    if requested not in ("auto", FIELD_KINDS[assays]):
        raise ValueError("Configured student architecture disagrees with the input assay count")
    return FIELD_KINDS[assays]
