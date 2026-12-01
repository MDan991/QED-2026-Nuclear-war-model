"""labels everything to be reliable in published data
not that important lol but it helps for judges
p simple
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

LABELS = {"sourced", "derived", "judgment", "placeholder"}
VERIFIED = {"full_text", "extraction", "abstract", "no"}
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "assumptions.yaml"


class RegistryError(ValueError):
    pass


@dataclass(frozen=True)
class Assumption:
    id: str
    stage: str
    description: str
    units: str
    dist: dict[str, Any]
    label: str
    source: str = ""
    rationale: str = ""
    derivation: str = ""
    verified: str = "no"
    notes: str = ""


@dataclass
class Registry:
    items: dict[str, Assumption]
    used: set[str] = field(default_factory=set)
    overrides: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Assumption:
        if key not in self.items:
            raise RegistryError(f"'{key}' is not in the assumptions register; add it there first")
        self.used.add(key)
        return self.items[key]

    def audit(self, ids: set[str] | None = None) -> dict[str, list[str]]:
        """Group the assumptions a result used by label."""
        ids = self.used if ids is None else ids
        out: dict[str, list[str]] = {lab: [] for lab in sorted(LABELS)}
        for i in sorted(ids):
            out[self.items[i].label].append(i)
        return out

    def audit_text(self, ids: set[str] | None = None) -> str:
        a = self.audit(ids)
        lines = ["Assumptions this result depends on:"]
        for lab in ("sourced", "derived", "judgment", "placeholder"):
            if a[lab]:
                lines.append(f"  {lab:11s} ({len(a[lab])}): {', '.join(a[lab])}")
        if a["placeholder"]:
            lines.append("  WARNING: uses placeholders; this is not a reportable result.")
        unverified = [i for i in sorted(ids if ids is not None else self.used)
                      if self.items[i].label in ("sourced", "derived")
                      and self.items[i].verified in ("no", "abstract", "extraction")]
        if unverified:
            lines.append(f"  not yet checked in full text ({len(unverified)}): {', '.join(unverified)}")
        return "\n".join(lines)


def _validate(raw: dict[str, Any]) -> Assumption:
    missing = [k for k in ("id", "stage", "description", "units", "dist", "label") if k not in raw]
    if missing:
        raise RegistryError(f"{raw.get('id', '<no id>')}: missing fields {missing}")
    a = Assumption(**{k: (str(v) if k == "verified" else v) for k, v in raw.items()})
    if a.label not in LABELS:
        raise RegistryError(f"{a.id}: label '{a.label}' must be one of {sorted(LABELS)}")
    if a.verified not in VERIFIED:
        raise RegistryError(f"{a.id}: verified '{a.verified}' must be one of {sorted(VERIFIED)}")
    if a.label in ("sourced", "derived") and not a.source.strip():
        raise RegistryError(f"{a.id}: label '{a.label}' requires a source")
    if a.label == "derived" and not a.derivation.strip():
        raise RegistryError(f"{a.id}: label 'derived' requires a derivation")
    if a.label in ("judgment", "placeholder") and not a.rationale.strip():
        raise RegistryError(f"{a.id}: label '{a.label}' requires a rationale")
    if "type" not in a.dist:
        raise RegistryError(f"{a.id}: dist needs a 'type'")
    for key in ("low", "high", "mode", "p5", "p95"):
        if key in a.dist and not isinstance(a.dist[key], (int, float)):
            raise RegistryError(f"{a.id}: dist '{key}' must be a number (YAML reads '0.7e7' as text; write 7.0e+6)")
    return a


def load_registry(path: str | Path = DEFAULT_PATH) -> Registry:
    raw = yaml.safe_load(Path(path).read_text())
    items: dict[str, Assumption] = {}
    for entry in raw:
        a = _validate(entry)
        if a.id in items:
            raise RegistryError(f"duplicate id '{a.id}'")
        items[a.id] = a
    return Registry(items)
