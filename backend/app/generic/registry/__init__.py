"""League / Club / Fixture packs: the configuration the generic platform runs on.

- schema: the pack formats (one definition, used by YAML files, DB rows and API);
- loader: read and write packs, and the Registry lookups (candidate brands per
  club, kit and slot);
- validator: the onboarding checks that reject a bad pack before it reaches a report.

Design: docs/design/10 §4, plan docs/design/11 Phase 3a, notes docs/design/13.
"""
from app.generic.registry.loader import Registry, load_registry
from app.generic.registry.schema import ClubPack, Fixture, FixturePack, LeaguePack
from app.generic.registry.validator import Issue, validate_registry

__all__ = [
    "ClubPack", "Fixture", "FixturePack", "Issue", "LeaguePack", "Registry",
    "load_registry", "validate_registry",
]
