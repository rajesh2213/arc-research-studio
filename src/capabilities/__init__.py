"""Capability manifests, invocation, registry and selection (CP-01..CP-05)."""

from capabilities.invocation import BoundCapability, CapabilityInvoker, InvocationEnvelope, bound_from_manifest
from capabilities.manifest import (
    MANIFEST_VERSION,
    CapabilityManifest,
    CapabilityManifestError,
    capability_manifest_errors,
    check_manifest_permissions,
    parse_capability_manifest,
    validate_capability_manifest,
)
from capabilities.registry import CapabilityRegistry, builtin_registry
from capabilities.schema_subset import schema_errors
from capabilities.selection import select_capabilities, shared_engine_source_violations

__all__ = [
    "MANIFEST_VERSION",
    "BoundCapability",
    "CapabilityInvoker",
    "CapabilityManifest",
    "CapabilityManifestError",
    "CapabilityRegistry",
    "InvocationEnvelope",
    "bound_from_manifest",
    "builtin_registry",
    "capability_manifest_errors",
    "check_manifest_permissions",
    "parse_capability_manifest",
    "schema_errors",
    "select_capabilities",
    "shared_engine_source_violations",
    "validate_capability_manifest",
]
