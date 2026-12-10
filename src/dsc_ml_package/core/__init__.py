"""Core building blocks: base classes, catalog, search spaces, plugins."""

from .base import DSCSampler, DSCTransformer, take, to_frame
from .catalog import (
    ComponentInfo,
    MetricInfo,
    create_component,
    get_component,
    get_metric,
    list_components,
    list_metrics,
    register_component,
    register_metric,
)
from .space import Choice, FloatRange, IntRange, Space

__all__ = [
    "DSCSampler",
    "DSCTransformer",
    "take",
    "to_frame",
    "ComponentInfo",
    "MetricInfo",
    "create_component",
    "get_component",
    "get_metric",
    "list_components",
    "list_metrics",
    "register_component",
    "register_metric",
    "Choice",
    "FloatRange",
    "IntRange",
    "Space",
]
