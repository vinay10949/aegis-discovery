"""Pipeline package: all pipeline steps and the LangGraph architecture map.

Re-exports all pipeline step functions and the graph construction utilities::

    from aegis_discovery.pipeline import build_pipeline_graph, compile_pipeline
    from aegis_discovery.pipeline import ingest, normalize, correlate
"""

from aegis_discovery.pipeline.graph import (
    PipelineState,
    build_pipeline_graph,
    compile_pipeline,
    set_store,
)
from aegis_discovery.pipeline.ingestion import ingest, ingest_event
from aegis_discovery.pipeline.normalization import (
    normalize_event,
    normalize_runtime,
    normalize_nhi,
    normalize_capability,
    normalize_saas,
)
from aegis_discovery.pipeline.correlation import correlate
from aegis_discovery.pipeline.classification import classify
from aegis_discovery.pipeline.risk import detect_risk, compute_composite_score
from aegis_discovery.pipeline.policy import recommend

__all__ = [
    # graph
    "PipelineState",
    "build_pipeline_graph",
    "compile_pipeline",
    "set_store",
    # ingestion
    "ingest",
    "ingest_event",
    # normalization
    "normalize_event",
    "normalize_runtime",
    "normalize_nhi",
    "normalize_capability",
    "normalize_saas",
    # correlation
    "correlate",
    # classification
    "classify",
    # risk
    "detect_risk",
    "compute_composite_score",
    # policy
    "recommend",
]
