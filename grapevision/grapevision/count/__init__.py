"""Stage 4: runs the stages on each image and totals the counts."""

from grapevision.count.pipeline import (
    CountingPipeline,
    ImageResult,
    aggregate,
    build_pipeline,
)

__all__ = ["CountingPipeline", "ImageResult", "aggregate", "build_pipeline"]
