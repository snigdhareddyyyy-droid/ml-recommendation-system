"""Pydantic request/response models for the inference API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class RecommendRequest(BaseModel):
    user_id: int = Field(..., ge=0, strict=True, description="Original MovieLens user ID")
    k: int = Field(10, ge=1, le=100, strict=True, description="Number of recommendations to return")
    exclude_seen: bool = Field(True, strict=True, description="Exclude known historical positive interactions")


class RecommendedItem(BaseModel):
    item_id: int = Field(..., ge=0, description="Original MovieLens movie ID")
    score: float = Field(..., allow_inf_nan=False)


class RecommendResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=("model_validate", "model_dump"))

    user_id: int
    model_variant: str = Field(..., description="A/B experiment arm that served the request")
    items: list[RecommendedItem]
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    retrieval_loaded: bool
    ranker_loaded: bool
