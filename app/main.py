"""FastAPI service exposing the LCEL chains. Run: uvicorn app.main:app --port 8000."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import Runnable

from app import __version__
from app.chains import make_input_guard, summary_chain, triage_chain
from app.config import Settings, load_settings
from app.models import build_guarded_model
from app.schemas import BatchIn, BatchOut, SummaryOut, TextIn, TriageOut

app = FastAPI(title="learn-langchain starter", version=__version__)


@lru_cache
def get_settings() -> Settings:
    return load_settings()


@lru_cache
def get_model() -> Runnable:
    return build_guarded_model(get_settings())


SettingsDep = Annotated[Settings, Depends(get_settings)]
ModelDep = Annotated[Runnable, Depends(get_model)]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info(settings: SettingsDep) -> dict[str, str]:
    return {"version": __version__, "model": settings.model, "fallback": settings.fallback_model or "none"}


@app.post("/summarize", response_model=SummaryOut)
async def summarize(body: TextIn, model: ModelDep, settings: SettingsDep) -> SummaryOut:
    chain = make_input_guard(settings.max_input_chars) | summary_chain(model)
    try:
        summary = await chain.ainvoke({"text": body.text})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return SummaryOut(summary=summary)


@app.post("/summarize/stream")
def summarize_stream(body: TextIn, model: ModelDep, settings: SettingsDep) -> StreamingResponse:
    guard = make_input_guard(settings.max_input_chars)
    try:
        # Validate before the response starts: once the first byte is sent,
        # the status code can no longer change.
        payload = guard.invoke({"text": body.text})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    chain = summary_chain(model)

    def tokens() -> Iterator[str]:
        yield from chain.stream(payload)

    return StreamingResponse(tokens(), media_type="text/plain; charset=utf-8")


@app.post("/triage", response_model=TriageOut)
async def triage(body: TextIn, model: ModelDep, settings: SettingsDep) -> TriageOut:
    chain = triage_chain(model, settings.max_input_chars)
    try:
        result = await chain.ainvoke({"text": body.text}, config={"tags": ["api", "triage"]})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OutputParserException as exc:
        raise HTTPException(status_code=502, detail="model returned an invalid label") from exc
    return TriageOut(**result)


@app.post("/triage/batch", response_model=BatchOut)
async def triage_batch(body: BatchIn, model: ModelDep, settings: SettingsDep) -> BatchOut:
    chain = triage_chain(model, settings.max_input_chars)
    inputs = [{"text": text} for text in body.texts]
    outputs = await chain.abatch(inputs, config={"max_concurrency": settings.max_concurrency}, return_exceptions=True)
    errors = [f"item {i}: {item}" for i, item in enumerate(outputs) if isinstance(item, Exception)]
    if errors:
        raise HTTPException(status_code=422, detail=errors)
    return BatchOut(results=[TriageOut(**item) for item in outputs])
