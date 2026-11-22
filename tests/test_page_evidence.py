"""Offline tests for the Scope3Trace-style page evidence mode (``scope3trace_mode``).

No LLM credentials are needed: the LLM is a fake handler that returns a canned
answer. The docling smoke test at the end runs docling on one page of the
checked-in test report and is skipped when docling is not installed.
"""
import asyncio
import json
import os
from importlib.util import find_spec
from types import SimpleNamespace

import pandas as pd
import pytest
from PIL import Image

from climatextract.docling_page_extractor import DoclingPageExtractor, PageParts, PicturePart, TablePart
from climatextract.llm_embedding_api_bridge import Llm, LlmHandler
from climatextract.main import _load_config
from climatextract.page_evidence_prompt import (
    PageEvidencePrompt, evidence_occurs_in, parse_reported_number, value_occurs_in)
from climatextract.params import ExperimentParams, LLMParams, PipelineParams
from climatextract.pipeline import PAGE_CANDIDATE_COLUMNS, ValueRetrieverPipeline, save_page_evidence
from climatextract.semantic_search import Page

TABLE_MD = (
    "| Greenhouse gas (GHG) emissions | 2021 | 2022 |\n"
    "|--------------------------------|------|------|\n"
    "| Direct emissions, t CO2-e (scope 1) | 105 | 20 |\n"
    "| Indirect emissions, t CO2-e (scope 2, market-based) | 1,205 | 1,180 |"
)
PAGE_TEXT = "## EMISSIONS\n\nIn 2022 our Scope 1 emissions fell to 20 t CO2-e, mainly due to electric vehicles."

ANSWER = {"values": [
    {"scope": "1", "year": 2022, "value_raw": "20", "unit_raw": "t CO2-e",
     "label_raw": "Direct emissions, t CO2-e (scope 1)", "source_type": "table", "source_id": "T1",
     "evidence": "| Greenhouse gas (GHG) emissions | 2021 | 2022 |\n"
                 "| Direct emissions, t CO2-e (scope 1) | 105 | 20 |"},
    {"scope": "1", "year": 2022, "value_raw": "20", "unit_raw": "t CO2-e",
     "label_raw": "Scope 1 emissions", "source_type": "text", "source_id": None,
     "evidence": "In 2022 our Scope 1 emissions fell to 20 t CO2-e, mainly due to electric vehicles."},
    {"scope": "2 (market-based)", "year": 2022, "value_raw": "1,180", "unit_raw": "t CO2-e",
     "label_raw": "Indirect emissions", "source_type": "table", "source_id": "T1",
     "evidence": "| Indirect emissions, t CO2-e (scope 2, market-based) | 1,205 | 1,180 |"},
    {"scope": "3", "year": 2022, "value_raw": "45,000", "unit_raw": "t CO2e",
     "label_raw": "Scope 3", "source_type": "picture", "source_id": "P1",
     "evidence": "Scope 3: 45,000 t"},
    {"scope": "4", "value_raw": "1", "source_type": "text", "evidence": "invalid scope"},
]}


def make_parts(tmp_path, n_pictures=1) -> PageParts:
    """PageParts with one table, ``n_pictures`` picture crops and a page image."""
    page_image = tmp_path / "page.png"
    Image.new("RGB", (400, 600), "white").save(page_image)
    pictures = []
    for k in range(1, n_pictures + 1):
        picture_file = tmp_path / f"picture_{k}.png"
        Image.new("RGB", (200, 200), "white").save(picture_file)
        pictures.append(PicturePart(id=f"P{k}", caption="", text_inside="Scope 3", file=str(picture_file)))
    return PageParts(
        page_number=34, text=PAGE_TEXT,
        tables=[TablePart(id="T1", caption="", markdown=TABLE_MD, file="table_1.md")],
        pictures=pictures, page_image_path=str(page_image), artifacts_dir=str(tmp_path))


def make_prompt() -> PageEvidencePrompt:
    return PageEvidencePrompt(LLMParams(year_min=2015, year_max=2024))


class FakeHandler(LlmHandler):
    """Returns ``answer`` for every call and records the messages it received."""

    def __init__(self, answer: str):
        self.answer = answer
        self.calls = []

    def _response(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.answer), logprobs=None)],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, completion_tokens_details=None),
        ), 0.0

    def get_completion_and_cost(self, messages):
        return self._response(messages)

    async def aget_completion_and_cost(self, messages):
        return self._response(messages)

    def get_model_dict(self):
        return {"model": "fake-vision"}

    def get_max_concurrent_calls(self):
        return 2


@pytest.mark.parametrize("raw, expected", [
    ("14,284", 14284.0),
    ("1,234,567", 1234567.0),
    ("1,234.5", 1234.5),
    ("1.234,5", 1234.5),
    ("12,5", 12.5),
    ("1.234.567", 1234567.0),
    ("14 284", 14284.0),
    ("20*", 20.0),
    ("-30,244", -30244.0),
    ("n/a", None),
    (None, None),
])
def test_parse_reported_number(raw, expected):
    assert parse_reported_number(raw) == expected


def test_value_occurs_only_as_whole_number():
    assert value_occurs_in("20", "fell to 20 t in 2022")
    assert not value_occurs_in("20", "in 2020 and 1,205 t")
    assert value_occurs_in("14284", "| Scope 1 | 14,284 |")
    assert value_occurs_in("1,180", TABLE_MD)
    assert not value_occurs_in("45,000", TABLE_MD)


def test_table_evidence_matches_despite_pipes_and_spacing():
    evidence = ("|Greenhouse gas (GHG) emissions|2021|2022|\n"
                "| Direct emissions, t CO2-e (scope 1)   | 105 | 20 |")
    assert evidence_occurs_in(evidence, TABLE_MD)
    assert not evidence_occurs_in("Scope 1 rose to 20 t", TABLE_MD)
    assert not evidence_occurs_in("", TABLE_MD)


def test_process_llm_output_rows_and_grounding_flags(tmp_path):
    parts = make_parts(tmp_path)
    df, ok = make_prompt().process_llm_output(
        {"content": "```json\n" + json.dumps(ANSWER) + "\n```", "logprobs": None},
        parts, pypdf_text="")

    assert ok
    assert len(df) == 4  # the entry with scope "4" is dropped
    assert list(df["source_type"]) == ["table", "text", "table", "picture"]
    assert list(df["scope_short"]) == ["1", "1", "2mb", "3"]
    assert list(df["value"]) == [20.0, 20.0, 1180.0, 45000.0]
    assert list(df["value_in_evidence"]) == [True, True, True, True]
    assert list(df["value_on_page"]) == [True, True, True, False]
    assert list(df["evidence_on_page"]) == [True, True, True, False]


def test_process_llm_output_invalid_json_gives_no_rows(tmp_path):
    df, ok = make_prompt().process_llm_output(
        {"content": "Sorry, I cannot help.", "logprobs": None}, make_parts(tmp_path))
    assert not ok
    assert df.empty


def test_process_llm_output_empty_answer_is_ok(tmp_path):
    df, ok = make_prompt().process_llm_output(
        {"content": '{"values": []}', "logprobs": None}, make_parts(tmp_path))
    assert ok
    assert df.empty


def test_build_messages_has_page_image_and_picture_crops(tmp_path):
    parts = make_parts(tmp_path, n_pictures=2)
    messages = make_prompt().build_messages(parts, "report.pdf")

    assert [m["role"] for m in messages] == ["system", "user"]
    content = messages[1]["content"]
    images = [part for part in content if part["type"] == "image_url"]
    assert len(images) == 1 + 2
    assert all(i["image_url"]["url"].startswith("data:image/jpeg;base64,") for i in images)
    text = content[0]["text"]
    assert "=== TABLE T1 ===" in text and "=== PICTURE P2 ===" in text
    assert "REPORT: report.pdf, PAGE 34" in text


def test_build_messages_uses_pypdf_text_when_docling_failed():
    parts = PageParts(page_number=3, docling_failed=True)
    messages = make_prompt().build_messages(parts, "report.pdf", fallback_text="pypdf page text")
    content = messages[1]["content"]
    assert "pypdf page text" in content[0]["text"]
    assert not [part for part in content if part["type"] == "image_url"]


def test_llm_passes_message_lists_through():
    handler = FakeHandler('{"values": []}')
    llm = Llm(handler)
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": [{"type": "text", "text": "u"}]}]

    asyncio.run(llm.bound_run_llm(messages))
    asyncio.run(llm.bound_run_llm("plain prompt"))

    assert handler.calls[0] == messages
    assert handler.calls[1] == [{"role": "user", "content": "plain prompt"}]


def test_config_switch_and_vision_model(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[models]\nllm_model = "text-model"\nvision_llm_model = "vision-model"\n'
                      '[extraction]\nscope3trace_mode = true\n', encoding="utf-8")
    _, experiment_params, *_ = _load_config(str(config), check_dependencies=False)

    assert experiment_params.pipeline_params.scope3trace_mode is True
    assert experiment_params.llm_params.vision_llm_model == "vision-model"
    assert experiment_params.effective_llm_model() == "vision-model"

    experiment_params.pipeline_params.scope3trace_mode = False
    assert experiment_params.effective_llm_model() == "text-model"


class FakeDoclingExtractor:
    """Returns prepared PageParts instead of running docling."""

    def __init__(self, parts):
        self.parts = parts

    async def extract_pages(self, filename, page_numbers):
        return [PageParts(**{**self.parts.__dict__, "page_number": n}) for n in page_numbers]


def make_page(index: int) -> Page:
    return Page({
        "page_index": index, "page_label": str(index + 1), "page_content": "",
        "vector_similarity": 0.8, "complete_file_path": "report.pdf", "short_file_name": "report.pdf",
        "search_method": "vector_search", "bm25_similarity": None, "is_adjacent": False,
        "page_embedding_created_at": None, "query_embedding_created_at": None,
    })


def test_pipeline_collects_and_saves_page_candidates(tmp_path):
    experiment_params = ExperimentParams(pipeline_params=PipelineParams(scope3trace_mode=True))
    pipeline = ValueRetrieverPipeline(
        experiment_params=experiment_params, embed_model=None, embeddings_repository=None,
        search_query=None, llm=Llm(FakeHandler(json.dumps(ANSWER))), llm_single_prompt=make_prompt())
    pipeline.docling_page_extractor = FakeDoclingExtractor(make_parts(tmp_path))

    results, num_tables = asyncio.run(pipeline._collect_page_evidence(
        [make_page(33), make_page(44)], "data/pdfs/test_report/report.pdf"))
    save_page_evidence(results, str(tmp_path), first_write=True)

    candidates = pd.read_csv(tmp_path / "page_candidates.csv")
    overview = pd.read_csv(tmp_path / "page_overview.csv")
    assert num_tables == 2
    assert list(candidates.columns) == PAGE_CANDIDATE_COLUMNS
    assert len(candidates) == 8
    assert sorted(candidates["page_number"].unique()) == [34, 45]
    assert set(candidates["report_name_short"]) == {"report.pdf"}
    assert list(overview["n_candidates"]) == [4, 4]
    assert not overview["llm_failed"].any()


@pytest.mark.skipif(find_spec("docling") is None, reason="docling (tables extra) not installed")
def test_docling_extractor_splits_and_caches_a_page(tmp_path):
    """Runs docling on page 34 of the test report (first run downloads docling's models)."""
    pdf = "data/pdfs/test_report/report.pdf"
    if not os.path.exists(pdf):
        pytest.skip("test report not available")
    extractor = DoclingPageExtractor(cache_dir=str(tmp_path))

    [parts] = asyncio.run(extractor.extract_pages(pdf, [34]))
    assert not parts.docling_failed
    assert os.path.exists(parts.page_image_path)
    assert parts.tables and "2022" in parts.tables[0].markdown
    assert os.path.exists(os.path.join(parts.artifacts_dir, "manifest.json"))

    [cached] = asyncio.run(DoclingPageExtractor(cache_dir=str(tmp_path)).extract_pages(pdf, [34]))
    assert cached.text == parts.text
    assert [t.id for t in cached.tables] == [t.id for t in parts.tables]
