"""Scope3Trace-style per-page prompt: values with source and verbatim evidence.

Used only when ``scope3trace_mode`` is on. The approach follows Scope3Trace
(arXiv 2607.17122, github.com/cruiseresearchgroup/Scope3Trace): the LLM copies
numbers, units and evidence exactly as printed and never computes anything; a
rule-based check then tests whether the number and the evidence really occur in
the page text. Rows are only flagged, never dropped, and nothing is deduplicated.
"""
import base64
import io
import json
import logging
import re
import unicodedata
from typing import List, Literal, Optional, Tuple

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from llama_index.core.output_parsers import PydanticOutputParser

import climatextract.helpers as helpers
from climatextract.prompts_with_prompt_parsers import PromptKpiDefinitions, PromptRoleAndTask

logger = logging.getLogger(__name__)

# Longest image side sent to the LLM; OpenAI models scale larger images down anyway.
MAX_IMAGE_SIDE_PX = 2048

SCOPE_SHORT = {
    "1": "1",
    "2 (location-based)": "2lb",
    "2 (market-based)": "2mb",
    "2 (unspecified)": "2",
    "3": "3",
}

CANDIDATE_COLUMNS = [
    "scope", "scope_short", "year", "value_raw", "value", "unit_raw", "label_raw",
    "source_type", "source_id", "evidence",
    "value_in_evidence", "value_on_page", "evidence_on_page", "value_probability",
]


class EvidencedEmission(BaseModel):
    """One emission value found on a page, with where it came from."""
    scope: Literal["1", "2 (location-based)", "2 (market-based)", "2 (unspecified)", "3"] = Field(
        description="Scope of the value. Use '2 (location-based)' or '2 (market-based)' only "
                    "when the page states the method, otherwise '2 (unspecified)'. "
                    "'3' is the Scope 3 total only.")
    year: Optional[int] = Field(
        None, description="Reporting year of the value, e.g. 2022. null if it cannot be identified.")
    value_raw: str = Field(
        description="The number exactly as printed, with its separators, e.g. '14,284,105'.")
    unit_raw: Optional[str] = Field(
        None, description="The complete unit exactly as printed, including a multiplier from a "
                          "header, e.g. 'thousand tCO2e'. null if no unit is printed.")
    label_raw: Optional[str] = Field(
        None, description="The row label or phrase that names the value, as printed.")
    source_type: Literal["text", "table", "picture", "page_image"] = Field(
        description="Where the value was read: PAGE TEXT, a TABLE, a PICTURE or only the PAGE IMAGE.")
    source_id: Optional[str] = Field(
        None, description="Table id (e.g. 'T1') or picture id (e.g. 'P1'); null for text and page_image.")
    evidence: str = Field(
        description="Verbatim excerpt from this page that shows the value (see the evidence rule).")


class PageEmissions(BaseModel):
    """All emission values found on one page."""
    values: List[EvidencedEmission] = Field(description="Every value found on the page; may be empty.")


SYSTEM_PROMPT = (
    "You are a component inside a rule-bounded ESG information-extraction pipeline. "
    "You perform ONLY the bounded extraction task described. Never perform arithmetic, "
    "unit conversion, summation, or correction of numbers. Copy text verbatim. "
    "When something is unclear, use null instead of guessing. "
    "Respond with a SINGLE valid JSON object and nothing else."
)

RULES = """RULES
1. Report every Scope 1, Scope 2 and Scope 3 total emission value printed on this page for the whole company, for the years {min_year} to {max_year}.
2. Copy each number EXACTLY as printed into value_raw, keeping separators and decimals (e.g. "14,284,105" or "1.234,5"). Do not round, sum, convert, derive or correct anything.
3. Copy the COMPLETE unit EXACTLY as printed into unit_raw, including a multiplier from a table or column header (e.g. "thousand tCO2e", "t CO2-e", "kt CO2e"). Use null if no unit is printed.
4. Skip percentages, changes between years, intensity values (per revenue, per m2, per employee), targets and target baselines, offsets or compensated emissions, and values that combine scopes (e.g. Scope 1+2).
5. Scope 3: report only the Scope 3 total. Do not report individual Scope 3 categories.
6. Scope 2: use "2 (location-based)" or "2 (market-based)" only when the page states the method for that value; otherwise use "2 (unspecified)".
7. Take the year from the column header or the sentence. If the year cannot be identified, set year to null rather than guess.
8. label_raw: copy the row label or the phrase that names the value, as printed.
9. source_type and source_id:
   - "table" with the table id (e.g. "T1") when the value is in one of the TABLES,
   - "text" with null when it is in the PAGE TEXT,
   - "picture" with the picture id (e.g. "P1") when it is visible only in one of the PICTURES,
   - "page_image" with null when it is visible only in the PAGE IMAGE.
   Prefer text and tables. Use picture or page_image only when the value is not in the text or tables (e.g. a chart or a table printed as an image). The text and tables were extracted by software and can be misaligned: use the page image to check which row, column, year and unit a number belongs to.
10. evidence: copy it verbatim from this page; never paraphrase or summarize.
   - text: the sentence(s) containing the value, 100 to 400 characters;
   - table: the header row with the years on the first line and the full row containing the value on the second line, as they appear in the table;
   - picture or page_image: the labels, legend and axis text visible next to the value.
11. If the same value appears in more than one place on this page (e.g. in a sentence and in a table), report it once per place.
12. If the page has no such values, return {{"values": []}}."""


class PageEvidencePrompt:
    """Builds the per-page multimodal messages and parses the answers into candidate rows."""

    def __init__(self, prompt_params):
        role = prompt_params.prompt_role or PromptRoleAndTask.role
        kpi_definitions = prompt_params.prompt_KPI_definitions or PromptKpiDefinitions().definitions_string
        self.min_year = prompt_params.year_min if prompt_params.year_min is not None else 2010
        self.max_year = prompt_params.year_max if prompt_params.year_max is not None else 2024

        self.parser = PydanticOutputParser(output_cls=PageEmissions)
        self.instructions = (
            f"{role}\n{kpi_definitions}\n"
            f"{RULES.format(min_year=self.min_year, max_year=self.max_year)}\n\n"
            f"{self.parser.get_format_string(escape_json=False)}"
        )
        # Logged to config.json / MLflow like the other prompt classes.
        self.query = f"SYSTEM:\n{SYSTEM_PROMPT}\n\nUSER:\n{self.instructions}\n\n<page content and images>"

    def build_messages(self, parts, report_name: str, fallback_text: str = "") -> list[dict]:
        """Return OpenAI-style messages for one page.

        ``parts`` is a ``docling_page_extractor.PageParts``. When docling failed
        on the page, ``fallback_text`` (the pypdf page text) is sent instead.
        """
        page_text = parts.text if not parts.docling_failed else fallback_text
        sections = [
            self.instructions,
            f"REPORT: {report_name}, PAGE {parts.page_number}",
            "=== PAGE TEXT ===\n" + (page_text.strip() or "(no text extracted)"),
        ]
        for table in parts.tables:
            caption = f" (caption: {table.caption})" if table.caption else ""
            sections.append(f"=== TABLE {table.id}{caption} ===\n{table.markdown}")
        for picture in parts.pictures:
            caption = f" (caption: {picture.caption})" if picture.caption else ""
            inside = f"\nText found inside it: {picture.text_inside}" if picture.text_inside else ""
            sections.append(f"=== PICTURE {picture.id}{caption} ===\n"
                            f"Attached below as image \"PICTURE {picture.id}\".{inside}")
        if parts.page_image_path:
            sections.append("=== PAGE IMAGE ===\nThe whole page is attached below as image \"PAGE IMAGE\".")

        content = [{"type": "text", "text": "\n\n".join(sections)}]
        if parts.page_image_path:
            content.append({"type": "text", "text": "PAGE IMAGE"})
            content.append(_image_part(parts.page_image_path))
        for picture in parts.pictures:
            content.append({"type": "text", "text": f"PICTURE {picture.id}"})
            content.append(_image_part(picture.file))

        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]

    def process_llm_output(self, llm_output: dict, parts, pypdf_text: str = "") -> Tuple[pd.DataFrame, bool]:
        """Parse one page's answer into candidate rows with grounding flags.

        Returns ``(rows, ok)``. ``ok`` is False when the call failed or the answer
        was not valid JSON; then ``rows`` is empty.
        """
        raw = str((llm_output or {}).get("content", "") or "")
        logprobs = (llm_output or {}).get("logprobs")
        log_blocks = getattr(logprobs, "content", None) if logprobs is not None else None

        try:
            payload = json.loads(_strip_to_json_object(raw))
            entries = payload.get("values", []) if isinstance(payload, dict) else []
        except ValueError as e:
            logger.warning("Page %s: answer is not valid JSON: %s", parts.page_number, e)
            return pd.DataFrame(columns=CANDIDATE_COLUMNS), False

        rows = []
        for entry in entries:
            try:
                rows.append(EvidencedEmission(**entry).model_dump())
            except (ValidationError, TypeError) as e:
                logger.warning("Page %s: dropped invalid entry %s: %s", parts.page_number, entry, e)
        if not rows:
            return pd.DataFrame(columns=CANDIDATE_COLUMNS), True

        page_haystack = "\n".join(
            [parts.text or "", pypdf_text or ""] + [t.markdown for t in parts.tables])
        df = pd.DataFrame(rows)
        df["scope_short"] = df["scope"].map(SCOPE_SHORT)
        df["value"] = df["value_raw"].map(parse_reported_number)
        df["value_in_evidence"] = [value_occurs_in(v, e) for v, e in zip(df["value_raw"], df["evidence"])]
        df["value_on_page"] = df["value_raw"].map(lambda v: value_occurs_in(v, page_haystack))
        df["evidence_on_page"] = df["evidence"].map(lambda e: evidence_occurs_in(e, page_haystack))
        df["value_probability"] = df["value_raw"].map(
            lambda v: helpers.compute_value_confidence(v, log_blocks) if log_blocks else None)
        return df[CANDIDATE_COLUMNS], True


def parse_reported_number(value_raw) -> Optional[float]:
    """Parse a number as printed into a float, e.g. '14,284' -> 14284.0, '1.234,5' -> 1234.5.

    A lone comma followed by exactly three digits is read as a thousands
    separator (as in the rest of the pipeline); otherwise as a decimal comma.
    Returns None when there is no number.
    """
    if value_raw is None:
        return None
    s = unicodedata.normalize("NFKC", str(value_raw)).replace("−", "-").strip()
    negative = s.startswith("-")
    s = re.sub(r"[^\d.,]", "", s)
    if not re.search(r"\d", s):
        return None
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        groups = s.split(",")
        if len(groups) > 2 or len(groups[1]) == 3:
            s = s.replace(",", "")
        else:
            s = s.replace(",", ".")
    elif s.count(".") > 1:
        s = s.replace(".", "")
    try:
        value = float(s)
    except ValueError:
        return None
    return -value if negative else value


def normalize_for_match(text) -> str:
    """Lower-case and drop markdown/table formatting so texts can be compared."""
    s = unicodedata.normalize("NFKC", str(text or "")).lower()
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    s = re.sub(r"-{3,}", " ", s)          # markdown table separator rows
    s = re.sub(r"[|*_`#]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def value_occurs_in(value_raw, text) -> bool:
    """True when the printed number occurs in ``text`` as a whole number.

    '20' does not match inside '2020' or '1,205'. A plain digit string such as
    '14284' also matches the grouped forms '14,284', '14 284' and '14.284'.
    """
    value = normalize_for_match(value_raw)
    if not value or not re.search(r"\d", value):
        return False
    haystack = normalize_for_match(text)
    candidates = [value]
    if re.fullmatch(r"\d{4,}", value):
        head = value[: len(value) % 3 or 3]
        groups = [head] + [value[i:i + 3] for i in range(len(head), len(value), 3)]
        candidates += [sep.join(groups) for sep in (",", " ", ".")]
    return any(
        re.search(r"(?<!\d)(?<!\d[.,])" + re.escape(c) + r"(?!\d)(?![.,]\d)", haystack)
        for c in candidates)


def evidence_occurs_in(evidence, text) -> bool:
    """True when every line of the evidence occurs verbatim in ``text`` (after formatting is ignored)."""
    haystack = normalize_for_match(text)
    lines = [normalize_for_match(line) for line in str(evidence or "").splitlines()]
    lines = [line for line in lines if line]
    return bool(lines) and all(line in haystack for line in lines)


def _strip_to_json_object(raw: str) -> str:
    """Return the text from the first '{' to the last '}' (drops code fences and chatter)."""
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end < start:
        raise ValueError("no JSON object in the answer")
    return raw[start:end + 1]


def _image_part(path: str) -> dict:
    """Encode an image file as a base64 JPEG ``image_url`` content part."""
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((MAX_IMAGE_SIDE_PX, MAX_IMAGE_SIDE_PX))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{encoded}", "detail": "high"}}
