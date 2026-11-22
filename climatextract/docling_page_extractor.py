"""Split selected PDF pages into text, tables, pictures and a full page image with docling.

Used only when ``scope3trace_mode`` is on. Each page is converted once and its
parts are cached under ``data/processed/docling_pages/<report>/page_<n>/``:

- ``page.png``: the whole page rendered as an image
- ``text.md``: the page text (headings, paragraphs, list items, footnotes)
- ``table_<k>.md``: each table as markdown
- ``picture_<k>.png``: each picture crop (tiny ones such as logos are skipped)
- ``manifest.json``: what the folder holds; a page with a manifest is not converted again
"""
import asyncio
import json
import logging
import os
from dataclasses import dataclass, field, asdict
from typing import List, Optional

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = os.path.join("data", "processed", "docling_pages")
# Picture crops smaller than this (in pixels, at ``images_scale``) on either side
# are skipped. They are mostly logos and icons.
MIN_PICTURE_SIDE_PX = 150
_TEXT_LABELS_AS_HEADING = {"title", "section_header"}


@dataclass
class TablePart:
    """One table on a page."""
    id: str
    caption: str
    markdown: str
    file: str


@dataclass
class PicturePart:
    """One picture crop on a page."""
    id: str
    caption: str
    text_inside: str
    file: str


@dataclass
class PageParts:
    """Docling parts of one PDF page.

    ``page_number`` is 1-based (``Page.page_index + 1``). Paths are relative to
    the current directory, which the pipeline sets to the project root.
    """
    page_number: int
    text: str = ""
    tables: List[TablePart] = field(default_factory=list)
    pictures: List[PicturePart] = field(default_factory=list)
    page_image_path: Optional[str] = None
    artifacts_dir: Optional[str] = None
    docling_failed: bool = False

    def to_manifest(self) -> dict:
        """Return a JSON-serializable dict (the page text lives in ``text.md``)."""
        d = asdict(self)
        d.pop("text")
        return d

    @classmethod
    def from_manifest(cls, manifest: dict, text: str) -> "PageParts":
        """Rebuild parts from a cached ``manifest.json`` and ``text.md``."""
        return cls(
            page_number=manifest["page_number"],
            text=text,
            tables=[TablePart(**t) for t in manifest.get("tables", [])],
            pictures=[PicturePart(**p) for p in manifest.get("pictures", [])],
            page_image_path=manifest.get("page_image_path"),
            artifacts_dir=manifest.get("artifacts_dir"),
            docling_failed=False,
        )


class DoclingPageExtractor:
    """Converts single PDF pages with docling and caches their parts on disk."""

    def __init__(self, cache_dir: str = DEFAULT_CACHE_DIR, images_scale: float = 2.0):
        self.cache_dir = cache_dir
        self.images_scale = images_scale
        self._converter = None
        # Docling is CPU/GPU heavy and not documented as thread-safe:
        # convert one page at a time, off the event loop.
        self._lock = asyncio.Lock()

    async def extract_pages(self, filename: str, page_numbers: List[int]) -> List[PageParts]:
        """Return the parts of each page (1-based numbers), in the given order.

        Cached pages are read from disk; the others are converted with docling in a
        worker thread, so LLM calls for other PDFs keep running meanwhile.
        """
        results = []
        for page_number in page_numbers:
            cached = self._load_cached(filename, page_number)
            if cached is not None:
                results.append(cached)
                continue
            async with self._lock:
                parts = await asyncio.to_thread(self._convert_page, filename, page_number)
            results.append(parts)
        return results

    def page_dir(self, filename: str, page_number: int) -> str:
        """Cache folder of one page."""
        report_name = os.path.splitext(os.path.basename(filename))[0]
        return os.path.join(self.cache_dir, report_name, f"page_{page_number}")

    def _load_cached(self, filename: str, page_number: int) -> Optional[PageParts]:
        page_dir = self.page_dir(filename, page_number)
        manifest_path = os.path.join(page_dir, "manifest.json")
        if not os.path.exists(manifest_path):
            return None
        try:
            with open(manifest_path, encoding="utf-8") as f:
                manifest = json.load(f)
            text_path = os.path.join(page_dir, "text.md")
            text = ""
            if os.path.exists(text_path):
                with open(text_path, encoding="utf-8") as f:
                    text = f.read()
            return PageParts.from_manifest(manifest, text)
        except (OSError, ValueError, TypeError, KeyError) as e:
            logger.warning("Ignoring broken docling cache %s: %s", page_dir, e)
            return None

    def _get_converter(self):
        if self._converter is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption

            options = PdfPipelineOptions(
                generate_page_images=True,
                generate_picture_images=True,
                images_scale=self.images_scale,
            )
            self._converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
        return self._converter

    def _convert_page(self, filename: str, page_number: int) -> PageParts:
        """Convert one page with docling and write its parts to the cache folder."""
        try:
            result = self._get_converter().convert(filename, page_range=(page_number, page_number))
            parts = self._split_document(result.document, page_number,
                                         self.page_dir(filename, page_number))
        except Exception as e:  # docling raises many backend-specific errors
            logger.warning("Docling failed on %s page %s: %s", filename, page_number, e)
            return PageParts(page_number=page_number, docling_failed=True)
        return parts

    @staticmethod
    def _split_document(doc, page_number: int, page_dir: str) -> PageParts:
        """Turn a one-page DoclingDocument into ``PageParts`` and save the files."""
        from docling_core.types.doc import PictureItem, TableItem, TextItem

        os.makedirs(page_dir, exist_ok=True)
        parts = PageParts(page_number=page_number, artifacts_dir=page_dir)

        page = doc.pages.get(page_number)
        if page is not None and page.image is not None and page.image.pil_image is not None:
            parts.page_image_path = os.path.join(page_dir, "page.png")
            page.image.pil_image.save(parts.page_image_path)

        text_lines = []
        # Items nested under a picture (deeper level) are text inside that picture,
        # e.g. chart labels. ``current_picture`` is None for a skipped tiny picture.
        inside_picture_level = None
        current_picture = None
        for item, level in doc.iterate_items(traverse_pictures=True):
            if inside_picture_level is not None and level > inside_picture_level:
                text = (getattr(item, "text", "") or "").strip()
                if current_picture is not None and text:
                    current_picture.text_inside = (current_picture.text_inside + "\n" + text).strip()
                continue
            inside_picture_level = None
            current_picture = None

            if isinstance(item, TableItem):
                k = len(parts.tables) + 1
                table_file = os.path.join(page_dir, f"table_{k}.md")
                markdown = item.export_to_markdown(doc)
                with open(table_file, "w", encoding="utf-8") as f:
                    f.write(markdown)
                parts.tables.append(TablePart(
                    id=f"T{k}", caption=item.caption_text(doc) or "",
                    markdown=markdown, file=table_file))
            elif isinstance(item, PictureItem):
                inside_picture_level = level
                image = item.get_image(doc)
                if image is None or min(image.size) < MIN_PICTURE_SIDE_PX:
                    continue
                k = len(parts.pictures) + 1
                picture_file = os.path.join(page_dir, f"picture_{k}.png")
                image.save(picture_file)
                current_picture = PicturePart(
                    id=f"P{k}", caption=item.caption_text(doc) or "",
                    text_inside="", file=picture_file)
                parts.pictures.append(current_picture)
            elif isinstance(item, TextItem):
                text = (item.text or "").strip()
                if not text:
                    continue
                label = item.label.value if hasattr(item.label, "value") else str(item.label)
                if label in _TEXT_LABELS_AS_HEADING:
                    text_lines.append(f"## {text}")
                elif label == "list_item":
                    text_lines.append(f"- {text}")
                else:
                    text_lines.append(text)

        parts.text = "\n\n".join(text_lines)
        with open(os.path.join(page_dir, "text.md"), "w", encoding="utf-8") as f:
            f.write(parts.text)
        with open(os.path.join(page_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(parts.to_manifest(), f, indent=2, ensure_ascii=False)
        return parts
