"""Parser-domain data structures.

These dataclasses are the typed interchange format between the low-level PDF
parser, the detection stages (header/footer, heading, paragraph), and the
persistence layer. They intentionally contain no database or framework
dependencies so parser functions stay pure and testable.
"""

from dataclasses import dataclass, field

BBox = tuple[float, float, float, float]


@dataclass
class TextBlock:
    """A positioned block of text (or an image placeholder) on a page."""

    block_index: int
    block_type: str  # "text" or "image"
    text: str
    bbox: BBox
    font_size: float
    font_name: str
    is_bold: bool
    line_count: int
    reading_order: int = 0
    # Detection annotations (populated by later stages).
    is_header_footer: bool = False
    is_heading: bool = False
    heading_level: int | None = None
    heading_confidence: float = 0.0
    is_probable_table: bool = False

    @property
    def x0(self) -> float:
        """Left coordinate."""
        return self.bbox[0]

    @property
    def y0(self) -> float:
        """Top coordinate."""
        return self.bbox[1]

    @property
    def x1(self) -> float:
        """Right coordinate."""
        return self.bbox[2]

    @property
    def y1(self) -> float:
        """Bottom coordinate."""
        return self.bbox[3]

    @property
    def center_x(self) -> float:
        """Horizontal center of the block."""
        return (self.bbox[0] + self.bbox[2]) / 2.0

    def to_dict(self) -> dict:
        """Serialize the block to a JSON-compatible dictionary."""
        return {
            "block_index": self.block_index,
            "block_type": self.block_type,
            "text": self.text,
            "bbox": list(self.bbox),
            "x0": self.bbox[0],
            "y0": self.bbox[1],
            "x1": self.bbox[2],
            "y1": self.bbox[3],
            "font_size": self.font_size,
            "font_name": self.font_name,
            "is_bold": self.is_bold,
            "line_count": self.line_count,
            "reading_order": self.reading_order,
            "is_header_footer": self.is_header_footer,
            "is_heading": self.is_heading,
            "is_probable_table": self.is_probable_table,
        }


@dataclass
class ParsedPage:
    """A single parsed PDF page with raw text and positioned blocks."""

    page_number: int
    width: float
    height: float
    raw_text: str
    blocks: list[TextBlock] = field(default_factory=list)


@dataclass
class ParsedDocument:
    """The full result of low-level PDF parsing."""

    page_count: int
    pages: list[ParsedPage] = field(default_factory=list)


@dataclass
class Heading:
    """A detected heading and its rule-based confidence."""

    text: str
    level: int
    page_number: int
    bbox: BBox
    font_size: float
    confidence: float


@dataclass
class DetectedParagraph:
    """A narrative paragraph associated with a page and section."""

    page_number: int
    paragraph_index: int
    section_title: str | None
    full_text: str
    token_count: int
    bbox: BBox
    font_metadata: dict


@dataclass
class AnalysisConfig:
    """Tunable thresholds for the detection pipeline (sourced from settings)."""

    header_region_ratio: float = 0.12
    footer_region_ratio: float = 0.12
    repeated_block_min_page_ratio: float = 0.50
    min_heading_font_ratio: float = 1.15
    max_heading_length: int = 160
    min_paragraph_length: int = 20


@dataclass
class AnalyzedPage:
    """A page after detection, ready for persistence."""

    page_number: int
    width: float
    height: float
    raw_text: str
    cleaned_text: str
    text_blocks: list[dict]


@dataclass
class StructuredDocument:
    """Detection output: analyzed pages plus ordered paragraphs."""

    pages: list[AnalyzedPage] = field(default_factory=list)
    paragraphs: list[DetectedParagraph] = field(default_factory=list)
