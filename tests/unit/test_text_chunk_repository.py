"""Unit tests for :class:`TextChunkRepository`."""

from uuid import uuid4

import pytest

from app.models.document import Document, ProcessingStatus
from app.models.page import Page
from app.models.paragraph import Paragraph
from app.models.text_chunk import TextChunk
from app.repositories.text_chunk_repository import TextChunkRepository


async def _seed(session, *, pages: int = 2, chunks_per_para: int = 2):
    document = Document(
        original_filename="r.pdf",
        stored_filename="r.pdf",
        file_path="/tmp/r.pdf",
        file_hash=uuid4().hex,
        mime_type="application/pdf",
        file_size=10,
        processing_status=ProcessingStatus.COMPLETED,
    )
    session.add(document)
    await session.flush()

    made: list[TextChunk] = []
    for page_num in range(1, pages + 1):
        page = Page(document_id=document.id, page_number=page_num, text_blocks_json=[])
        session.add(page)
        await session.flush()
        paragraph = Paragraph(
            document_id=document.id,
            page_id=page.id,
            section_title=f"Section {page_num}",
            paragraph_index=0,
            full_text="text",
            token_count=1,
        )
        session.add(paragraph)
        await session.flush()
        for ci in range(chunks_per_para):
            made.append(
                TextChunk(
                    document_id=document.id,
                    page_id=page.id,
                    paragraph_id=paragraph.id,
                    section_title=paragraph.section_title,
                    chunk_index=ci,
                    chunk_text=f"chunk {page_num}-{ci}",
                    search_text=f"chunk {page_num}-{ci}",
                    start_char=0,
                    end_char=5,
                    token_count=2,
                )
            )
    session.add_all(made)
    await session.commit()
    return document


@pytest.fixture()
def settings():
    from app.config import get_settings

    get_settings.cache_clear()
    return get_settings()


async def test_count_by_document(session_factory):
    async with session_factory() as session:
        document = await _seed(session, pages=2, chunks_per_para=2)
        repo = TextChunkRepository(session)
        assert await repo.count_by_document_id(document.id) == 4


async def test_list_ordering_and_pagination(session_factory):
    async with session_factory() as session:
        document = await _seed(session, pages=2, chunks_per_para=2)
        repo = TextChunkRepository(session)
        items, total = await repo.list_by_document_id(document.id, offset=0, limit=3)
        assert total == 4
        assert len(items) == 3
        # First chunk belongs to page 1.
        assert items[0].page.page_number == 1


async def test_list_filter_by_page_number(session_factory):
    async with session_factory() as session:
        document = await _seed(session, pages=2, chunks_per_para=2)
        repo = TextChunkRepository(session)
        items, total = await repo.list_by_document_id(
            document.id, offset=0, limit=10, page_number=2
        )
        assert total == 2
        assert all(c.page.page_number == 2 for c in items)


async def test_delete_by_document_id(session_factory):
    async with session_factory() as session:
        document = await _seed(session)
        repo = TextChunkRepository(session)
        await repo.delete_by_document_id(document.id)
        await session.commit()
        assert await repo.count_by_document_id(document.id) == 0


async def test_get_by_id_missing(session_factory):
    async with session_factory() as session:
        repo = TextChunkRepository(session)
        assert await repo.get_by_id(uuid4()) is None
