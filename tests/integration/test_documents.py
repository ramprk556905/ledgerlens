"""Integration tests for the document management API."""

from uuid import uuid4

UPLOAD_URL = "/api/v1/documents/upload"
LIST_URL = "/api/v1/documents"


async def _upload(
    client,
    content: bytes,
    filename: str = "report.pdf",
    content_type: str = "application/pdf",
):
    """Helper to POST a file to the upload endpoint."""
    return await client.post(UPLOAD_URL, files={"file": (filename, content, content_type)})


async def test_upload_success_returns_201(api_client, pdf_bytes):
    """A valid PDF upload should return 201 with the expected payload."""
    response = await _upload(api_client, pdf_bytes, filename="company-2025-10k.pdf")
    assert response.status_code == 201
    body = response.json()
    assert body["original_filename"] == "company-2025-10k.pdf"
    assert body["processing_status"] == "uploaded"
    assert body["file_size"] == len(pdf_bytes)
    assert "id" in body
    assert "created_at" in body


async def test_duplicate_upload_returns_409(api_client, pdf_bytes):
    """Uploading the same content twice should return 409 DUPLICATE_DOCUMENT."""
    await _upload(api_client, pdf_bytes, filename="a.pdf")
    response = await _upload(api_client, pdf_bytes, filename="b.pdf")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "DUPLICATE_DOCUMENT"


async def test_invalid_extension_returns_400(api_client, pdf_bytes):
    """A non-PDF extension should return 400 INVALID_FILE_TYPE."""
    response = await _upload(api_client, pdf_bytes, filename="notes.txt")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_FILE_TYPE"


async def test_invalid_mime_returns_415(api_client, pdf_bytes):
    """A wrong MIME type should return 415 INVALID_FILE_TYPE."""
    response = await _upload(api_client, pdf_bytes, filename="a.pdf", content_type="text/plain")
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "INVALID_FILE_TYPE"


async def test_invalid_signature_returns_400(api_client):
    """Content without the %PDF signature should return 400."""
    response = await _upload(api_client, b"NOTAPDFcontent", filename="a.pdf")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_PDF_SIGNATURE"


async def test_empty_file_returns_400(api_client):
    """An empty file should return 400 EMPTY_FILE."""
    response = await _upload(api_client, b"", filename="a.pdf")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "EMPTY_FILE"


async def test_oversized_file_returns_413(api_client, monkeypatch, pdf_bytes):
    """A file exceeding the configured maximum should return 413."""
    from app.config import get_settings

    monkeypatch.setattr(type(get_settings()), "max_upload_size_bytes", 5, raising=False)
    response = await _upload(api_client, pdf_bytes, filename="big.pdf")
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "FILE_TOO_LARGE"


async def test_list_documents_pagination(api_client):
    """Listing should support pagination and report totals correctly."""
    for index in range(3):
        content = b"%PDF-1.4 unique-" + str(index).encode()
        await _upload(api_client, content, filename=f"d{index}.pdf")

    response = await api_client.get(f"{LIST_URL}?page=1&page_size=2")
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 3
    assert body["page"] == 1
    assert body["page_size"] == 2
    assert body["pages"] == 2
    assert len(body["items"]) == 2


async def test_list_documents_status_filter(api_client, pdf_bytes):
    """Filtering by processing status should narrow results."""
    await _upload(api_client, pdf_bytes, filename="a.pdf")

    uploaded = await api_client.get(f"{LIST_URL}?status=uploaded")
    completed = await api_client.get(f"{LIST_URL}?status=completed")

    assert uploaded.json()["total"] == 1
    assert completed.json()["total"] == 0


async def test_list_documents_filename_search(api_client):
    """Filename search should match on a case-insensitive substring."""
    await _upload(api_client, b"%PDF-1.4 annual", filename="annual_report.pdf")
    await _upload(api_client, b"%PDF-1.4 risk", filename="risk_factors.pdf")

    response = await api_client.get(f"{LIST_URL}?filename=annual")
    body = response.json()
    assert body["total"] == 1
    assert "annual" in body["items"][0]["original_filename"]


async def test_get_document_details(api_client, pdf_bytes):
    """Fetching an existing document should return full details."""
    upload = await _upload(api_client, pdf_bytes, filename="details.pdf")
    document_id = upload.json()["id"]

    response = await api_client.get(f"{LIST_URL}/{document_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == document_id
    assert body["file_hash"]
    assert body["mime_type"] == "application/pdf"


async def test_get_unknown_document_returns_404(api_client):
    """An unknown UUID should return 404 DOCUMENT_NOT_FOUND."""
    response = await api_client.get(f"{LIST_URL}/{uuid4()}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"


async def test_get_document_invalid_uuid_returns_422(api_client):
    """A malformed UUID path parameter should fail validation with 422."""
    response = await api_client.get(f"{LIST_URL}/not-a-uuid")
    assert response.status_code == 422


async def test_delete_document_returns_204_and_removes_it(api_client, pdf_bytes):
    """Deleting a document should return 204 and make it unavailable afterward."""
    upload = await _upload(api_client, pdf_bytes, filename="to-delete.pdf")
    document_id = upload.json()["id"]

    response = await api_client.delete(f"{LIST_URL}/{document_id}")
    assert response.status_code == 204
    assert response.content == b""

    follow_up = await api_client.get(f"{LIST_URL}/{document_id}")
    assert follow_up.status_code == 404


async def test_delete_document_allows_reupload(api_client, pdf_bytes):
    """After deleting a document, uploading the same file again should succeed."""
    first = await _upload(api_client, pdf_bytes, filename="original.pdf")
    document_id = first.json()["id"]

    await api_client.delete(f"{LIST_URL}/{document_id}")

    reupload = await _upload(api_client, pdf_bytes, filename="original.pdf")
    assert reupload.status_code == 201
    assert reupload.json()["id"] != document_id


async def test_delete_unknown_document_returns_404(api_client):
    """Deleting an unknown UUID should return 404 DOCUMENT_NOT_FOUND."""
    response = await api_client.delete(f"{LIST_URL}/{uuid4()}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "DOCUMENT_NOT_FOUND"
