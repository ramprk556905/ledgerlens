# LedgerLens — Financial Document Intelligence System

## 1. Project Overview

LedgerLens is an AI-powered financial document reader designed to accurately process complex reports such as:

* 10-K filings
* 10-Q filings
* Annual reports
* Earnings reports
* Financial statements
* Investor presentations

Traditional document-based AI systems often convert an entire PDF into plain text. This process destroys table structure, separates important values from their headers, and produces inaccurate answers.

LedgerLens solves this by processing document content differently based on its type:

* Paragraphs are stored as context-preserving text chunks.
* Tables are extracted, summarized, and stored separately.
* Search combines keyword-based retrieval and semantic retrieval.
* The answer-generation system receives both the matched content and its full surrounding context.

---

# 2. Main Objectives

The system must:

1. Upload and process financial PDF documents.
2. Extract normal text, headings, tables, and page metadata.
3. Preserve tables instead of flattening them into meaningless text.
4. Store tables separately from normal text chunks.
5. Generate table summaries for easier retrieval.
6. Split text into small searchable chunks.
7. Preserve the full paragraph or section for answer generation.
8. Perform hybrid retrieval using:

   * Keyword search
   * Semantic vector search
9. Re-rank retrieved results based on relevance.
10. Generate answers using retrieved paragraphs and tables.
11. Include page-level citations in the final answer.
12. Avoid answering questions when the required information is not available.

---

# 3. Recommended Technology Stack

## Backend

* Python 3.11+
* FastAPI
* SQLAlchemy
* Pydantic
* Alembic
* Uvicorn

## Database

* PostgreSQL
* pgvector extension

## Document Processing

* PyMuPDF
* pdfplumber
* Camelot
* Tabula-py as an optional fallback
* Pandas

## Search

* PostgreSQL full-text search or BM25
* pgvector for semantic search
* Sentence Transformers or an embedding API

## AI Integration

Choose one:

* OpenAI API
* Gemini API
* Anthropic API
* Ollama for local models

## Background Processing

Initial version:

* FastAPI background tasks

Production version:

* Celery
* Redis

Redis is optional and should only be added when background processing becomes necessary.

## Testing

* Pytest
* HTTPX
* Pytest-asyncio

## Development Tools

* Git
* GitHub
* Docker
* Docker Compose
* Ruff
* Black
* MyPy

---

# 4. High-Level Architecture

```text
                     ┌──────────────────────┐
                     │      PDF Upload      │
                     └──────────┬───────────┘
                                │
                                ▼
                     ┌──────────────────────┐
                     │ Document Validation  │
                     └──────────┬───────────┘
                                │
                                ▼
                     ┌──────────────────────┐
                     │   PDF Page Parser    │
                     └──────────┬───────────┘
                                │
              ┌─────────────────┴─────────────────┐
              │                                   │
              ▼                                   ▼
    ┌─────────────────────┐             ┌─────────────────────┐
    │   Text Extraction   │             │  Table Extraction   │
    └──────────┬──────────┘             └──────────┬──────────┘
               │                                   │
               ▼                                   ▼
    ┌─────────────────────┐             ┌─────────────────────┐
    │ Paragraph Detection │             │ Table Normalization │
    └──────────┬──────────┘             └──────────┬──────────┘
               │                                   │
               ▼                                   ▼
    ┌─────────────────────┐             ┌─────────────────────┐
    │ Searchable Chunks   │             │ Table Summaries     │
    └──────────┬──────────┘             └──────────┬──────────┘
               │                                   │
               └─────────────────┬─────────────────┘
                                 │
                                 ▼
                     ┌──────────────────────┐
                     │ Embedding Generation │
                     └──────────┬───────────┘
                                │
                                ▼
                     ┌──────────────────────┐
                     │ PostgreSQL + Vector  │
                     └──────────┬───────────┘
                                │
                                ▼
                     ┌──────────────────────┐
                     │    Hybrid Search     │
                     └──────────┬───────────┘
                                │
                                ▼
                     ┌──────────────────────┐
                     │      Re-ranking      │
                     └──────────┬───────────┘
                                │
                                ▼
                     ┌──────────────────────┐
                     │   Answer Generator   │
                     └──────────────────────┘
```

---

# 5. Core Processing Strategy

## 5.1 Text Processing

Text should not be split using only fixed character counts.

The processing pipeline should:

1. Detect pages.
2. Detect headings.
3. Detect paragraphs.
4. Store the complete paragraph.
5. Create smaller searchable chunks from the paragraph.
6. Link every small chunk to its original full paragraph.

Example:

```text
Full paragraph:
Revenue increased by 18% in 2025, primarily because of higher subscription
sales in North America and Europe. Operating expenses also increased due to
additional hiring and cloud infrastructure investment.
```

Search chunks:

```text
Chunk 1:
Revenue increased by 18% in 2025.

Chunk 2:
Higher subscription sales in North America and Europe.

Chunk 3:
Operating expenses increased because of hiring and cloud infrastructure.
```

Each chunk must contain a `paragraph_id`.

When a chunk matches a user query, the complete paragraph must be sent to the language model.

---

## 5.2 Table Processing

Tables must not be stored only as flattened text.

For each table, store:

* Table title
* Column headers
* Row labels
* Structured JSON representation
* Markdown representation
* Plain-text summary
* Page number
* Bounding box, when available
* Document ID
* Section title

Example table:

| Year | Revenue | Net Income |
| ---- | ------: | ---------: |
| 2024 |   12.4B |       2.1B |
| 2025 |   14.6B |       2.8B |

Structured JSON:

```json
{
  "headers": ["Year", "Revenue", "Net Income"],
  "rows": [
    ["2024", "12.4B", "2.1B"],
    ["2025", "14.6B", "2.8B"]
  ]
}
```

Generated summary:

```text
The table compares revenue and net income for 2024 and 2025.
Revenue increased from 12.4 billion to 14.6 billion.
Net income increased from 2.1 billion to 2.8 billion.
```

Search should run against:

* Table title
* Table summary
* Headers
* Row labels
* Selected table values

The full structured table should be provided to the language model when the table result is selected.

---

# 6. Suggested Folder Structure

```text
ledgerlens/
│
├── app/
│   ├── main.py
│   ├── config.py
│   ├── dependencies.py
│   │
│   ├── api/
│   │   ├── routes/
│   │   │   ├── documents.py
│   │   │   ├── search.py
│   │   │   ├── questions.py
│   │   │   └── health.py
│   │   └── router.py
│   │
│   ├── core/
│   │   ├── logging.py
│   │   ├── security.py
│   │   └── exceptions.py
│   │
│   ├── database/
│   │   ├── base.py
│   │   ├── session.py
│   │   └── migrations/
│   │
│   ├── models/
│   │   ├── document.py
│   │   ├── page.py
│   │   ├── paragraph.py
│   │   ├── text_chunk.py
│   │   ├── table.py
│   │   ├── table_summary.py
│   │   └── query_log.py
│   │
│   ├── schemas/
│   │   ├── document.py
│   │   ├── search.py
│   │   ├── question.py
│   │   └── table.py
│   │
│   ├── repositories/
│   │   ├── document_repository.py
│   │   ├── paragraph_repository.py
│   │   ├── table_repository.py
│   │   └── search_repository.py
│   │
│   ├── services/
│   │   ├── document_service.py
│   │   ├── ingestion_service.py
│   │   ├── embedding_service.py
│   │   ├── search_service.py
│   │   ├── reranking_service.py
│   │   └── answer_service.py
│   │
│   ├── parsers/
│   │   ├── pdf_parser.py
│   │   ├── text_extractor.py
│   │   ├── paragraph_detector.py
│   │   ├── heading_detector.py
│   │   ├── table_extractor.py
│   │   └── table_normalizer.py
│   │
│   ├── retrieval/
│   │   ├── keyword_search.py
│   │   ├── semantic_search.py
│   │   ├── hybrid_search.py
│   │   └── result_merger.py
│   │
│   ├── prompts/
│   │   ├── answer_prompt.py
│   │   ├── table_summary_prompt.py
│   │   └── query_expansion_prompt.py
│   │
│   └── utils/
│       ├── file_utils.py
│       ├── text_utils.py
│       ├── hashing.py
│       └── token_utils.py
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── fixtures/
│   └── sample_documents/
│
├── uploads/
├── scripts/
│   ├── initialize_database.py
│   ├── ingest_document.py
│   └── evaluate_search.py
│
├── alembic/
├── .env.example
├── .gitignore
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── requirements.txt
├── README.md
└── PROJECT_PLAN.md
```

---

# 7. Database Design

## 7.1 Documents Table

```text
documents
---------
id
filename
original_filename
file_path
file_hash
mime_type
file_size
total_pages
document_type
company_name
reporting_period
fiscal_year
processing_status
processing_error
created_at
updated_at
```

Possible processing statuses:

```text
uploaded
processing
completed
failed
```

---

## 7.2 Pages Table

```text
pages
-----
id
document_id
page_number
raw_text
width
height
created_at
```

---

## 7.3 Paragraphs Table

```text
paragraphs
----------
id
document_id
page_id
section_title
paragraph_index
full_text
token_count
created_at
```

This table stores the complete paragraph.

---

## 7.4 Text Chunks Table

```text
text_chunks
-----------
id
document_id
page_id
paragraph_id
chunk_index
chunk_text
search_text
embedding
token_count
created_at
```

Each chunk links back to the original paragraph.

---

## 7.5 Tables Table

```text
tables
------
id
document_id
page_id
section_title
table_index
table_title
headers_json
rows_json
markdown_content
raw_text
bounding_box_json
created_at
```

---

## 7.6 Table Summaries Table

```text
table_summaries
---------------
id
table_id
summary_text
search_text
embedding
created_at
```

---

## 7.7 Query Logs Table

```text
query_logs
----------
id
document_id
question
generated_answer
retrieved_result_ids
response_time_ms
created_at
```

---

# 8. API Design

## 8.1 Health Check

```http
GET /api/v1/health
```

Response:

```json
{
  "status": "healthy"
}
```

---

## 8.2 Upload Document

```http
POST /api/v1/documents/upload
```

Input:

```text
multipart/form-data
file: PDF document
```

Response:

```json
{
  "document_id": "uuid",
  "filename": "company-2025-10k.pdf",
  "status": "uploaded"
}
```

Validation rules:

* Accept PDF files only.
* Reject empty files.
* Set a maximum upload size.
* Generate a file hash.
* Reject duplicate documents using the file hash.

---

## 8.3 Process Document

```http
POST /api/v1/documents/{document_id}/process
```

Response:

```json
{
  "document_id": "uuid",
  "status": "processing"
}
```

---

## 8.4 Get Document Details

```http
GET /api/v1/documents/{document_id}
```

Response:

```json
{
  "id": "uuid",
  "filename": "company-2025-10k.pdf",
  "total_pages": 120,
  "processing_status": "completed",
  "paragraph_count": 824,
  "table_count": 96
}
```

---

## 8.5 List Documents

```http
GET /api/v1/documents
```

Support:

* Pagination
* Status filtering
* Filename search
* Document type filtering

---

## 8.6 Search Document

```http
POST /api/v1/search
```

Request:

```json
{
  "document_id": "uuid",
  "query": "What was the revenue growth in 2025?",
  "top_k": 10
}
```

Response:

```json
{
  "query": "What was the revenue growth in 2025?",
  "results": [
    {
      "result_type": "table",
      "page_number": 48,
      "score": 0.91,
      "content": "Revenue increased from..."
    },
    {
      "result_type": "paragraph",
      "page_number": 51,
      "score": 0.85,
      "content": "The company experienced..."
    }
  ]
}
```

---

## 8.7 Ask Question

```http
POST /api/v1/questions
```

Request:

```json
{
  "document_id": "uuid",
  "question": "How did revenue and net income change in 2025?"
}
```

Response:

```json
{
  "answer": "Revenue increased from...",
  "citations": [
    {
      "page_number": 48,
      "source_type": "table",
      "source_id": "uuid"
    },
    {
      "page_number": 51,
      "source_type": "paragraph",
      "source_id": "uuid"
    }
  ],
  "confidence": 0.87
}
```

---

## 8.8 Retrieve Table

```http
GET /api/v1/documents/{document_id}/tables/{table_id}
```

Response:

```json
{
  "title": "Consolidated Statements of Operations",
  "page_number": 48,
  "headers": ["Year", "Revenue", "Net Income"],
  "rows": [
    ["2024", "12.4B", "2.1B"],
    ["2025", "14.6B", "2.8B"]
  ],
  "summary": "Revenue and net income increased in 2025."
}
```

---

# 9. Document Ingestion Pipeline

## Step 1: Validate the File

Check:

* File extension
* MIME type
* File size
* PDF readability
* Duplicate file hash
* Password protection

Return a clear error when the PDF cannot be processed.

---

## Step 2: Store Document Metadata

Create a document database record.

Initial status:

```text
uploaded
```

---

## Step 3: Parse PDF Pages

For every page:

1. Extract page dimensions.
2. Extract raw text.
3. Extract text blocks with coordinates.
4. Detect tables.
5. Record page metadata.

---

## Step 4: Detect Headings and Sections

Use text size, font weight, spacing, and numbering patterns.

Common financial report sections include:

* Business
* Risk Factors
* Management Discussion and Analysis
* Financial Statements
* Notes to Financial Statements
* Revenue
* Operating Expenses
* Cash Flow
* Liquidity
* Debt

Store the nearest section heading with each paragraph and table.

---

## Step 5: Detect Paragraphs

Paragraph boundaries can be identified using:

* Vertical spacing
* Line indentation
* Font consistency
* Sentence endings
* Page layout coordinates
* Heading transitions

Avoid joining:

* Headers
* Footers
* Page numbers
* Table values
* Captions
* Separate columns

---

## Step 6: Create Searchable Text Chunks

Recommended chunk settings:

```text
Target size: 150–300 tokens
Overlap: 30–50 tokens
Maximum size: 400 tokens
```

Every chunk must link to:

* Document
* Page
* Paragraph
* Section

---

## Step 7: Extract Tables

Use a layered extraction strategy.

Primary approach:

```text
pdfplumber
```

Fallback approach:

```text
Camelot lattice mode
Camelot stream mode
```

Optional fallback:

```text
Tabula
```

For each detected table:

1. Extract headers.
2. Extract rows.
3. Remove empty rows and columns.
4. Merge multiline cells.
5. Normalize spaces.
6. Preserve units.
7. Preserve negative values.
8. Preserve percentage symbols.
9. Preserve year labels.
10. Store structured JSON.

---

## Step 8: Generate Table Summaries

The table-summary prompt should describe:

* What the table represents
* Important rows and columns
* Time periods
* Major increases or decreases
* Important totals
* Units such as millions or billions

The summary must not invent values.

---

## Step 9: Generate Embeddings

Generate embeddings for:

* Text chunks
* Table summaries

Do not embed full large tables directly unless they are small.

For tables, embed a combined search representation:

```text
Table title
Section title
Column headers
Important row labels
Generated summary
```

---

## Step 10: Mark Processing as Completed

Store:

* Number of pages
* Number of paragraphs
* Number of chunks
* Number of tables
* Processing duration

Final status:

```text
completed
```

On failure:

```text
failed
```

Store the failure reason.

---

# 10. Hybrid Search Design

Hybrid search should combine keyword relevance and semantic relevance.

## 10.1 Keyword Search

Keyword search is useful for:

* Exact company names
* Exact financial terms
* Years
* Percentages
* Table labels
* Accounting terminology

Examples:

```text
net income
2025 revenue
operating margin
cash and cash equivalents
```

Use:

* PostgreSQL full-text search
* BM25 implementation

---

## 10.2 Semantic Search

Semantic search is useful when the query uses different wording.

Example:

```text
User query:
How profitable was the company?

Document wording:
Net income and operating margin improved significantly.
```

The semantic search system should identify the relationship.

---

## 10.3 Score Combination

Normalize both search scores between 0 and 1.

Example formula:

```text
hybrid_score =
    semantic_score * 0.60 +
    keyword_score * 0.40
```

For number-heavy queries, keyword search can receive more weight.

Example:

```text
semantic_score * 0.40 +
keyword_score * 0.60
```

---

## 10.4 Result Type Balancing

Retrieve results independently.

Example:

```text
Top 10 text chunks
Top 5 tables
```

Merge and re-rank the combined results.

Do not allow all results to come from only one source type unless clearly relevant.

---

# 11. Query Analysis

Before searching, classify the user question.

Possible query types:

```text
narrative
table_lookup
comparison
calculation
trend
definition
risk_analysis
summary
```

Examples:

```text
"What risks did the company identify?"
Type: narrative

"What was revenue in 2025?"
Type: table_lookup

"Compare 2024 and 2025 net income."
Type: comparison

"What was the revenue growth percentage?"
Type: calculation
```

Search weights and retrieval strategy should change based on the query type.

---

# 12. Re-ranking Strategy

Initial retrieval may return 15–20 results.

Re-rank results using one of these options:

* Cross-encoder model
* LLM-based relevance scoring
* Weighted rule-based ranking

Recommended first version:

```text
Final score =
    hybrid search score
    + section match score
    + page proximity score
    + result type score
```

Possible bonuses:

```text
Exact year match: +0.10
Exact financial term match: +0.10
Table result for numeric query: +0.15
Same section as top result: +0.05
```

---

# 13. Answer Generation

The language model should receive:

* User question
* Full matched paragraphs
* Complete matched tables
* Document title
* Page numbers
* Section names

The model must:

1. Answer only using retrieved evidence.
2. Cite page numbers.
3. Preserve financial units.
4. Avoid changing signs or decimal values.
5. Distinguish millions from billions.
6. State when the answer is unavailable.
7. Explain calculations.
8. Avoid unsupported financial advice.

---

# 14. Suggested Answer Prompt

```text
You are a financial document analysis assistant.

Answer the user's question using only the supplied document context.

Rules:

1. Do not use outside knowledge.
2. Do not invent missing values.
3. Preserve all numbers, units, dates, percentages, and negative signs.
4. When using a table, carefully match each value to the correct row and column.
5. Cite the relevant page number after every important claim.
6. If the answer cannot be found in the context, say:
   "The provided document does not contain enough information to answer this question."
7. For comparisons, clearly state the starting value, ending value, and change.
8. For calculations, show the formula used.
9. Distinguish reported facts from your interpretation.

User question:
{question}

Document context:
{context}
```

---

# 15. Calculation Handling

Financial questions frequently require calculations.

Examples:

* Growth percentage
* Profit margin
* Year-over-year change
* Debt-to-equity ratio
* Percentage contribution

Calculations should be performed by application code when possible, rather than relying only on the language model.

Example:

```text
Revenue growth =
(Current revenue - Previous revenue) / Previous revenue × 100
```

The answer should show:

```text
Revenue growth =
(14.6B - 12.4B) / 12.4B × 100
= 17.74%
```

---

# 16. Error Handling

Create consistent error responses.

Example:

```json
{
  "error": {
    "code": "DOCUMENT_PROCESSING_FAILED",
    "message": "The document could not be processed.",
    "details": "No readable text or tables were detected."
  }
}
```

Required error types:

```text
INVALID_FILE_TYPE
FILE_TOO_LARGE
DUPLICATE_DOCUMENT
ENCRYPTED_PDF
CORRUPTED_PDF
DOCUMENT_NOT_FOUND
DOCUMENT_NOT_PROCESSED
TABLE_EXTRACTION_FAILED
EMBEDDING_GENERATION_FAILED
SEARCH_FAILED
ANSWER_GENERATION_FAILED
```

---

# 17. Security Requirements

Implement:

* File-type validation
* File-size restrictions
* Safe generated filenames
* Environment variables for API keys
* SQL injection protection through SQLAlchemy
* Rate limiting
* Input length validation
* Secure error messages
* Upload directory isolation
* Logging without exposing secret keys

Do not commit `.env` files.

---

# 18. Testing Plan

## 18.1 Unit Tests

Test:

* File validation
* Hash generation
* Paragraph detection
* Chunk generation
* Table normalization
* Search score calculation
* Result merging
* Citation formatting
* Financial calculation functions

---

## 18.2 Integration Tests

Test:

* Uploading a PDF
* Processing a PDF
* Storing pages
* Storing paragraphs
* Storing tables
* Creating embeddings
* Performing hybrid search
* Asking questions
* Returning citations

---

## 18.3 Table Extraction Tests

Include sample tables with:

* Merged cells
* Multiline headers
* Negative numbers
* Percentages
* Currency symbols
* Missing values
* Multiple years
* Footnotes
* Tables split across pages

---

## 18.4 Retrieval Evaluation

Create a test dataset:

```json
[
  {
    "question": "What was revenue in 2025?",
    "expected_page": 48,
    "expected_source_type": "table"
  },
  {
    "question": "What were the main business risks?",
    "expected_page": 21,
    "expected_source_type": "paragraph"
  }
]
```

Measure:

* Recall@5
* Recall@10
* Mean Reciprocal Rank
* Citation accuracy
* Answer correctness
* Table retrieval accuracy

---

# 19. Development Phases

## Phase 1: Project Setup

Tasks:

* Create FastAPI project.
* Configure environment variables.
* Configure PostgreSQL.
* Enable pgvector.
* Configure SQLAlchemy.
* Configure Alembic.
* Add health endpoint.
* Add Docker configuration.
* Add logging.

Expected result:

```text
The application starts successfully and connects to PostgreSQL.
```

---

## Phase 2: Document Upload

Tasks:

* Create document model.
* Create upload endpoint.
* Validate PDF files.
* Generate safe filenames.
* Generate file hashes.
* Prevent duplicate uploads.
* Store document metadata.

Expected result:

```text
A PDF can be uploaded and its metadata is stored.
```

---

## Phase 3: PDF Text Extraction

Tasks:

* Extract page-level text.
* Store page records.
* Remove repeated headers and footers.
* Detect paragraphs.
* Detect headings.
* Store full paragraphs.

Expected result:

```text
The application stores clean page and paragraph content.
```

---

## Phase 4: Text Chunking

Tasks:

* Create token-aware chunking.
* Link chunks to full paragraphs.
* Add chunk overlap.
* Store chunk metadata.
* Add unit tests.

Expected result:

```text
Each searchable chunk can retrieve its complete original paragraph.
```

---

## Phase 5: Table Extraction

Tasks:

* Detect tables.
* Extract rows and columns.
* Normalize table cells.
* Store tables as JSON.
* Generate Markdown tables.
* Handle extraction failures.
* Add table extraction tests.

Expected result:

```text
Financial tables remain readable and structurally correct.
```

---

## Phase 6: Table Summarization

Tasks:

* Create table-summary prompt.
* Generate summaries.
* Validate that summary values exist in the table.
* Store summaries separately.
* Add retry logic.

Expected result:

```text
Every extracted table has a searchable textual summary.
```

---

## Phase 7: Embeddings and Vector Search

Tasks:

* Configure embedding provider.
* Generate chunk embeddings.
* Generate table-summary embeddings.
* Store vectors using pgvector.
* Create vector similarity queries.

Expected result:

```text
The application can retrieve semantically relevant paragraphs and tables.
```

---

## Phase 8: Keyword Search

Tasks:

* Add PostgreSQL full-text search.
* Create search vectors.
* Index searchable fields.
* Search text chunks.
* Search table summaries.
* Support exact year and number matching.

Expected result:

```text
Exact financial terms and values can be retrieved reliably.
```

---

## Phase 9: Hybrid Search

Tasks:

* Combine semantic and keyword search.
* Normalize scores.
* Balance text and table results.
* Add query-type classification.
* Add filters by document and page.
* Add search API endpoint.

Expected result:

```text
Search returns both semantically and lexically relevant results.
```

---

## Phase 10: Answer Generation

Tasks:

* Build context from retrieved results.
* Expand text chunks into full paragraphs.
* Include full table content.
* Add citation metadata.
* Generate grounded answers.
* Add no-answer handling.
* Add question API endpoint.

Expected result:

```text
Users receive accurate answers with page citations.
```

---

## Phase 11: Re-ranking and Evaluation

Tasks:

* Add re-ranking.
* Create evaluation questions.
* Measure retrieval quality.
* Tune hybrid search weights.
* Test table-heavy questions.
* Test numerical comparisons.

Expected result:

```text
The correct paragraph or table appears within the top search results.
```

---

## Phase 12: Production Readiness

Tasks:

* Add authentication.
* Add rate limiting.
* Add background jobs.
* Add structured logs.
* Add monitoring.
* Add API documentation.
* Add deployment configuration.
* Add CI workflow.

Expected result:

```text
The application is secure, testable, and deployable.
```

---

# 20. GitHub Issues and Milestones

## Milestone 1: Foundation

Issues:

```text
#1 Initialize FastAPI application
#2 Configure PostgreSQL and pgvector
#3 Add SQLAlchemy and Alembic
#4 Add Docker Compose
#5 Add health-check endpoint
#6 Add application logging
```

---

## Milestone 2: Document Management

Issues:

```text
#7 Create document database model
#8 Implement PDF upload endpoint
#9 Add PDF validation
#10 Add duplicate-file detection
#11 Add document listing endpoint
#12 Add document-details endpoint
```

---

## Milestone 3: Text Processing

Issues:

```text
#13 Extract PDF page text
#14 Remove headers and footers
#15 Detect document headings
#16 Detect paragraphs
#17 Store full paragraphs
#18 Create token-aware chunks
#19 Link chunks to paragraphs
```

---

## Milestone 4: Table Processing

Issues:

```text
#20 Detect PDF tables
#21 Extract tables with pdfplumber
#22 Add Camelot fallback
#23 Normalize table rows and columns
#24 Store tables as JSON
#25 Generate Markdown table output
#26 Generate table summaries
```

---

## Milestone 5: Search

Issues:

```text
#27 Add embedding provider
#28 Generate text chunk embeddings
#29 Generate table summary embeddings
#30 Implement semantic search
#31 Implement keyword search
#32 Implement hybrid score calculation
#33 Merge paragraph and table results
#34 Add search endpoint
```

---

## Milestone 6: Question Answering

Issues:

```text
#35 Add query classification
#36 Add retrieval re-ranking
#37 Build answer context
#38 Add grounded answer prompt
#39 Add page citations
#40 Add no-answer detection
#41 Add question-answering endpoint
```

---

## Milestone 7: Quality and Deployment

Issues:

```text
#42 Add unit tests
#43 Add integration tests
#44 Create retrieval evaluation dataset
#45 Add GitHub Actions
#46 Add authentication
#47 Add rate limiting
#48 Add production Docker image
#49 Deploy the application
```

---

# 21. Git Branching Strategy

Use the following branches:

```text
main
develop
feature/document-upload
feature/pdf-parser
feature/text-chunking
feature/table-extraction
feature/semantic-search
feature/keyword-search
feature/hybrid-search
feature/question-answering
feature/citations
```

Workflow:

1. Create a feature branch from `develop`.
2. Implement one issue.
3. Add tests.
4. Push the branch.
5. Create a pull request.
6. Merge into `develop`.
7. Merge tested releases into `main`.

---

# 22. Commit Message Convention

Use clear commit messages.

Examples:

```text
feat: add PDF upload endpoint
feat: implement paragraph-aware chunking
feat: store structured financial tables
feat: add semantic vector search
feat: combine keyword and semantic retrieval
fix: preserve negative values during table extraction
fix: remove repeated PDF headers
test: add table normalization tests
docs: add API usage examples
refactor: separate ingestion and parsing services
```

---

# 23. Environment Variables

Create `.env.example`.

```env
APP_NAME=LedgerLens
APP_ENV=development
APP_DEBUG=true

DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/ledgerlens

UPLOAD_DIRECTORY=uploads
MAX_UPLOAD_SIZE_MB=50

EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSION=1536

LLM_PROVIDER=openai
LLM_MODEL=gpt-4.1-mini

OPENAI_API_KEY=

CHUNK_TARGET_TOKENS=250
CHUNK_OVERLAP_TOKENS=40

SEMANTIC_SEARCH_WEIGHT=0.60
KEYWORD_SEARCH_WEIGHT=0.40

SEARCH_TOP_K_TEXT=10
SEARCH_TOP_K_TABLES=5
RERANK_TOP_K=8
```

---

# 24. Definition of Done

A feature is complete only when:

* The implementation works.
* Pydantic schemas are added.
* Database migration is included.
* Error handling is implemented.
* Logging is added.
* Unit tests pass.
* Integration tests pass where required.
* API documentation is updated.
* No secrets are committed.
* Code formatting and linting pass.

---

# 25. Minimum Viable Product

The MVP should include:

* PDF upload
* Text extraction
* Paragraph detection
* Context-preserving chunking
* Basic table extraction
* Structured table storage
* Table summaries
* Embedding generation
* Keyword search
* Semantic search
* Hybrid result merging
* Question answering
* Page citations

Do not include the following in the first version:

* Multiple-user authentication
* Complex dashboard
* OCR for scanned PDFs
* Advanced chart understanding
* Multi-document comparison
* Real-time collaboration
* Fine-tuned financial models

---

# 26. Future Enhancements

After completing the MVP, add:

* OCR support for scanned reports
* Chart and graph extraction
* Multi-document search
* Compare multiple companies
* Compare multiple financial years
* Financial ratio calculator
* Export answers to PDF or Excel
* Conversation history
* User authentication
* Document-level access control
* SEC filing downloader
* Automatic company and fiscal-year detection
* Financial anomaly detection
* Highlight citations inside the original PDF
* Streaming responses
* Dashboard for document analytics

---

# 27. GitHub Copilot Master Prompt

Use the following prompt in GitHub Copilot Chat before starting implementation:

```text
You are helping me build LedgerLens, a financial document intelligence backend.

Technology stack:

- Python 3.11+
- FastAPI
- PostgreSQL
- SQLAlchemy 2.0
- Alembic
- pgvector
- Pydantic v2
- PyMuPDF
- pdfplumber
- Camelot
- Pandas
- Pytest

Project requirements:

1. Users must be able to upload financial PDF documents.
2. The application must extract pages, headings, paragraphs, and tables.
3. Full paragraphs must be stored separately.
4. Small searchable text chunks must link back to their full paragraphs.
5. Tables must be stored as structured JSON and Markdown.
6. Table summaries must be stored separately and embedded.
7. Text chunks and table summaries must support semantic vector search.
8. The application must support keyword search.
9. Search results must combine keyword and semantic scores.
10. Search must retrieve both text paragraphs and tables.
11. The answer generator must use full paragraphs and complete tables.
12. Answers must include page citations.
13. The system must not invent missing financial values.
14. Use clean architecture with routes, schemas, services, repositories, models, parsers, and retrieval modules.
15. Use dependency injection.
16. Use async database sessions where appropriate.
17. Add type hints, docstrings, logging, validation, and error handling.
18. Do not place business logic directly inside FastAPI route functions.
19. Add unit tests for each service.
20. Generate only production-quality code.

Before writing code:

1. Review PROJECT_PLAN.md.
2. Identify the exact phase and issue being implemented.
3. List the files that need to be created or modified.
4. Explain the implementation approach.
5. Implement only the requested issue.
6. Add tests.
7. Provide commands to run and verify the implementation.
```

---

# 28. Prompt for Implementing Each Issue

Use this prompt for every GitHub issue:

```text
Implement the following LedgerLens GitHub issue:

Issue:
[PASTE THE ISSUE HERE]

Instructions:

1. Read PROJECT_PLAN.md and follow its architecture.
2. Do not implement unrelated features.
3. First list all files that will be created or changed.
4. Use FastAPI, SQLAlchemy 2.0, Pydantic v2, and PostgreSQL.
5. Keep route handlers thin.
6. Put business logic in services.
7. Put database queries in repositories.
8. Add complete type hints.
9. Add structured error handling.
10. Add meaningful logging.
11. Add unit tests using Pytest.
12. Add integration tests when the issue affects an API endpoint.
13. Do not hardcode secrets or configuration values.
14. Update documentation when required.
15. At the end, provide:
    - Summary of changes
    - Files created or modified
    - Database migration commands
    - Test commands
    - Example API request
    - Expected API response
```

---

# 29. Recommended First Implementation Order

Execute the project in this order:

```text
1. Initialize FastAPI application
2. Configure environment settings
3. Configure PostgreSQL
4. Configure SQLAlchemy
5. Configure Alembic
6. Enable pgvector
7. Add health endpoint
8. Create document model
9. Implement PDF upload
10. Extract and store pages
11. Detect and store paragraphs
12. Create paragraph-linked chunks
13. Extract and store tables
14. Generate table summaries
15. Generate embeddings
16. Implement semantic search
17. Implement keyword search
18. Implement hybrid search
19. Add query classification
20. Add re-ranking
21. Add answer generation
22. Add citations
23. Add evaluation tests
24. Add Docker and CI
25. Deploy the application
```

---

# 30. Final Expected Workflow

```text
1. User uploads a 10-K PDF.
2. The document record is created.
3. Each PDF page is parsed.
4. Paragraphs are detected and stored.
5. Small chunks are generated from paragraphs.
6. Tables are extracted and stored as structured data.
7. Table summaries are generated.
8. Embeddings are created.
9. The user asks a financial question.
10. The query is classified.
11. Keyword and semantic searches run.
12. Text and table results are merged.
13. Results are re-ranked.
14. Matched chunks are expanded to full paragraphs.
15. Complete tables are added to the context.
16. The language model generates a grounded answer.
17. The API returns the answer with page citations.
```
