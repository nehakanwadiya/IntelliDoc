# IntelliDoc

## AI-Powered Document Intelligence Platform

IntelliDoc converts receipts, invoices, and similar business documents into structured, reviewable information. It combines OCR text, page layout, confidence scoring, validation rules, and evidence-grounded retrieval so extracted data remains traceable to the document that supplied it.

It is a document-intelligence system, not a generic chatbot. Its purpose is to identify business fields reliably, expose uncertainty, and answer questions only from a selected document’s evidence.

## What It Does

- Accepts PDF, PNG, JPG, and JPEG business documents.
- Captures OCR text and positional layout information.
- Prepares documents for LayoutLMv3, a layout-aware transformer that considers words, bounding boxes, and document images together.
- Extracts receipt and invoice fields into structured JSON.
- Assigns confidence values and flags missing, invalid, or inconsistent data.
- Preserves field-level evidence, including the source page and text.
- Indexes extracted fields and OCR evidence for document-specific Q&A.
- Returns grounded answers with their supporting source information.

## Processing Flow

```mermaid
flowchart LR
    A["PDF or image upload"] --> B["OCR and layout capture"]
    B --> C["Words, bounding boxes, document image"]
    C --> D["LayoutLMv3 field extraction"]
    D --> E["Confidence scoring"]
    E --> F["Validation rules"]
    F --> G["Structured JSON with evidence"]
    G --> H["Document evidence index"]
    H --> I["Grounded Q&A"]
```

## Document Understanding

The project uses the public `jsdnrs/ICDAR2019-SROIE` receipt dataset. The locally verified copy contains 626 training receipts and 361 test receipts. Each document includes an image, OCR words, bounding boxes, image dimensions, and entity annotations for company, date, address, and total.

SROIE provides document-level values rather than token labels. IntelliDoc aligns the annotated values to OCR words to create deterministic BIO labels for LayoutLMv3 token classification. It does not invent labels when an entity cannot be matched.

## Structured, Evidence-Aware Output

```json
{
  "document_id": "evidence-linked-id",
  "document_type": "receipt",
  "fields": {
    "vendor": "Example Store",
    "invoice_number": null,
    "invoice_date": "2026-08-18",
    "subtotal": null,
    "tax": null,
    "total": 125.5,
    "line_items": []
  },
  "confidence": {
    "vendor": 0.94,
    "invoice_date": 0.89,
    "total": 0.97
  },
  "validation": {
    "total": { "valid": true, "warnings": [] }
  },
  "evidence": {
    "total": { "page": 1, "text": "125.50" }
  }
}
```

The example shows the response shape, not a claimed extraction result. IntelliDoc returns `null` for fields that cannot be supported by document evidence.

## Reliability Controls

- OCR confidence is available alongside extracted values.
- Required fields are checked for presence.
- Dates are checked against supported formats.
- Monetary fields are checked for numeric validity.
- Subtotal, tax, and total are checked for arithmetic consistency when all are available.
- Low-confidence and inconsistent values are flagged for review.
- Unsupported Q&A requests return an explicit “not found in this document” response.

## Grounded Q&A

```mermaid
flowchart LR
    A["Processed document"] --> B["Fields and OCR evidence"]
    B --> C["Document evidence index"]
    D["User question"] --> E["Evidence retrieval"]
    C --> E
    E --> F["Answer with source references"]
```

Questions are resolved against the selected document’s extracted fields and OCR content. Each answer includes evidence text and, where available, the associated page and field. The system does not use unrelated documents or general knowledge to fill in missing details.

## Platform Components

| Component | Responsibility |
|---|---|
| OCR | Produces readable text and positional evidence from images |
| Layout modelling | Uses LayoutLMv3-ready words, boxes, and images for field extraction |
| Validation | Applies required-field, date, numeric, and arithmetic checks |
| Retrieval | Selects evidence relevant to a document question |
| FastAPI | Provides document processing, lookup, health, and Q&A endpoints |
| React interface | Presents uploads, results, confidence, warnings, evidence, and answers |
| Docker | Packages the API and production frontend for deployment |

## Current Status

The SROIE dataset is locally verified and excluded from version control. Verification confirmed image availability, OCR words, bounding boxes, annotations, and zero structural corruption findings across 987 records.

The API, preprocessing, validation, retrieval, frontend, and Docker configuration are implemented. Model-quality metrics are intentionally not claimed until LayoutLMv3 fine-tuning and a held-out evaluation have been run. The current retrieval benchmark measures the in-memory evidence index only and is not a production-scale latency claim.

## Security and Data Handling

IntelliDoc validates file extensions and MIME types, enforces upload-size limits, stores uploads outside version control, and avoids logging confidential document contents. Runtime settings such as CORS, storage locations, and service URLs are environment-driven. Dataset licensing is separate from the project’s MIT license.

## Limitations

The current SROIE supervision covers company, date, address, and total. More annotated data is required for supervised extraction of line items, subtotal, tax, and invoice number. OCR quality, image resolution, document language, and CPU-only inference affect performance.

