# API guide

[Home](../README.md) · [Swagger UI](http://127.0.0.1:8000/docs) · [Frontend integration](FRONTEND_INTEGRATION.md)

Start the server first. The base URL is `http://127.0.0.1:8000`. A **method** tells the server what to do. A **path** identifies the resource. For example, `GET /documents` reads the document list. Use JSON for request bodies except file uploads.

The examples below are illustrative. Replace `doc-A` and example UUIDs with IDs returned by your server. Upload and valid question requests can use provider quota.

## Health and documents

| Method and path | Send | Successful result |
| --- | --- | --- |
| `GET /` | No body | 200 · `{"message":"NeuroStack API is running."}` |
| `POST /upload` | Multipart form field `file` containing one PDF | 200 · Upload summary below |
| `GET /documents` | No body | 200 · Array of document records, possibly `[]` |
| `GET /documents/{document_id}` | Example `GET /documents/doc-A` | 200 · One document record |
| `DELETE /documents/{document_id}` | Example `DELETE /documents/doc-A`, no body | 200 · `{"document_id":"doc-A","chunks_deleted":2,"file_status":"deleted"}` |

In Swagger, expand **POST /upload** and choose **Try it out → Choose File**. Only execute when ready for live embedding calls. Defaults allow up to 10 MiB, 200 pages, 500,000 extracted characters and 1,200 chunks. Use a text PDF without password protection.

**Example upload response**

```json
{
  "document_id": "doc-A",
  "duplicate": false,
  "success": true,
  "message": "PDF processed successfully.",
  "filename": "uploads/abc-handbook.pdf",
  "chunks_created": 2,
  "documents_in_db": 2,
  "total_chunks_in_db": 2,
  "total_documents_in_db": 1
}
```

Use `total_documents_in_db` for the PDF count. The older `documents_in_db` field counts chunks. An unchanged, fully indexed PDF returns `duplicate: true` and `chunks_created: 0`.

**Example document record**

```json
{"document_id":"doc-A","filename":"abc-handbook.pdf","indexed_pages":[1,2],"chunk_count":2}
```

`indexed_pages` lists pages with indexed text. It can omit blank pages. Treat IDs as opaque strings, including older `legacy-` IDs.

**Deletion is permanent.** Confirm the selected ID before sending DELETE. The index is removed first. File status can be `deleted`, `missing`, `retained` for an unverifiable or shared file, or `cleanup_failed` for a filesystem error. After an uncertain deletion, refresh the list before trying again. There is no PDF download route.

## Conversations

| Method and path | Example request body | Successful result |
| --- | --- | --- |
| `POST /conversations` | `{}` or `{"title":"Study","document_ids":["doc-A"]}` | 201 · Summary |
| `GET /conversations` | No body | 200 · Array of summaries, most recently updated first |
| `GET /conversations/{conversation_id}` | No body | 200 · Summary plus `turns` in chronological order |
| `PATCH /conversations/{conversation_id}` | `{"title":"Friday hours"}` | 200 · Updated summary |
| `DELETE /conversations/{conversation_id}` | No body | 204 · Empty body. The conversation and its turns are removed |

**Example summary**

```json
{
  "conversation_id": "12345678-1234-4000-8000-123456789abc",
  "title": "Study",
  "document_ids": ["doc-A"],
  "created_at": "2026-01-01T10:00:00+00:00",
  "updated_at": "2026-01-01T10:00:00+00:00",
  "turn_count": 0
}
```

A new untitled chat starts as `New conversation` and takes its title from the first saved question. Custom titles are 1–100 characters after trimming. For history, the response includes `"turns":[]` before any questions. Each saved turn has the same fields as an answer below plus `created_at`.

## Questions

**POST /ask** returns 200 on success. A question must contain 1–2,000 characters after trimming by default.

| Goal | JSON body |
| --- | --- |
| One question across all PDFs | `{"question":"When does the library close?"}` |
| Search selected documents | `{"question":"Compare the hours.","document_ids":["doc-A","doc-B"]}` |
| Save a turn or ask a follow-up | `{"question":"What about Saturday?","conversation_id":"12345678-1234-4000-8000-123456789abc"}` |

**Example answer**

```json
{
  "question": "When does the library close on Friday?",
  "answer": "The library closes at 6 PM on Fridays.",
  "sources": [
    {"source":"uploads/abc-handbook.pdf","document_id":"doc-A","page_number":2,"chunk_index":1}
  ]
}
```

A source can have null page, document or chunk fields. With insufficient evidence, expect `{"question":"…","answer":"I cannot find the answer in the provided documents.","sources":[]}`.

Omit `conversation_id` for a stateless question. To save history, create a conversation and send its ID on every turn. You can pin documents at creation or on the first turn of an unrestricted chat. After that, omit `document_ids` to reuse the scope. Use a new conversation to change the selection. Omitting the selection and sending an empty array have different meanings. An empty array is invalid.

## Error handling

Read `detail` in the error response. Validation errors may contain a list of field errors.

| Status | What to check |
| --- | --- |
| 400 / 413 | Wrong file extension or size, page, text or chunk limit exceeded |
| 404 | Unknown conversation or document, including a deleted document in a saved scope |
| 409 | Document selection changed or another question was saved first. Reload the conversation |
| 422 | Missing or invalid fields, blank question, malformed UUID, encrypted or unreadable PDF |
| 500 | Operation failed. Check local configuration and provider availability before retrying |
| 503 | Upload capacity is busy. Wait until the current upload finishes |

Provider errors can appear as a generic 500. Avoid automatic retries. Check the server state first, especially after uploads or deletions.
