# Connect your frontend

[Home](../README.md) · [API contract](API_GUIDE.md) · [Safe practice session](TESTING_GUIDE.md)

Start FastAPI and your frontend in separate terminals. You can keep them in separate projects. Use [Swagger UI](http://127.0.0.1:8000/docs) to check the backend independently.

## 1. Check the browser connection

The API defaults to `http://127.0.0.1:8000`. [main.py](../main.py) allows browser pages served from `http://localhost:3000` and `http://localhost:5173`. The scheme, hostname and port must match exactly. A page opened at `http://127.0.0.1:5173` has a different origin. If your actual frontend runs elsewhere, add that exact development origin to `allow_origins` and restart FastAPI.

Run this in the browser developer console on your frontend page. Change the port to 8001 if using the practice server.

```javascript
fetch("http://127.0.0.1:8000/")
  .then(response => response.json())
  .then(console.log)
  .catch(console.error)
```

Look for `NeuroStack API is running.` If Swagger works but this fails, compare the browser address with the allowed origins and inspect the Network tab. CORS controls which browser pages can read responses. It provides no user authentication.

## 2. A small JavaScript client

These functions define the integration without sending any requests until called. Set the base URL in one place. Keep all Gemini and Groq keys on the backend.

```javascript
const API = "http://127.0.0.1:8000"

async function request(path, method = "GET", data) {
  const options = { method }
  if (data instanceof FormData) {
    options.body = data
  } else if (data !== undefined) {
    options.headers = { "Content-Type": "application/json" }
    options.body = JSON.stringify(data)
  }
  const response = await fetch(API + path, options)
  if (response.status === 204) return null
  const body = await response.json().catch(() => ({}))
  if (!response.ok) {
    const detail = Array.isArray(body.detail)
      ? body.detail.map(item => item.msg).join(", ")
      : body.detail
    throw new Error(response.status + " " + (detail || "Request failed"))
  }
  return body
}

function uploadPdf(file) {
  const form = new FormData()
  form.append("file", file)
  return request("/upload", "POST", form)
}

function createChat(selectedIds = []) {
  const data = selectedIds.length ? { document_ids: selectedIds } : {}
  return request("/conversations", "POST", data)
}

function ask(chatId, question) {
  return request("/ask", "POST", { conversation_id: chatId, question })
}

function loadChat(chatId) {
  return request("/conversations/" + encodeURIComponent(chatId))
}
```

The browser sets the multipart boundary when sending `FormData`. Do not manually add a JSON header to uploads.

## 3. Wire up the screen

| UI action | Backend operation | What to keep |
| --- | --- | --- |
| Page opens | `request("/documents")` and `request("/conversations")` | Document and conversation IDs, names and titles |
| User uploads a PDF | `uploadPdf(file)`, then refresh documents | Check `duplicate`. A generated filename can differ from the original |
| User starts a chat | `createChat(selectedIds)` | Save `conversation_id`. An empty selection here means all documents |
| User asks or follows up | `ask(chatId, question)` | Render `answer` and `sources`. The server already saves the exchange |
| User reopens a chat | `loadChat(chatId)` | Restore `turns`, title and `document_ids` |
| User changes the selected PDFs | Create a new chat | Existing chat scope stays fixed after the first turn |
| User renames or removes a chat | PATCH or DELETE its conversation path | Refresh the list. A successful DELETE has no JSON body |

## 4. Avoid common integration mistakes

- Keep the send button disabled while a question is pending. On 409, reload history before deciding whether to resend. A timeout can occur after the server has saved a turn.
- On 404, check whether a selected document or the conversation was deleted. Never silently retry across all documents.
- Display a citation using the filename and page number when available. `source` is a storage reference, not a browser URL. The current API has no PDF viewer endpoint.
- Render untrusted responses as text or sanitized Markdown. The backend returns a complete JSON answer in one response. It does not stream tokens.
- Sending a new PDF or asking a valid question can spend quota. Use the [practice sequence](TESTING_GUIDE.md) for your first connection checks.
