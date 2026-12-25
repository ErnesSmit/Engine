# Engine

Engine 0.3.10 is a local backend. ADAPT is the orchestrator and the front door. A caller, usually ADAPT, asks Engine. Engine answers that caller.

Engine sanitizes with a small local model on Ollama, oversees with a larger local model on Ollama, finishes easy work on the machine, and may send only a sanitized remainder to the API provider named in Engine config when the ask allows it. Engine output is unverified advice. Forge, Survey, and Ship keep their own claims.

Engine is not the installer for Forge, Survey, or Ship. ADAPT remains the installer and pin list. A missing local Ollama model fails the Engine ask. Engine does not fall back to an API model, and it does not pick OpenAI or Anthropic as a default destination.

## Requirements

- Python 3.10 or newer
- Ollama on loopback, with the sanitizer and overseer models the user chose
- An Engine config file that names those models

Defaults may describe the size class, about 0.5B for the sanitizer and about 2B for the overseer. The user still picks the Ollama tags.

## Identity

```bash
python3 -m engine --version
python3 -m engine --runtime-identity
```

`--version` prints `Engine 0.3.10`. `--runtime-identity` prints `engine.identity.v1` JSON, including the version, so a caller can check the installed copy.

From this checkout, run those commands in the repository root. Set `PYTHONPATH` to the repository root if the package is not otherwise on the path:

```bash
PYTHONPATH=. python3 -m engine --version
```

## Config

Engine reads `ENGINE_CONFIG` when that path is set. Otherwise it reads:

- Windows: `%LOCALAPPDATA%\Engine\config.json`
- Other systems: `$XDG_CONFIG_HOME/engine/config.json`, or `~/.config/engine/config.json`

Example:

```json
{
  "ollamaUrl": "http://127.0.0.1:11434",
  "sanitizerModel": "user-chosen-sanitizer-tag",
  "overseerModel": "user-chosen-overseer-tag",
  "api": {
    "provider": "lab-gateway",
    "url": "https://gateway.example/v1/chat/completions",
    "model": "user-chosen-api-model",
    "protocol": "openai-chat",
    "apiKeyEnv": "ENGINE_API_KEY"
  }
}
```

`api.provider` is the name the user chose. `api.url` is the destination. `api.protocol` is the wire format: `openai-chat` or `anthropic-messages`. Engine does not hardcode a provider host. Leave `api` out when no API send should be possible. `ollamaUrl` must stay on loopback.

Put the API credential in the environment variable named by `apiKeyEnv`. Do not put the credential in the ask or in `config.json`.

Optional fields: `strategy` (`local-only`, `hybrid`, or `multi-model`) and `workerModels` (extra local Ollama tags). Engine asks still run one sanitizer and one overseer. Extra worker tags are stored for a later Engine change.

## Setup commands

Engine owns its config file. A caller can ask:

```bash
PYTHONPATH=. python3 -m engine setup
PYTHONPATH=. python3 -m engine models
PYTHONPATH=. python3 -m engine config preview --file proposed.json
PYTHONPATH=. python3 -m engine config write --file proposed.json
```

`setup` prints `engine.setup.v1` JSON: whether setup is needed, which checks failed, installed loopback models, and whether the named API environment variable is present. The JSON never includes a key value.

`models` lists loopback Ollama tags. `config preview` validates a proposed file and does not write. `config write` writes the reviewed file after the same checks. A key field or a secret value is refused.

## How a caller asks Engine

Send one JSON object on stdin, or pass `--file`:

```json
{
  "schema": "engine.ask.v1",
  "caller": "adapt",
  "payload": "Summarize the reviewed synthetic ticket.",
  "allowApi": false
}
```

```bash
PYTHONPATH=. python3 -m engine ask --file ask.json
PYTHONPATH=. python3 -m engine learn --file learn.json
PYTHONPATH=. python3 -m engine learn ask --file question.json
PYTHONPATH=. python3 -m engine notes --file notes.json
```

Fields:

- `caller` — who is asking, for example `adapt`
- `payload` — the text to work on
- `allowApi` — `true` only when this ask may send a sanitized remainder to the configured API provider. The default is local-only.

Engine sanitizes, oversees, finishes locally and/or sends the sanitized remainder, combines, and returns JSON on stdout:

```json
{
  "schema": "engine.result.v1",
  "ok": true,
  "engineVersion": "0.3.10",
  "caller": "adapt",
  "verified": false,
  "advice": true,
  "route": "local",
  "result": "…",
  "brief": "…"
}
```

`verified` is always `false`. A Forge result stays Forge's claim. A Survey gate stays Survey's claim. A Ship pass stays Ship's claim.

A failed ask still prints result JSON, with `ok` false and a `code` such as `missing_local_model`, `missing_api_config`, or `invalid_ask`. Exit status is nonzero.

## Learning

Learning starts only when a caller sends a reviewed evidence pack. Engine sanitizes the pack, builds questions the shown declaration block can settle, and runs a cited student-teacher loop with the sanitizer and overseer the user already chose. Each learn asks a short batch of about 10 to 15 questions. A later learn on the same revision asks the next unasked batch. The first student and teacher pass, and a later retry, show the short redacted declaration block for the planned citation. Empty citations do not fall back to the first pack block. A name lookup matches the exact entity or link name. The project-name question is asked only when a shown line contains that name. The throw-or-empty question is asked only when a shown method throws or stays empty. Each question is asked once. Engine shows a prediction only when the claim answers the question and stays inside the shown lines. A supported claim is marked supported. The person still confirms or rejects each shown answer. Yes stores the shown answer as confirmed. No needs no reason and no written correction. A no is stored as a rejected answer with the question, cited lines, and revision. The same rejected answer is not offered again. On no, Engine looks at the cited lines again and asks for a different reading, up to two retries, then leaves the question unknown. A written correction stays optional. A current confirmed cited note or a saved correction is skipped. Notes can carry a `sessionId`. `engine notes` can list one session or `deleteSession` to remove that session's notes. Engine stores cited notes beside Engine config under the private `learning` folder. Model weights stay unchanged. Learning stays local-only. A later question about X may use an API remainder only when that ask allows it.

Learn `/api/chat` calls send `think: false`. Each sanitizer or overseer Learn prompt stays well under a typical 4096-token local context. Engine shortens the pack brief, and splits a sanitizer pass when one brief would still be too long. Each Ollama chat waits up to **300 seconds**. That bound covers a slow local Qwen chat on Windows with Ollama 0.40.25 (`qwen3:0.6b` sanitizer, `qwen3.5:2b` overseer), including cold load and JSON generation. When Ollama returns an error body, Engine includes that text after the HTTP status line. If a Learn chat times out or Ollama reports another chat error, Engine retries that chat once. A timeout or other chat error that still fails on a question stores an unknown note, the learn continues, and Engine saves notes at the end. `learn ask` is one question: Engine retries that chat once, then returns the error. Ollama unreachable, a missing local model, bad Engine config, and a sanitize failure after the retry still stop the learn.

A shown prediction keeps the claim and the cited declaration block when the claim answers the question and stays inside the shown lines, even if teacher `keep` is not the JSON boolean `true`. A path and line in the pack is only a first filter. Teacher keep may reject. Teacher keep does not certify. An unsupported claim, or a claim that only restates the question, stays off the prediction. The support check is deterministic: the claim stays inside the shown redacted declaration block. The sanitizer student and the overseer teacher are not the support judge. The person is the keep judge. A citation `line` may be a JSON integer or a digit string; Engine stores the integer. `engine notes` can `confirm` a shown answer or `reject` it with no correction text. A later learn retry sends `retryId` for that note. A later unknown for the same name, question, and revision does not overwrite a current accepted cited note. An unknown note keeps a short `reason`: `chat failed after retry`, `student JSON unusable`, `citations not in pack`, `cited line does not support the claim`, `claim restates the question`, `student unknown`, `teacher keep false`, `teacher JSON unusable`, `person rejected the shown answer`, `retry bound reached`, or `same rejected answer was not offered again`. A stored note keeps the redacted declaration block. A later ask reuses every confirmed stored note the question needs, and returns those cited lines with the answer.

While a learn runs, Engine writes one machine-readable progress line to stderr after each sanitize chunk starts and after each question starts, plus a final finished line. Stdout stays the final JSON. A parent process can show a bar from these lines. Each line is:

```text
engine.learn.progress {"completed":0,"label":"Sanitize chunk 1 of 1","schema":"engine.learn.progress.v1","step":1,"total":21}
```

`step` is the current 1-based unit. `completed` is how many units have finished. `total` is sanitize chunks plus the questions this learn will ask. `label` is a short description such as `Sanitize chunk 1 of 3` or `Question 4 of 20: Supplier`. The prefix `engine.learn.progress ` marks the line. Compact JSON uses sorted keys.

The store cites ADAPT records. It does not copy tickets. Notes are bounded per project. Pinned notes and corrections stay. A correction saved on an unknown note is reused by a later ask, and a later learn keeps that correction and skips that question. A later learn also skips a current kept cited note. A later learn on a new scan revision marks older unpinned notes stale.

`engine models` still lists loopback Ollama tags and sizes only. That reading does not choose a 0.5B, 2B, or 4B tag.

## What stays outside Engine

ADAPT Scout, Doctor, Parcel, Codex, Forge investigate/design/verify, and Survey `--ollama` keep their current model paths until a later explicit move. Ship makes no model call. This repository does not change those tools.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The tests use synthetic payloads and loopback fakes. They check that a planted secret does not appear in a captured API payload, that a local-only ask makes no API model call, and that a missing local model fails the ask without calling another provider. Learning tests check shown predictions, the three questions about X, that a planted secret stays out of the store, that a local-only learn makes no API model call, that each Ollama chat waits 300 seconds, that learn progress lines stay on stderr, that a timeout or other Ollama chat error on one question retries once and then continues, that unreachable Ollama and a sanitize failure still stop the learn, that a correction on an unknown note is returned by ask and kept by a later learn, that unknown notes keep a short reject reason, that digit-string citation lines are stored as integers, that a shown prediction stays visible when the student marked unknown, that Learn builds questions the declaration block can settle, that a later learn skips confirmed cited notes, that an unsupported claim stays off the prediction, that a no with no correction stores a rejected answer and retries from the cited lines, that the same rejected answer is not offered again, that retries stop at the bound, that the first pass shows a redacted declaration block, that a later ask retrieves more than one confirmed note and shows those cited lines, that empty citations do not show the first pack block, that names match exactly, that a session asks a short batch, and that deleting a session removes that session's notes.
