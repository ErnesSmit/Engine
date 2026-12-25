"""Synthetic Engine tests. No live model is required."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from engine.ask import SANITIZE_SYSTEM
from engine.learn import (
    LEARN_PROGRESS_PREFIX,
    LEARN_PROGRESS_SCHEMA,
    REASON_CHAT_FAILED,
    REASON_CITATIONS,
    REASON_STUDENT_JSON,
    REASON_STUDENT_UNKNOWN,
    REASON_SUPPORT,
    REASON_TEACHER_JSON,
    REASON_TEACHER_KEEP,
    STUDENT_SYSTEM,
    TEACHER_SYSTEM,
    build_learn_questions,
)
from engine.ollama import CHAT_TIMEOUT
from engine.pack import (
    LEARN_CONTEXT_TOKENS,
    LEARN_PROMPT_TOKEN_LIMIT,
    estimate_tokens,
    learn_prompt_tokens,
    pack_brief,
    pack_brief_chunks,
    parse_pack,
)
from tests.fakes import RecordingServer, api_handler, ollama_handler

ROOT = Path(__file__).resolve().parents[1]
PLANTED_SECRET = "sk-engine-planted-secret-9f3a2c"
SANITIZER = "engine-sanitizer-test"
OVERSEER = "engine-overseer-test"


def run_engine(args: list[str], stdin: str | None = None, env: dict | None = None) -> subprocess.CompletedProcess:
    merged = os.environ.copy()
    merged["PYTHONPATH"] = str(ROOT)
    if env:
        merged.update(env)
    return subprocess.run(
        [sys.executable, "-m", "engine", *args],
        input=stdin,
        text=True,
        capture_output=True,
        cwd=str(ROOT),
        env=merged,
        check=False,
    )


def write_config(path: Path, ollama_url: str, api_url: str | None, sanitizer: str = SANITIZER, overseer: str = OVERSEER) -> None:
    document = {
        "ollamaUrl": ollama_url,
        "sanitizerModel": sanitizer,
        "overseerModel": overseer,
    }
    if api_url:
        document["api"] = {
            "provider": "lab-gateway",
            "url": api_url,
            "model": "lab-model",
            "protocol": "openai-chat",
            "apiKeyEnv": "ENGINE_TEST_API_KEY",
        }
    path.write_text(json.dumps(document), encoding="utf-8")


def chat_router(payload: dict) -> str:
    model = payload.get("model")
    messages = payload.get("messages") or []
    system = messages[0]["content"] if messages else ""
    user = messages[1]["content"] if len(messages) > 1 else ""
    if "local student" in system:
        citation = {"path": "src/Supplier.cs", "line": 12}
        claim = "public sealed class Supplier"
        if "What does the shown declaration list for Supplier?" in user or "What does Supplier declare?" in user:
            claim = "sealed class Supplier"
        if "How does Supplier link to Order?" in user:
            citation = {"path": "src/Supplier.cs", "line": 12}
            claim = "Supplier Order"
        if "Does a cited method on Supplier throw or stay empty?" in user:
            citation = {"path": "src/Supplier.cs", "line": 12}
            claim = "UpdateDescription"
        if "What is the shown name of Synthetic Shop?" in user:
            citation = {"path": "docs/Purchasing.md", "line": 1}
            claim = "Synthetic Shop"
        if "Name: Order" in user or ("Order.cs" in user and "Name: Supplier" not in user):
            citation = {"path": "src/Order.cs", "line": 8}
            claim = "public sealed class Order"
        if "Name: Supplier -> Order" in user:
            citation = {"path": "src/Supplier.cs", "line": 12}
            claim = "Supplier Order"
        return json.dumps(
            {
                "claim": claim,
                "citations": [citation],
                "hypothesis": False,
                "unknown": False,
            }
        )
    if "local teacher" in system:
        citation = {"path": "src/Supplier.cs", "line": 12}
        claim = "public sealed class Supplier"
        if "What does the shown declaration list for Supplier?" in user or "What does Supplier declare?" in user:
            claim = "sealed class Supplier"
        if "How does Supplier link to Order?" in user:
            citation = {"path": "src/Supplier.cs", "line": 12}
            claim = "Supplier Order"
        if "Does a cited method on Supplier throw or stay empty?" in user:
            citation = {"path": "src/Supplier.cs", "line": 12}
            claim = "UpdateDescription"
        if "What is the shown name of Synthetic Shop?" in user:
            citation = {"path": "docs/Purchasing.md", "line": 1}
            claim = "Synthetic Shop"
        if "Name: Order" in user:
            citation = {"path": "src/Order.cs", "line": 8}
            claim = "public sealed class Order"
        keep = "src/Supplier.cs" in user or "src/Order.cs" in user
        return json.dumps(
            {
                "keep": keep,
                "claim": claim if keep else "",
                "citations": [citation] if keep else [],
                "hypothesis": False,
                "unknown": not keep,
                "reason": "cited line" if keep else "uncited",
            }
        )
    if "answering one project question" in system:
        return json.dumps(
            {
                "answer": "Cited synthetic answer.",
                "citations": [{"path": "src/Supplier.cs", "line": 12}],
                "unknowns": [],
                "reused": True,
            }
        )
    if model == SANITIZER:
        # Worst case: a weak sanitizer echoes the payload. Engine must still redact.
        return json.dumps(
            {
                "asked": "summarize the synthetic config",
                "private": "PRIVATE_WORK" in user,
                "secrets": ["api key"],
                "filteredBrief": user,
                "missing": [],
            }
        )
    if "local sanitizer" in system:
        return "{}"
    if "combining answers" in system:
        local = "local-finish" if "local-finish" in user else ""
        api = "api-answer" if "api-answer" in user else ""
        disagreement = None
        if local and api and local != api:
            disagreement = "Local and API answers differed."
        result = " ".join(part for part in (local, api) if part) or "combined"
        return json.dumps({"result": result, "disagreement": disagreement})
    if "finishing work" in system:
        return "local-finish"
    if "local overseer" in system:
        route = "local"
        if "NEED_API" in user:
            route = "api"
        elif "NEED_SPLIT" in user:
            route = "split"
        return json.dumps(
            {
                "route": route,
                "reason": "synthetic",
                "localTask": user,
                "apiRemainder": user,
            }
        )
    return "unhandled"


class EngineCliTests(unittest.TestCase):
    def test_version(self):
        result = run_engine(["--version"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "Engine 0.3.10")

    def test_runtime_identity(self):
        result = run_engine(["--runtime-identity"])
        self.assertEqual(result.returncode, 0, result.stderr)
        document = json.loads(result.stdout)
        self.assertEqual(document["schema"], "engine.identity.v1")
        self.assertEqual(document["tool"], "engine")
        self.assertEqual(document["version"], "0.3.10")
        self.assertEqual(document["product"], "Engine")


class EngineAskTests(unittest.TestCase):
    def setUp(self):
        self.ollama = RecordingServer(ollama_handler([SANITIZER, OVERSEER], chat_router)).start()
        self.api = RecordingServer(api_handler()).start()
        self.temp = tempfile.TemporaryDirectory()
        self.config_path = Path(self.temp.name) / "config.json"
        write_config(self.config_path, self.ollama.url, self.api.url + "/v1/chat")
        self.env = {
            "ENGINE_CONFIG": str(self.config_path),
            "ENGINE_TEST_API_KEY": "test-key-not-for-payload",
        }

    def tearDown(self):
        self.ollama.stop()
        self.api.stop()
        self.temp.cleanup()

    def ask(self, payload: str, allow_api: bool, caller: str = "adapt") -> tuple[subprocess.CompletedProcess, dict]:
        body = json.dumps({"caller": caller, "payload": payload, "allowApi": allow_api})
        result = run_engine(["ask"], stdin=body, env=self.env)
        document = json.loads(result.stdout)
        return result, document

    def test_local_ask_returns_unverified_advice(self):
        result, document = self.ask("Summarize the synthetic ticket.", allow_api=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(document["ok"])
        self.assertFalse(document["verified"])
        self.assertTrue(document["advice"])
        self.assertEqual(document["caller"], "adapt")
        self.assertEqual(document["route"], "local")
        self.assertIn("local-finish", document["result"])

    def test_local_only_ask_makes_no_api_model_call(self):
        result, document = self.ask("NEED_API but keep this local.", allow_api=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(document["route"], "local")
        self.assertEqual(self.api.requests, [])
        self.assertIsNone(document["apiAnswer"])
        self.assertTrue(self.ollama.requests)

    def test_planted_secret_does_not_appear_in_api_payload(self):
        payload = f"NEED_API summarize this config. api_key={PLANTED_SECRET}"
        result, document = self.ask(payload, allow_api=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(self.api.requests, "expected a send to the configured API provider")
        captured = self.api.bodies()
        self.assertNotIn(PLANTED_SECRET, captured)
        self.assertNotIn(PLANTED_SECRET, json.dumps(document))
        self.assertEqual(document["apiProvider"], "lab-gateway")
        self.assertIn("/v1/chat", self.api.requests[0]["path"])

    def test_api_send_goes_to_provider_named_in_config(self):
        other = RecordingServer(api_handler("other-answer")).start()
        try:
            result, document = self.ask("NEED_API write a short outline.", allow_api=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(document["apiProvider"], "lab-gateway")
            self.assertTrue(self.api.requests)
            self.assertEqual(other.requests, [])
        finally:
            other.stop()

    def test_missing_sanitizer_fails_and_does_not_call_api(self):
        write_config(
            self.config_path,
            self.ollama.url,
            self.api.url + "/v1/chat",
            sanitizer="missing-sanitizer",
        )
        result, document = self.ask("NEED_API summarize this.", allow_api=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(document["ok"])
        self.assertEqual(document["code"], "missing_local_model")
        self.assertEqual(self.api.requests, [])
        chat_models = []
        for item in self.ollama.requests:
            if item["path"] == "/api/chat":
                chat_models.append(json.loads(item["body"]).get("model"))
        self.assertNotIn("missing-sanitizer", chat_models)

    def test_missing_overseer_fails_and_does_not_call_api(self):
        write_config(
            self.config_path,
            self.ollama.url,
            self.api.url + "/v1/chat",
            overseer="missing-overseer",
        )
        result, document = self.ask("NEED_API summarize this.", allow_api=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(document["code"], "missing_local_model")
        self.assertEqual(self.api.requests, [])

    def test_split_names_both_answers(self):
        result, document = self.ask("NEED_SPLIT compare two drafts.", allow_api=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(document["route"], "split")
        self.assertEqual(document["localAnswer"], "local-finish")
        self.assertEqual(document["apiAnswer"], "api-answer")
        self.assertIn("local-finish", document["result"])
        self.assertIn("api-answer", document["result"])

    def test_private_api_route_does_not_send_raw_private_work(self):
        result, document = self.ask("PRIVATE_WORK NEED_API keep the private parse local.", allow_api=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(document["route"], "split")
        self.assertEqual(document["localAnswer"], "local-finish")
        self.assertTrue(self.api.requests)

    def test_missing_api_config_fails_without_inventing_a_provider(self):
        write_config(self.config_path, self.ollama.url, api_url=None)
        result, document = self.ask("NEED_API summarize this.", allow_api=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(document["code"], "missing_api_config")
        self.assertEqual(self.api.requests, [])

    def test_invalid_ask_is_rejected(self):
        result = run_engine(["ask"], stdin='{"payload":"x"}', env=self.env)
        self.assertEqual(result.returncode, 2)
        document = json.loads(result.stdout)
        self.assertEqual(document["code"], "invalid_ask")

    def test_worker_tags_are_stored_and_asks_still_use_sanitizer_and_overseer(self):
        document = {
            "ollamaUrl": self.ollama.url,
            "sanitizerModel": SANITIZER,
            "overseerModel": OVERSEER,
            "strategy": "multi-model",
            "workerModels": ["engine-worker-test"],
            "api": {
                "provider": "lab-gateway",
                "url": self.api.url + "/v1/chat",
                "model": "lab-model",
                "protocol": "openai-chat",
                "apiKeyEnv": "ENGINE_TEST_API_KEY",
            },
        }
        self.config_path.write_text(json.dumps(document), encoding="utf-8")
        result, ask_document = self.ask("Summarize the synthetic ticket.", allow_api=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(ask_document["ok"])
        chat_models = []
        for item in self.ollama.requests:
            if item["path"] == "/api/chat":
                chat_models.append(json.loads(item["body"]).get("model"))
        self.assertTrue(chat_models)
        self.assertTrue(set(chat_models) <= {SANITIZER, OVERSEER})
        self.assertNotIn("engine-worker-test", chat_models)


class EngineSetupTests(unittest.TestCase):
    def setUp(self):
        self.ollama = RecordingServer(ollama_handler([SANITIZER, OVERSEER], chat_router)).start()
        self.temp = tempfile.TemporaryDirectory()
        self.config_path = Path(self.temp.name) / "config.json"
        self.env = {"ENGINE_CONFIG": str(self.config_path)}

    def tearDown(self):
        self.ollama.stop()
        self.temp.cleanup()

    def proposed(self, **overrides) -> dict:
        document = {
            "ollamaUrl": self.ollama.url,
            "sanitizerModel": SANITIZER,
            "overseerModel": OVERSEER,
            "strategy": "local-only",
        }
        document.update(overrides)
        return document

    def test_missing_config_needs_setup(self):
        result = run_engine(["setup"], env=self.env)
        self.assertEqual(result.returncode, 0, result.stderr)
        document = json.loads(result.stdout)
        self.assertEqual(document["schema"], "engine.setup.v1")
        self.assertTrue(document["needed"])
        self.assertIn("missing_config", document["reasons"])
        self.assertEqual(document["configPath"], str(self.config_path))
        self.assertNotIn(PLANTED_SECRET, result.stdout)

    def test_models_lists_loopback_tags(self):
        write_config(self.config_path, self.ollama.url, api_url=None)
        result = run_engine(["models"], env=self.env)
        self.assertEqual(result.returncode, 0, result.stderr)
        document = json.loads(result.stdout)
        self.assertEqual(document["schema"], "engine.models.v1")
        names = [item["name"] for item in document["models"]]
        self.assertEqual(names, [SANITIZER, OVERSEER])
        self.assertTrue(document["reachable"])

    def test_preview_does_not_write(self):
        result = run_engine(["config", "preview"], stdin=json.dumps(self.proposed()), env=self.env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        document = json.loads(result.stdout)
        self.assertEqual(document["schema"], "engine.config.preview.v1")
        self.assertFalse(document["wrote"])
        self.assertFalse(self.config_path.exists())

    def test_write_saves_reviewed_config_without_a_key(self):
        proposed = self.proposed(
            strategy="hybrid",
            api={
                "provider": "openai",
                "url": "https://api.openai.com/v1/chat/completions",
                "model": "gpt-test",
                "protocol": "openai-chat",
                "apiKeyEnv": "OPENAI_API_KEY",
            },
        )
        result = run_engine(
            ["config", "write"],
            stdin=json.dumps(proposed),
            env={**self.env, "OPENAI_API_KEY": PLANTED_SECRET},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        document = json.loads(result.stdout)
        self.assertTrue(document["wrote"])
        self.assertTrue(document["apiKeyPresent"])
        saved = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["api"]["apiKeyEnv"], "OPENAI_API_KEY")
        self.assertNotIn("apiKey", saved["api"])
        self.assertNotIn(PLANTED_SECRET, self.config_path.read_text(encoding="utf-8"))
        self.assertNotIn(PLANTED_SECRET, result.stdout)
        status = json.loads(run_engine(["setup"], env={**self.env, "OPENAI_API_KEY": PLANTED_SECRET}).stdout)
        self.assertFalse(status["needed"])
        self.assertTrue(status["apiKeyPresent"])
        self.assertNotIn(PLANTED_SECRET, json.dumps(status))

    def test_write_refuses_a_key_in_config(self):
        proposed = self.proposed(apiKey=PLANTED_SECRET)
        result = run_engine(["config", "write"], stdin=json.dumps(proposed), env=self.env)
        self.assertEqual(result.returncode, 2)
        document = json.loads(result.stdout)
        self.assertFalse(document["ok"])
        self.assertFalse(self.config_path.exists())
        self.assertNotIn(PLANTED_SECRET, result.stdout)

    def test_complete_local_config_does_not_need_setup(self):
        write_config(self.config_path, self.ollama.url, api_url=None)
        result = run_engine(["setup"], env=self.env)
        document = json.loads(result.stdout)
        self.assertFalse(document["needed"], document)
        self.assertEqual(document["reasons"], [])


def sample_pack(secret: str | None = None) -> dict:
    fact = "Supplier declares Id."
    if secret:
        fact = f"Supplier declares Id. api_key={secret}"
    return {
        "schema": "adapt.learning.pack.v1",
        "project": "Synthetic Shop",
        "projectKey": "synthetic-shop",
        "revision": "REV1",
        "partial": False,
        "scanLimits": ["Static map only."],
        "unknowns": ["Runtime order stayed unknown."],
        "entities": [
            {
                "name": "Supplier",
                "kind": "type",
                "area": "Purchasing",
                "facts": [fact],
                "citations": [{"path": "src/Supplier.cs", "line": 12, "revision": "REV1"}],
            },
            {
                "name": "Order",
                "kind": "type",
                "area": "Purchasing",
                "facts": ["Order uses Supplier."],
                "citations": [{"path": "src/Order.cs", "line": 8, "revision": "REV1"}],
            },
        ],
        "links": [
            {
                "from": "Supplier",
                "to": "Order",
                "kind": "uses",
                "citations": [{"path": "src/Supplier.cs", "line": 12, "revision": "REV1"}],
            }
        ],
        "features": [
            {
                "name": "Purchasing",
                "facts": ["Purchasing records suppliers."],
                "citations": [{"path": "docs/Purchasing.md", "line": 3, "revision": "REV1"}],
            }
        ],
        "docs": [
            {
                "heading": "Purchasing",
                "facts": ["A supplier can be listed."],
                "citations": [{"path": "docs/Purchasing.md", "line": 3, "revision": "REV1"}],
            }
        ],
        "domain": [
            {
                "domain": "Purchasing",
                "event": "SupplierListed",
                "after": "",
                "citations": [{"path": "docs/Purchasing.md", "line": 4, "revision": "REV1"}],
            }
        ],
        "tickets": [
            {
                "id": "ADP-1",
                "title": "Show supplier history",
                "citations": [{"path": "docs/Purchasing.md", "line": 9, "revision": "REV1"}],
            }
        ],
        "citedLines": [
            {"path": "docs/Purchasing.md", "line": 1, "text": "Synthetic Shop purchasing"},
            {"path": "src/Supplier.cs", "line": 12, "text": "public sealed class Supplier"},
            {"path": "src/Supplier.cs", "line": 13, "text": "{"},
            {"path": "src/Supplier.cs", "line": 14, "text": "public Order Order { get; set; }"},
            {"path": "src/Order.cs", "line": 8, "text": "public sealed class Order"},
            {"path": "docs/Purchasing.md", "line": 3, "text": "Purchasing records suppliers"},
            {"path": "docs/Purchasing.md", "line": 4, "text": "SupplierListed is a purchasing event"},
            {"path": "docs/Purchasing.md", "line": 9, "text": "Show supplier history"},
        ],
    }


class EngineLearnTests(unittest.TestCase):
    def setUp(self):
        self.ollama = RecordingServer(ollama_handler([SANITIZER, OVERSEER], chat_router)).start()
        self.api = RecordingServer(api_handler()).start()
        self.temp = tempfile.TemporaryDirectory()
        self.config_path = Path(self.temp.name) / "config.json"
        write_config(self.config_path, self.ollama.url, self.api.url + "/v1/chat")
        self.env = {
            "ENGINE_CONFIG": str(self.config_path),
            "ENGINE_TEST_API_KEY": "test-key-not-for-payload",
        }

    def tearDown(self):
        self.ollama.stop()
        self.api.stop()
        self.temp.cleanup()

    def learn(self, pack: dict, reviewed: bool = True, allow_api: bool = False, session_id: str = ""):
        payload = {
            "schema": "engine.learn.v1",
            "caller": "adapt",
            "reviewed": reviewed,
            "allowApi": allow_api,
            "pack": pack,
        }
        if session_id:
            payload["sessionId"] = session_id
        body = json.dumps(payload)
        result = run_engine(["learn"], stdin=body, env=self.env)
        return result, json.loads(result.stdout)

    def ask_about(self, question: str, allow_api: bool = False, name: str = "Supplier"):
        body = json.dumps(
            {
                "schema": "engine.learn.ask.v1",
                "caller": "adapt",
                "projectKey": "synthetic-shop",
                "question": question,
                "name": name,
                "allowApi": allow_api,
                "pack": sample_pack(),
            }
        )
        result = run_engine(["learn", "ask"], stdin=body, env=self.env)
        return result, json.loads(result.stdout)

    def store_text(self) -> str:
        path = Path(self.temp.name) / "learning" / "synthetic-shop" / "store.json"
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def _clear_store(self) -> None:
        path = Path(self.temp.name) / "learning" / "synthetic-shop" / "store.json"
        if path.is_file():
            path.unlink()

    def test_reviewed_pack_writes_cited_entity_and_link_notes(self):
        result, document = self.learn(sample_pack())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(document["ok"])
        self.assertFalse(document["verified"])
        self.assertEqual(document["route"], "local")
        self.assertGreaterEqual(document["proposed"], 2)
        stored = json.loads(self.store_text())
        names = {note["name"] for note in stored["notes"] if note.get("status") == "proposed"}
        self.assertIn("Supplier", names)
        self.assertIn("Supplier -> Order", names)
        cited = [note for note in stored["notes"] if note.get("status") == "proposed"]
        self.assertTrue(all(note.get("claim") for note in cited))
        self.assertTrue(all(note.get("citedLines") for note in cited))
        self.assertTrue(
            any("public sealed class Supplier" in json.dumps(note.get("citedLines")) for note in cited)
        )
        self.assertEqual(self.api.requests, [])
        self.assertIn("models", document["hardware"])

    def test_unreviewed_pack_does_not_learn(self):
        result, document = self.learn(sample_pack(), reviewed=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(document["code"], "unreviewed_pack")
        self.assertEqual(self.store_text(), "")

    def test_learn_refuses_api_and_makes_no_api_call(self):
        result, document = self.learn(sample_pack(), allow_api=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(document["code"], "api_not_allowed")
        self.assertEqual(self.api.requests, [])

    def test_local_only_learn_makes_no_api_model_call(self):
        result, document = self.learn(sample_pack())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(document["route"], "local")
        self.assertEqual(self.api.requests, [])
        self.assertTrue(self.ollama.requests)

    def test_planted_secret_stays_out_of_store_and_result(self):
        result, document = self.learn(sample_pack(PLANTED_SECRET))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn(PLANTED_SECRET, json.dumps(document))
        self.assertNotIn(PLANTED_SECRET, self.store_text())
        self.assertEqual(self.api.requests, [])

    def test_missing_local_model_fails_learn_without_api(self):
        write_config(
            self.config_path,
            self.ollama.url,
            self.api.url + "/v1/chat",
            sanitizer="missing-sanitizer",
        )
        result, document = self.learn(sample_pack())
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(document["code"], "missing_local_model")
        self.assertEqual(self.api.requests, [])

    def test_three_questions_return_citations_or_unknown(self):
        learned, _ = self.learn(sample_pack())
        self.assertEqual(learned.returncode, 0, learned.stdout + learned.stderr)
        for question in (
            "What does Supplier do?",
            "What does the future look like for Supplier?",
            "How do I improve Supplier?",
        ):
            result, document = self.ask_about(question)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue(document["ok"])
            self.assertFalse(document["verified"])
            self.assertTrue(document["citations"] or document["unknowns"] or document["result"])
            self.assertNotIn(PLANTED_SECRET, json.dumps(document))
            if document.get("reused") and document.get("citations"):
                self.assertTrue(document.get("citedLines"))
        missing, unknown = self.ask_about("What does MissingThing do?", name="MissingThing")
        self.assertEqual(missing.returncode, 0, missing.stdout + missing.stderr)
        self.assertTrue(unknown["unknowns"] or "unknown" in unknown["result"].lower())

    def test_notes_can_be_corrected_and_listed(self):
        learned, document = self.learn(sample_pack())
        self.assertEqual(learned.returncode, 0, learned.stdout + learned.stderr)
        stored = json.loads(self.store_text())
        note_id = stored["notes"][0]["id"]
        listed = run_engine(
            ["notes"],
            stdin=json.dumps(
                {
                    "schema": "engine.notes.v1",
                    "caller": "adapt",
                    "projectKey": "synthetic-shop",
                    "action": "list",
                }
            ),
            env=self.env,
        )
        self.assertEqual(listed.returncode, 0, listed.stdout + listed.stderr)
        corrected = run_engine(
            ["notes"],
            stdin=json.dumps(
                {
                    "schema": "engine.notes.v1",
                    "caller": "adapt",
                    "projectKey": "synthetic-shop",
                    "action": "correct",
                    "id": note_id,
                    "text": "Supplier is the cited purchasing type.",
                }
            ),
            env=self.env,
        )
        self.assertEqual(corrected.returncode, 0, corrected.stdout + corrected.stderr)
        notes = json.loads(corrected.stdout)["notes"]
        self.assertEqual(notes[0]["correction"], "Supplier is the cited purchasing type.")
        self.assertTrue(notes[0]["pinned"])

    def _use_reject_all_models(self) -> None:
        self.ollama.stop()

        def reject_router(payload: dict) -> str:
            messages = payload.get("messages") or []
            system = messages[0]["content"] if messages else ""
            if "local student" in system:
                return json.dumps(
                    {"claim": "", "citations": [], "hypothesis": False, "unknown": True}
                )
            if "local teacher" in system:
                return json.dumps(
                    {
                        "keep": False,
                        "claim": "",
                        "citations": [],
                        "hypothesis": False,
                        "unknown": True,
                        "reason": "uncited",
                    }
                )
            return chat_router(payload)

        self.ollama = RecordingServer(ollama_handler([SANITIZER, OVERSEER], reject_router)).start()
        write_config(self.config_path, self.ollama.url, self.api.url + "/v1/chat")

    def _unknown_supplier_note(self) -> dict:
        stored = json.loads(self.store_text())
        unknown = [
            note
            for note in stored["notes"]
            if note.get("name") == "Supplier" and note.get("status") == "unknown"
        ]
        self.assertTrue(unknown, stored)
        return unknown[0]

    def _shown_supplier_note(self) -> dict:
        stored = json.loads(self.store_text())
        shown = [
            note
            for note in stored["notes"]
            if note.get("name") == "Supplier" and str(note.get("claim") or "").strip()
        ]
        self.assertTrue(shown, stored)
        return shown[0]

    def _correct_note(self, note_id: str, text: str) -> dict:
        corrected = run_engine(
            ["notes"],
            stdin=json.dumps(
                {
                    "schema": "engine.notes.v1",
                    "caller": "adapt",
                    "projectKey": "synthetic-shop",
                    "action": "correct",
                    "id": note_id,
                    "text": text,
                }
            ),
            env=self.env,
        )
        self.assertEqual(corrected.returncode, 0, corrected.stdout + corrected.stderr)
        notes = json.loads(corrected.stdout)["notes"]
        self.assertEqual(notes[0]["correction"], text)
        self.assertTrue(notes[0]["pinned"])
        return notes[0]

    def test_unknown_note_correction_is_returned_by_ask(self):
        self._use_reject_all_models()
        learned, document = self.learn(sample_pack())
        self.assertEqual(learned.returncode, 0, learned.stdout + learned.stderr)
        self.assertEqual(document["notes"], 0)
        note = self._unknown_supplier_note()
        correction = "Supplier records purchasing contacts for this shop."
        saved = self._correct_note(note["id"], correction)
        self.assertEqual(saved["status"], "unknown")
        result, asked = self.ask_about("What does Supplier do?")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(asked["ok"])
        self.assertTrue(asked["reused"])
        self.assertEqual(asked["result"], correction)
        self.assertNotIn("stayed unknown", asked["result"].lower())

    def test_later_learn_keeps_unknown_note_correction(self):
        self._use_reject_all_models()
        learned, document = self.learn(sample_pack())
        self.assertEqual(learned.returncode, 0, learned.stdout + learned.stderr)
        self.assertEqual(document["notes"], 0)
        note = self._unknown_supplier_note()
        correction = "Supplier records purchasing contacts for this shop."
        self._correct_note(note["id"], correction)
        later, later_document = self.learn(sample_pack())
        self.assertEqual(later.returncode, 0, later.stdout + later.stderr)
        self.assertTrue(later_document["ok"])
        stored = json.loads(self.store_text())
        kept = [item for item in stored["notes"] if item.get("id") == note["id"]]
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["correction"], correction)
        self.assertTrue(kept[0]["pinned"])
        self.assertFalse(kept[0].get("stale"))
        result, asked = self.ask_about("What does Supplier do?")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(asked["reused"])
        self.assertEqual(asked["result"], correction)

    def _chat_payloads(self) -> list[dict]:
        payloads = []
        for item in self.ollama.requests:
            if item["path"] == "/api/chat":
                payloads.append(json.loads(item["body"]))
        return payloads

    def test_learn_chat_sends_think_false(self):
        result, document = self.learn(sample_pack())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(document["ok"])
        payloads = self._chat_payloads()
        self.assertTrue(payloads)
        for payload in payloads:
            self.assertIn("think", payload)
            self.assertIs(payload["think"], False)

    def test_large_pack_learn_prompts_stay_under_local_context(self):
        pack = large_pack()
        parsed = parse_pack(pack)
        dumped = json.dumps(parsed, indent=2, sort_keys=True)
        self.assertGreater(estimate_tokens(dumped), LEARN_CONTEXT_TOKENS)
        brief = pack_brief(parsed)
        self.assertLess(learn_prompt_tokens(SANITIZE_SYSTEM, brief), LEARN_PROMPT_TOKEN_LIMIT)
        self.assertLess(learn_prompt_tokens(SANITIZE_SYSTEM, brief), LEARN_CONTEXT_TOKENS)
        chunks = pack_brief_chunks(parsed)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLess(learn_prompt_tokens(SANITIZE_SYSTEM, chunk), LEARN_PROMPT_TOKEN_LIMIT)
            self.assertLess(learn_prompt_tokens(SANITIZE_SYSTEM, chunk), LEARN_CONTEXT_TOKENS)
        focused = pack_brief(parsed, focus="Supplier")
        student_user = f"Name: Supplier\nQuestion: What is Supplier?\nPack:\n{focused}"
        teacher_user = (
            "Name: Supplier\nQuestion: What is Supplier?\n"
            f"Student note:\n{json.dumps({'claim': 'cited', 'citations': []}, sort_keys=True)}\n"
            f"Pack:\n{focused}"
        )
        self.assertLess(learn_prompt_tokens(STUDENT_SYSTEM, student_user), LEARN_PROMPT_TOKEN_LIMIT)
        self.assertLess(learn_prompt_tokens(TEACHER_SYSTEM, teacher_user), LEARN_PROMPT_TOKEN_LIMIT)

        result, document = self.learn(pack)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(document["ok"])
        payloads = self._chat_payloads()
        self.assertTrue(payloads)
        for payload in payloads:
            messages = payload.get("messages") or []
            system = messages[0]["content"] if messages else ""
            user = messages[1]["content"] if len(messages) > 1 else ""
            tokens = learn_prompt_tokens(system, user)
            self.assertLess(tokens, LEARN_PROMPT_TOKEN_LIMIT, tokens)
            self.assertLess(tokens, LEARN_CONTEXT_TOKENS, tokens)
            self.assertIs(payload.get("think"), False)

    def test_learn_retries_once_when_ollama_reports_token_repeat_limit(self):
        repeat_error = {"error": "prediction aborted, token repeat limit reached"}
        chat_calls = {"n": 0}

        def handler(server, method, path, body):
            if method == "GET" and path == "/api/tags":
                return 200, {"models": [{"name": SANITIZER}, {"name": OVERSEER}]}
            if method == "POST" and path == "/api/chat":
                chat_calls["n"] += 1
                if chat_calls["n"] == 1:
                    return 500, repeat_error
                payload = json.loads(body.decode("utf-8") or "{}")
                content = chat_router(payload)
                return 200, {"message": {"role": "assistant", "content": content}}
            return 404, {"error": "not found"}

        self.ollama.stop()
        self.ollama = RecordingServer(handler).start()
        write_config(self.config_path, self.ollama.url, self.api.url + "/v1/chat")
        result, document = self.learn(sample_pack())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(document["ok"])
        chat_bodies = [
            json.loads(item["body"]) for item in self.ollama.requests if item["path"] == "/api/chat"
        ]
        self.assertGreaterEqual(len(chat_bodies), 2)
        self.assertEqual(chat_bodies[0], chat_bodies[1])

    def test_learn_continues_after_token_repeat_limit_on_one_question(self):
        repeat_error = {"error": "prediction aborted, token repeat limit reached"}
        first_entity_question = "What does the shown declaration list for Supplier?"

        def should_soft_fail(payload: dict) -> bool:
            messages = payload.get("messages") or []
            system = messages[0]["content"] if messages else ""
            user = messages[1]["content"] if len(messages) > 1 else ""
            return (
                "local student" in system
                and user.startswith("Name: Supplier\n")
                and f"Question: {first_entity_question}" in user
            )

        def handler(server, method, path, body):
            if method == "GET" and path == "/api/tags":
                return 200, {"models": [{"name": SANITIZER}, {"name": OVERSEER}]}
            if method == "POST" and path == "/api/chat":
                payload = json.loads(body.decode("utf-8") or "{}")
                if should_soft_fail(payload):
                    return 500, repeat_error
                content = chat_router(payload)
                return 200, {"message": {"role": "assistant", "content": content}}
            return 404, {"error": "not found"}

        self.ollama.stop()
        self.ollama = RecordingServer(handler).start()
        write_config(self.config_path, self.ollama.url, self.api.url + "/v1/chat")
        result, document = self.learn(sample_pack())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(document["ok"])
        stored = json.loads(self.store_text())
        failed_notes = [
            note
            for note in stored["notes"]
            if note.get("name") == "Supplier" and note.get("question") == first_entity_question
        ]
        self.assertEqual(len(failed_notes), 1)
        self.assertEqual(failed_notes[0]["status"], "unknown")
        proposed = [note for note in stored["notes"] if note.get("status") == "proposed"]
        self.assertTrue(proposed)
        student_attempts = 0
        for item in self.ollama.requests:
            if item["path"] != "/api/chat":
                continue
            payload = json.loads(item["body"])
            if should_soft_fail(payload):
                student_attempts += 1
        self.assertEqual(student_attempts, 2)

    def _question_chat_handler(self, should_fail, fail_response):
        def handler(server, method, path, body):
            if method == "GET" and path == "/api/tags":
                return 200, {"models": [{"name": SANITIZER}, {"name": OVERSEER}]}
            if method == "POST" and path == "/api/chat":
                payload = json.loads(body.decode("utf-8") or "{}")
                if should_fail(payload):
                    return fail_response
                content = chat_router(payload)
                return 200, {"message": {"role": "assistant", "content": content}}
            return 404, {"error": "not found"}

        return handler

    def _first_supplier_student(self, payload: dict) -> bool:
        messages = payload.get("messages") or []
        system = messages[0]["content"] if messages else ""
        user = messages[1]["content"] if len(messages) > 1 else ""
        return (
            "local student" in system
            and user.startswith("Name: Supplier\n")
            and "Question: What does the shown declaration list for Supplier?" in user
        )

    def _assert_one_question_unknown_and_learn_continued(self, document: dict) -> None:
        self.assertTrue(document["ok"])
        stored = json.loads(self.store_text())
        failed_notes = [
            note
            for note in stored["notes"]
            if note.get("name") == "Supplier" and note.get("question") == "What does the shown declaration list for Supplier?"
        ]
        self.assertEqual(len(failed_notes), 1)
        self.assertEqual(failed_notes[0]["status"], "unknown")
        self.assertEqual(failed_notes[0]["reason"], REASON_CHAT_FAILED)
        self.assertEqual(failed_notes[0]["claim"], "")
        proposed = [note for note in stored["notes"] if note.get("status") == "proposed"]
        self.assertTrue(proposed)
        self.assertTrue(self.store_text())

    def _count_question_attempts(self, should_fail) -> int:
        attempts = 0
        for item in self.ollama.requests:
            if item["path"] != "/api/chat":
                continue
            payload = json.loads(item["body"])
            if should_fail(payload):
                attempts += 1
        return attempts

    def test_learn_continues_after_timeout_on_one_question(self):
        import time
        from unittest.mock import patch

        from engine.learn import parse_learn, run_learn

        def handler(server, method, path, body):
            if method == "GET" and path == "/api/tags":
                return 200, {"models": [{"name": SANITIZER}, {"name": OVERSEER}]}
            if method == "POST" and path == "/api/chat":
                payload = json.loads(body.decode("utf-8") or "{}")
                if self._first_supplier_student(payload):
                    time.sleep(1.0)
                content = chat_router(payload)
                return 200, {"message": {"role": "assistant", "content": content}}
            return 404, {"error": "not found"}

        self.ollama.stop()
        self.ollama = RecordingServer(handler).start()
        write_config(self.config_path, self.ollama.url, self.api.url + "/v1/chat")
        request = parse_learn(
            {
                "schema": "engine.learn.v1",
                "caller": "adapt",
                "reviewed": True,
                "allowApi": False,
                "pack": sample_pack(),
            }
        )
        with (
            patch.dict(os.environ, self.env, clear=False),
            patch("engine.ollama.CHAT_TIMEOUT", 0.3),
            patch("sys.stderr"),
        ):
            document = run_learn(request)
        self._assert_one_question_unknown_and_learn_continued(document)
        self.assertEqual(self._count_question_attempts(self._first_supplier_student), 2)

    def test_learn_continues_after_non_repeat_ollama_error_on_one_question(self):
        other_error = {"error": "llama-server process has terminated: CUDA error"}

        self.ollama.stop()
        self.ollama = RecordingServer(
            self._question_chat_handler(self._first_supplier_student, (500, other_error))
        ).start()
        write_config(self.config_path, self.ollama.url, self.api.url + "/v1/chat")
        result, document = self.learn(sample_pack())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self._assert_one_question_unknown_and_learn_continued(document)
        self.assertEqual(self._count_question_attempts(self._first_supplier_student), 2)

    def test_unreachable_ollama_still_fails_learn(self):
        write_config(self.config_path, "http://127.0.0.1:1", self.api.url + "/v1/chat")
        result, document = self.learn(sample_pack())
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(document["ok"])
        self.assertEqual(document["code"], "ollama_unreachable")
        self.assertEqual(self.store_text(), "")
        self.assertEqual(self.api.requests, [])

    def test_learn_ask_retries_once_then_returns_ollama_error(self):
        def reject_all(payload: dict) -> str:
            messages = payload.get("messages") or []
            system = messages[0]["content"] if messages else ""
            if "local student" in system:
                return json.dumps(
                    {"claim": "", "citations": [], "hypothesis": False, "unknown": True}
                )
            if "local teacher" in system:
                return json.dumps(
                    {
                        "keep": False,
                        "claim": "",
                        "citations": [],
                        "hypothesis": False,
                        "unknown": True,
                        "reason": "uncited",
                    }
                )
            return chat_router(payload)

        self.ollama.stop()
        self.ollama = RecordingServer(ollama_handler([SANITIZER, OVERSEER], reject_all)).start()
        write_config(self.config_path, self.ollama.url, self.api.url + "/v1/chat")
        learned, _ = self.learn(sample_pack())
        self.assertEqual(learned.returncode, 0, learned.stdout + learned.stderr)

        ask_error = {"error": "model runner failed to sample"}
        chat_calls = {"n": 0}

        def handler(server, method, path, body):
            if method == "GET" and path == "/api/tags":
                return 200, {"models": [{"name": SANITIZER}, {"name": OVERSEER}]}
            if method == "POST" and path == "/api/chat":
                chat_calls["n"] += 1
                return 500, ask_error
            return 404, {"error": "not found"}

        self.ollama.stop()
        self.ollama = RecordingServer(handler).start()
        write_config(self.config_path, self.ollama.url, self.api.url + "/v1/chat")
        result, document = self.ask_about("What does Supplier do?")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(document["ok"])
        self.assertEqual(document["code"], "ollama_error")
        self.assertEqual(chat_calls["n"], 2)
        self.assertIn("model runner failed to sample", document["error"])

    def test_sanitize_token_repeat_limit_still_fails_learn(self):
        repeat_error = {"error": "prediction aborted, token repeat limit reached"}

        def handler(server, method, path, body):
            if method == "GET" and path == "/api/tags":
                return 200, {"models": [{"name": SANITIZER}, {"name": OVERSEER}]}
            if method == "POST" and path == "/api/chat":
                payload = json.loads(body.decode("utf-8") or "{}")
                messages = payload.get("messages") or []
                system = messages[0]["content"] if messages else ""
                if "local sanitizer" in system and "filteredBrief" in system:
                    return 500, repeat_error
                content = chat_router(payload)
                return 200, {"message": {"role": "assistant", "content": content}}
            return 404, {"error": "not found"}

        self.ollama.stop()
        self.ollama = RecordingServer(handler).start()
        write_config(self.config_path, self.ollama.url, self.api.url + "/v1/chat")
        result, document = self.learn(sample_pack())
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(document["ok"])
        self.assertEqual(document["code"], "ollama_error")
        self.assertEqual(self.store_text(), "")
        chat_calls = [item for item in self.ollama.requests if item["path"] == "/api/chat"]
        self.assertEqual(len(chat_calls), 2)

    def test_ollama_error_body_follows_http_status_line(self):
        self.ollama.stop()

        def failing_handler(models):
            def handle(server, method, path, body):
                if method == "GET" and path == "/api/tags":
                    return 200, {"models": [{"name": name} for name in models]}
                if method == "POST" and path == "/api/chat":
                    return 400, {"error": "model runner failed to sample"}
                return 404, {"error": "not found"}

            return handle

        self.ollama = RecordingServer(failing_handler([SANITIZER, OVERSEER])).start()
        write_config(self.config_path, self.ollama.url, self.api.url + "/v1/chat")
        result, document = self.learn(sample_pack())
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(document["ok"])
        self.assertEqual(document["code"], "ollama_error")
        error = document["error"]
        self.assertIn("HTTP 400 from ", error)
        self.assertIn("/api/chat", error)
        status_at = error.index("HTTP 400 from ")
        body_at = error.index("model runner failed to sample")
        self.assertGreater(body_at, status_at)
        self.assertIn(": {", error)
        self.assertIn('"error"', error)
        self.assertEqual(self.api.requests, [])
        chat_calls = [item for item in self.ollama.requests if item["path"] == "/api/chat"]
        self.assertEqual(len(chat_calls), 2)

    def _progress_documents(self, stderr: str) -> list[dict]:
        documents = []
        for line in stderr.splitlines():
            if not line.startswith(LEARN_PROGRESS_PREFIX):
                continue
            documents.append(json.loads(line[len(LEARN_PROGRESS_PREFIX) :]))
        return documents

    def _expected_learn_total(self, pack: dict) -> tuple[int, int, int]:
        parsed = parse_pack(pack)
        chunks = len(pack_brief_chunks(parsed))
        asked, _not_yet = build_learn_questions(parsed)
        questions = min(12, len(asked))
        return chunks, questions, chunks + questions

    def test_ollama_chat_timeout_is_300_seconds(self):
        self.assertEqual(CHAT_TIMEOUT, 300.0)
        from unittest.mock import patch

        from engine.config import load_config
        from engine.ollama import chat

        captured = {}

        def fake_post(url, payload, headers=None, timeout=60.0):
            captured["url"] = url
            captured["timeout"] = timeout
            captured["think"] = payload.get("think")
            return {"message": {"role": "assistant", "content": "{}"}}

        with patch.dict(os.environ, self.env, clear=False):
            config = load_config()
        with patch("engine.ollama.require_model"), patch("engine.ollama.post_json", side_effect=fake_post):
            chat(config, SANITIZER, "system", "user", json_mode=True, think=False)
        self.assertEqual(captured["timeout"], 300.0)
        self.assertTrue(str(captured["url"]).endswith("/api/chat"))
        self.assertIs(captured["think"], False)

    def test_learn_writes_progress_lines_on_stderr(self):
        pack = sample_pack()
        chunks, questions, total = self._expected_learn_total(pack)
        result, document = self.learn(pack)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(document["ok"])
        self.assertEqual(document["schema"], "engine.learn.result.v1")
        json.loads(result.stdout)
        progress = self._progress_documents(result.stderr)
        self.assertTrue(progress)
        self.assertNotIn(LEARN_PROGRESS_PREFIX, result.stdout)
        self.assertEqual(progress[0]["schema"], LEARN_PROGRESS_SCHEMA)
        self.assertEqual(progress[0]["completed"], 0)
        self.assertEqual(progress[0]["total"], total)
        self.assertEqual(progress[0]["step"], 1)
        self.assertIn("Sanitize chunk 1 of", progress[0]["label"])
        sanitize_labels = [item["label"] for item in progress if str(item["label"]).startswith("Sanitize chunk")]
        question_labels = [item["label"] for item in progress if str(item["label"]).startswith("Question ")]
        self.assertEqual(len(sanitize_labels), chunks)
        self.assertEqual(len(question_labels), questions)
        for index, item in enumerate(progress, start=1):
            self.assertEqual(item["schema"], LEARN_PROGRESS_SCHEMA)
            self.assertEqual(item["total"], total)
            self.assertIsInstance(item["step"], int)
            self.assertIsInstance(item["completed"], int)
            self.assertIsInstance(item["label"], str)
            self.assertTrue(item["label"])
            self.assertGreaterEqual(item["completed"], 0)
            self.assertLessEqual(item["completed"], total)
            self.assertLessEqual(item["step"], total)
        self.assertEqual(progress[-1]["completed"], total)
        self.assertEqual(progress[-1]["step"], total)
        self.assertEqual(progress[-1]["label"], "Learn finished")
        self.assertGreaterEqual(len(progress), chunks + questions + 1)

    def test_large_pack_progress_covers_each_sanitize_chunk(self):
        pack = large_pack()
        chunks, questions, total = self._expected_learn_total(pack)
        self.assertGreater(chunks, 1)
        result, document = self.learn(pack)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(document["ok"])
        progress = self._progress_documents(result.stderr)
        sanitize_labels = [item["label"] for item in progress if str(item["label"]).startswith("Sanitize chunk")]
        question_labels = [item["label"] for item in progress if str(item["label"]).startswith("Question ")]
        self.assertEqual(sanitize_labels, [f"Sanitize chunk {index} of {chunks}" for index in range(1, chunks + 1)])
        self.assertEqual(len(question_labels), questions)
        self.assertEqual(progress[0]["total"], total)
        self.assertEqual(progress[-1]["completed"], total)
        json.loads(result.stdout)

    def _learn_with_chat(self, chat) -> tuple:
        self.ollama.stop()
        self.ollama = RecordingServer(ollama_handler([SANITIZER, OVERSEER], chat)).start()
        write_config(self.config_path, self.ollama.url, self.api.url + "/v1/chat")
        return self.learn(sample_pack())

    def _supplier_notes(self) -> list[dict]:
        stored = json.loads(self.store_text())
        return [note for note in stored["notes"] if note.get("name") == "Supplier"]

    def _notes_action(self, action: str, note_id: str, text: str = "") -> dict:
        result = run_engine(
            ["notes"],
            stdin=json.dumps(
                {
                    "schema": "engine.notes.v1",
                    "caller": "adapt",
                    "projectKey": "synthetic-shop",
                    "action": action,
                    "id": note_id,
                    "text": text,
                }
            ),
            env=self.env,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return json.loads(result.stdout)

    def _confirm_proposed(self) -> None:
        stored = json.loads(self.store_text())
        for note in stored["notes"]:
            if note.get("status") == "proposed" and note.get("claim"):
                self._notes_action("confirm", note["id"])

    def _retry(self, note_id: str, pack: dict | None = None):
        body = json.dumps(
            {
                "schema": "engine.learn.v1",
                "caller": "adapt",
                "reviewed": True,
                "allowApi": False,
                "retryId": note_id,
                "pack": pack or sample_pack(),
            }
        )
        result = run_engine(["learn"], stdin=body, env=self.env)
        return result, json.loads(result.stdout)

    def test_unknown_learn_notes_keep_reject_reasons(self):
        cite = {"path": "src/Supplier.cs", "line": 12}

        def citations_router(payload: dict) -> str:
            system = (payload.get("messages") or [{}])[0].get("content") or ""
            if "local student" in system:
                return json.dumps(
                    {"claim": "", "citations": [], "hypothesis": False, "unknown": True}
                )
            if "local teacher" in system:
                return json.dumps(
                    {
                        "keep": False,
                        "claim": "",
                        "citations": [],
                        "hypothesis": False,
                        "unknown": True,
                        "reason": "uncited",
                    }
                )
            return chat_router(payload)

        result, document = self._learn_with_chat(citations_router)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(document["notes"], 0)
        unknown = self._unknown_supplier_note()
        self.assertEqual(unknown["reason"], REASON_STUDENT_UNKNOWN)
        self.assertEqual(unknown["claim"], "")
        self.assertTrue(unknown.get("citedLines"))
        shown_paths = {str(item.get("path") or "") for item in unknown.get("citedLines") or []}
        self.assertEqual(shown_paths, {"src/Supplier.cs"})

        def student_json_router(payload: dict) -> str:
            system = (payload.get("messages") or [{}])[0].get("content") or ""
            if "local student" in system:
                return "not json"
            return chat_router(payload)

        self._clear_store()
        result, document = self._learn_with_chat(student_json_router)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        shown = self._shown_supplier_note()
        self.assertEqual(shown["reason"], REASON_STUDENT_JSON)
        self.assertTrue(shown.get("claim"))

        def teacher_json_router(payload: dict) -> str:
            system = (payload.get("messages") or [{}])[0].get("content") or ""
            if "local teacher" in system:
                return "not json"
            return chat_router(payload)

        self._clear_store()
        result, document = self._learn_with_chat(teacher_json_router)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        shown = self._shown_supplier_note()
        self.assertEqual(shown["reason"], REASON_TEACHER_JSON)
        self.assertTrue(shown.get("claim"))

        def student_unknown_router(payload: dict) -> str:
            system = (payload.get("messages") or [{}])[0].get("content") or ""
            if "local student" in system:
                return json.dumps(
                    {
                        "claim": "public sealed class Supplier",
                        "citations": [cite],
                        "hypothesis": False,
                        "unknown": True,
                    }
                )
            if "local teacher" in system:
                return json.dumps(
                    {
                        "keep": False,
                        "claim": "public sealed class Supplier",
                        "citations": [cite],
                        "hypothesis": False,
                        "unknown": True,
                        "reason": "no",
                    }
                )
            return chat_router(payload)

        self._clear_store()
        result, document = self._learn_with_chat(student_unknown_router)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        shown = self._shown_supplier_note()
        self.assertEqual(shown["claim"], "public sealed class Supplier")
        self.assertEqual(shown["reason"], REASON_TEACHER_KEEP)

        def teacher_keep_router(payload: dict) -> str:
            system = (payload.get("messages") or [{}])[0].get("content") or ""
            if "local student" in system:
                return json.dumps(
                    {
                        "claim": "public sealed class Supplier",
                        "citations": [cite],
                        "hypothesis": False,
                        "unknown": False,
                    }
                )
            if "local teacher" in system:
                return json.dumps(
                    {
                        "keep": False,
                        "claim": "public sealed class Supplier",
                        "citations": [cite],
                        "hypothesis": False,
                        "unknown": False,
                        "reason": "teacher said no",
                    }
                )
            return chat_router(payload)

        self._clear_store()
        result, document = self._learn_with_chat(teacher_keep_router)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        shown = self._shown_supplier_note()
        self.assertEqual(shown["claim"], "public sealed class Supplier")
        self.assertEqual(shown["reason"], REASON_TEACHER_KEEP)

    def test_digit_string_citation_lines_are_stored_as_integers(self):
        def string_line_router(payload: dict) -> str:
            system = (payload.get("messages") or [{}])[0].get("content") or ""
            user = (payload.get("messages") or [{}, {}])[1].get("content") or ""
            citation = {"path": "src/Supplier.cs", "line": "12"}
            claim = "public sealed class Supplier"
            if user.startswith("Name: Order\n"):
                citation = {"path": "src/Order.cs", "line": "8"}
                claim = "public sealed class Order"
            if "local student" in system:
                return json.dumps(
                    {
                        "claim": claim,
                        "citations": [citation],
                        "hypothesis": False,
                        "unknown": False,
                    }
                )
            if "local teacher" in system:
                return json.dumps(
                    {
                        "keep": True,
                        "claim": claim,
                        "citations": [citation],
                        "hypothesis": False,
                        "unknown": False,
                        "reason": "cited",
                    }
                )
            return chat_router(payload)

        result, document = self._learn_with_chat(string_line_router)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertGreaterEqual(document["proposed"], 1)
        kept = [note for note in self._supplier_notes() if note.get("status") == "proposed"]
        self.assertTrue(kept)
        for note in kept:
            self.assertTrue(note["citations"])
            for citation in note["citations"]:
                self.assertIsInstance(citation["line"], int)
                self.assertEqual(citation["line"], 12)

    def test_teacher_keep_survives_student_unknown_flag(self):
        cite = {"path": "src/Supplier.cs", "line": 12}

        def student_unknown_teacher_keep(payload: dict) -> str:
            system = (payload.get("messages") or [{}])[0].get("content") or ""
            user = (payload.get("messages") or [{}, {}])[1].get("content") or ""
            citation = cite
            claim = "public sealed class Supplier"
            if user.startswith("Name: Order\n"):
                citation = {"path": "src/Order.cs", "line": 8}
                claim = "public sealed class Order"
            if "local student" in system:
                return json.dumps(
                    {
                        "claim": claim,
                        "citations": [citation],
                        "hypothesis": False,
                        "unknown": True,
                    }
                )
            if "local teacher" in system:
                teacher_cite = citation
                return json.dumps(
                    {
                        "keep": True,
                        "claim": claim,
                        "citations": [teacher_cite],
                        "hypothesis": False,
                        "unknown": False,
                        "reason": "citation in pack",
                    }
                )
            return chat_router(payload)

        result, document = self._learn_with_chat(student_unknown_teacher_keep)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertGreaterEqual(document["proposed"], 1)
        kept = [note for note in self._supplier_notes() if note.get("status") == "proposed"]
        self.assertTrue(kept)
        self.assertTrue(all(note.get("claim") for note in kept))
        self.assertTrue(all(note.get("citations") for note in kept))

    def test_learn_builds_project_questions_from_the_pack(self):
        planned, _not_yet = build_learn_questions(parse_pack(sample_pack()))
        questions = [item["question"] for item in planned]
        names = {item["name"] for item in planned}
        self.assertIn("What is the shown name of Synthetic Shop?", questions)
        self.assertIn("What does the shown declaration list for Supplier?", questions)
        self.assertIn("How does Supplier link to Order?", questions)
        self.assertIn("What cited gap is visible for Order?", questions)
        self.assertIn("Supplier", names)
        self.assertIn("Supplier -> Order", names)
        self.assertNotIn("What is Supplier?", questions)
        self.assertNotIn("What is this entity, area, or feature?", questions)
        self.assertNotIn("What future does the project already name for it?", questions)

    def test_parse_pack_keeps_surface_and_cited_lines(self):
        pack = sample_pack()
        pack["surface"] = ["HTTP controllers: Authentication"]
        pack["citedLines"] = [
            {"path": "docs/Purchasing.md", "line": 1, "text": "Synthetic Shop Authentication controller"},
            {"path": "src/Supplier.cs", "line": 12, "text": "public sealed class Supplier"},
        ]
        parsed = parse_pack(pack)
        self.assertEqual(parsed["surface"], ["HTTP controllers: Authentication"])
        self.assertEqual(parsed["citedLines"][1]["text"], "public sealed class Supplier")
        self.assertIn("HTTP controllers: Authentication", pack_brief(parsed))
        planned, _not_yet = build_learn_questions(parsed)
        self.assertIn("What HTTP controllers or entry files are shown for Synthetic Shop?", [item["question"] for item in planned])

    def test_second_learn_skips_kept_cited_notes(self):
        first, document = self.learn(sample_pack())
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        self.assertGreaterEqual(document["proposed"], 1)
        self._confirm_proposed()
        before = len(self._chat_payloads())
        later, later_document = self.learn(sample_pack())
        self.assertEqual(later.returncode, 0, later.stdout + later.stderr)
        self.assertTrue(later_document["ok"])
        student_calls = 0
        for payload in self._chat_payloads()[before:]:
            system = ((payload.get("messages") or [{}])[0].get("content") or "")
            if "local student" in system:
                student_calls += 1
        self.assertEqual(student_calls, 0)

    def test_teacher_keep_must_be_json_boolean(self):
        cite = {"path": "src/Supplier.cs", "line": 12}

        def string_keep_router(payload: dict) -> str:
            system = (payload.get("messages") or [{}])[0].get("content") or ""
            if "local student" in system:
                return json.dumps(
                    {
                        "claim": "public sealed class Supplier",
                        "citations": [cite],
                        "hypothesis": False,
                        "unknown": False,
                    }
                )
            if "local teacher" in system:
                return json.dumps(
                    {
                        "keep": "true",
                        "claim": "public sealed class Supplier",
                        "citations": [cite],
                        "hypothesis": False,
                        "unknown": False,
                        "reason": "string keep",
                    }
                )
            return chat_router(payload)

        result, document = self._learn_with_chat(string_keep_router)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        shown = [note for note in self._supplier_notes() if note.get("claim")]
        self.assertTrue(shown)
        self.assertEqual(shown[0]["reason"], REASON_TEACHER_KEEP)
        self.assertEqual(shown[0]["status"], "proposed")

    def test_later_unknown_does_not_overwrite_accepted_cited_note(self):
        first, document = self.learn(sample_pack())
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        self._confirm_proposed()
        stored = json.loads(self.store_text())
        accepted = [
            note
            for note in stored["notes"]
            if note.get("name") == "Supplier" and note.get("status") == "accepted"
        ]
        self.assertTrue(accepted)
        kept_ids = {note["id"]: note["claim"] for note in accepted}
        self._use_reject_all_models()
        later, later_document = self.learn(sample_pack())
        self.assertEqual(later.returncode, 0, later.stdout + later.stderr)
        self.assertTrue(later_document["ok"])
        stored = json.loads(self.store_text())
        for note_id, claim in kept_ids.items():
            match = [note for note in stored["notes"] if note.get("id") == note_id]
            self.assertEqual(len(match), 1)
            self.assertEqual(match[0]["status"], "accepted")
            self.assertEqual(match[0]["claim"], claim)
            self.assertTrue(match[0]["citations"])

    def test_followup_may_use_redacted_cited_line_excerpt(self):
        pack = sample_pack()
        pack["citedLines"] = [
            {
                "path": "src/Supplier.cs",
                "line": 12,
                "text": f"public sealed class Supplier {{ api_key={PLANTED_SECRET}; }}",
            }
        ]
        cite = {"path": "src/Supplier.cs", "line": 12}

        def followup_router(payload: dict) -> str:
            messages = payload.get("messages") or []
            system = messages[0]["content"] if messages else ""
            user = messages[1]["content"] if len(messages) > 1 else ""
            if "local student" in system:
                if "Follow-up: yes" in user and "public sealed class Supplier" in user:
                    return json.dumps(
                        {
                            "claim": "public sealed class Supplier",
                            "citations": [cite],
                            "hypothesis": False,
                            "unknown": False,
                        }
                    )
                return json.dumps(
                    {"claim": "", "citations": [], "hypothesis": False, "unknown": True}
                )
            if "local teacher" in system:
                if "Follow-up: yes" in user and "public sealed class Supplier" in user:
                    return json.dumps(
                        {
                            "keep": True,
                            "claim": "public sealed class Supplier",
                            "citations": [cite],
                            "hypothesis": False,
                            "unknown": False,
                            "reason": "cited line",
                        }
                    )
                return json.dumps(
                    {
                        "keep": False,
                        "claim": "",
                        "citations": [],
                        "hypothesis": False,
                        "unknown": True,
                        "reason": "uncited",
                    }
                )
            return chat_router(payload)

        self.ollama.stop()
        self.ollama = RecordingServer(ollama_handler([SANITIZER, OVERSEER], followup_router)).start()
        write_config(self.config_path, self.ollama.url, self.api.url + "/v1/chat")
        result, document = self.learn(pack)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertGreaterEqual(document["proposed"], 1)
        kept = [note for note in self._supplier_notes() if note.get("status") == "proposed"]
        self.assertTrue(kept)
        self.assertNotIn(PLANTED_SECRET, json.dumps(document))
        self.assertNotIn(PLANTED_SECRET, self.store_text())
        followups = []
        first_passes = []
        for payload in self._chat_payloads():
            messages = payload.get("messages") or []
            system = messages[0]["content"] if messages else ""
            user = messages[1]["content"] if len(messages) > 1 else ""
            if "local student" not in system or not user.startswith("Name: Supplier\n"):
                continue
            if "Follow-up: yes" in user:
                followups.append(user)
            else:
                first_passes.append(user)
        self.assertTrue(first_passes)
        self.assertTrue(followups)
        self.assertTrue(any("public sealed class Supplier" in item for item in first_passes))
        self.assertTrue(any("public sealed class Supplier" in item for item in followups))
        self.assertTrue(all(PLANTED_SECRET not in item for item in first_passes))
        self.assertTrue(all(PLANTED_SECRET not in item for item in followups))

    def test_first_pass_shows_redacted_cited_line(self):
        pack = sample_pack()
        pack["citedLines"][1]["text"] = f"public sealed class Supplier {{ api_key={PLANTED_SECRET}; }}"
        result, document = self.learn(pack)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(document["ok"])
        first_passes = []
        for payload in self._chat_payloads():
            messages = payload.get("messages") or []
            system = messages[0]["content"] if messages else ""
            user = messages[1]["content"] if len(messages) > 1 else ""
            if "local student" not in system and "local teacher" not in system:
                continue
            if "Follow-up: yes" in user:
                continue
            first_passes.append(user)
        self.assertTrue(first_passes)
        self.assertTrue(any("public sealed class Supplier" in item for item in first_passes))
        self.assertTrue(all(PLANTED_SECRET not in item for item in first_passes))
        stored = json.loads(self.store_text())
        proposed = [note for note in stored["notes"] if note.get("status") == "proposed"]
        self.assertTrue(proposed)
        self.assertTrue(all(note.get("citedLines") for note in proposed))
        self.assertTrue(all(note.get("claim") for note in proposed))
        self.assertNotIn(PLANTED_SECRET, self.store_text())

    def test_present_citation_without_line_support_is_refused(self):
        cite = {"path": "src/Supplier.cs", "line": 12}

        def unsupported_router(payload: dict) -> str:
            system = (payload.get("messages") or [{}])[0].get("content") or ""
            if "local student" in system:
                return json.dumps(
                    {
                        "claim": "Supplier records purchasing contacts for this shop.",
                        "citations": [cite],
                        "hypothesis": False,
                        "unknown": False,
                    }
                )
            if "local teacher" in system:
                return json.dumps(
                    {
                        "keep": True,
                        "claim": "Supplier records purchasing contacts for this shop.",
                        "citations": [cite],
                        "hypothesis": False,
                        "unknown": False,
                        "reason": "citation in pack",
                    }
                )
            return chat_router(payload)

        result, document = self._learn_with_chat(unsupported_router)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(document["notes"], 0)
        hidden = [note for note in self._supplier_notes() if note.get("reason") == REASON_SUPPORT]
        self.assertTrue(hidden)
        self.assertEqual(hidden[0]["claim"], "")
        self.assertEqual(hidden[0]["status"], "unknown")
        self.assertTrue(hidden[0].get("citedLines"))
        self.assertFalse(any(note.get("claim") == "Supplier records purchasing contacts for this shop." for note in self._supplier_notes()))

    def test_later_ask_retrieves_needed_cited_slices(self):
        learned, document = self.learn(sample_pack())
        self.assertEqual(learned.returncode, 0, learned.stdout + learned.stderr)
        self.assertGreaterEqual(document["proposed"], 2)
        self._confirm_proposed()
        stored = json.loads(self.store_text())
        accepted = [
            note
            for note in stored["notes"]
            if note.get("status") == "accepted" and "Supplier" in str(note.get("name") or "")
        ]
        self.assertGreaterEqual(len(accepted), 2)
        result, asked = self.ask_about("What does Supplier do?")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(asked["ok"])
        self.assertTrue(asked["reused"])
        self.assertTrue(asked.get("citedLines"))
        self.assertTrue(any("public sealed class Supplier" in str(item.get("text") or "") for item in asked["citedLines"]))
        claims = [str(note.get("claim") or "") for note in accepted if note.get("claim")]
        self.assertIn("public sealed class Supplier", claims)
        self.assertIn("sealed class Supplier", claims)
        self.assertIn("public sealed class Supplier", asked["result"])
        self.assertIn("sealed class Supplier", asked["result"])
        self.assertGreaterEqual(len(asked.get("citations") or []), 1)

    def test_upsert_does_not_replace_accepted_cited_note_with_unknown(self):
        from unittest.mock import patch

        from engine.store import empty_store, upsert_note

        store = empty_store("synthetic-shop", "Synthetic Shop")
        accepted = {
            "id": "note-keep",
            "name": "Supplier",
            "question": "What is Supplier?",
            "claim": "Supplier is the cited purchasing type.",
            "citations": [{"path": "src/Supplier.cs", "line": 12}],
            "status": "accepted",
            "evidenceRevision": "REV1",
            "pinned": False,
        }
        unknown = {
            "id": "note-keep",
            "name": "Supplier",
            "question": "What is Supplier?",
            "claim": "",
            "citations": [],
            "status": "unknown",
            "evidenceRevision": "REV1",
            "pinned": False,
        }
        with patch.dict(os.environ, self.env, clear=False):
            upsert_note(store, accepted)
            kept = upsert_note(store, unknown)
        self.assertEqual(kept["status"], "accepted")
        self.assertEqual(kept["claim"], "Supplier is the cited purchasing type.")
        self.assertTrue(kept["citations"])

    def test_declaration_block_is_shown_not_only_the_class_header(self):
        pack = sample_pack()
        pack["citedLines"] = [
            {"path": "src/Supplier.cs", "line": 12, "text": "public sealed class Supplier"},
            {"path": "src/Supplier.cs", "line": 13, "text": "{"},
            {"path": "src/Supplier.cs", "line": 14, "text": "public string Id { get; set; }"},
            {"path": "src/Supplier.cs", "line": 15, "text": "public void UpdateDescription() { }"},
            {"path": "src/Order.cs", "line": 8, "text": "public sealed class Order"},
            {"path": "docs/Purchasing.md", "line": 3, "text": "Purchasing records suppliers"},
            {"path": "docs/Purchasing.md", "line": 4, "text": "SupplierListed is a purchasing event"},
            {"path": "docs/Purchasing.md", "line": 9, "text": "Show supplier history"},
        ]
        planned, _not_yet = build_learn_questions(parse_pack(pack))
        questions = [item["question"] for item in planned]
        self.assertIn("Does a cited method on Supplier throw or stay empty?", questions)
        result, document = self.learn(pack)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(document["ok"])
        first_passes = []
        for payload in self._chat_payloads():
            messages = payload.get("messages") or []
            system = messages[0]["content"] if messages else ""
            user = messages[1]["content"] if len(messages) > 1 else ""
            if "local student" in system and user.startswith("Name: Supplier\n"):
                first_passes.append(user)
        self.assertTrue(first_passes)
        self.assertTrue(any("public string Id { get; set; }" in item for item in first_passes))
        self.assertTrue(any("UpdateDescription" in item for item in first_passes))
        stored = json.loads(self.store_text())
        shown = [note for note in stored["notes"] if note.get("name") == "Supplier" and note.get("claim")]
        self.assertTrue(shown)
        block = json.dumps(shown[0].get("citedLines"))
        self.assertIn("public sealed class Supplier", block)
        self.assertIn("public string Id { get; set; }", block)

    def test_no_without_correction_stores_rejected_answer_and_retries(self):
        learned, document = self.learn(sample_pack())
        self.assertEqual(learned.returncode, 0, learned.stdout + learned.stderr)
        note = next(item for item in self._supplier_notes() if item.get("claim"))
        shown = note["claim"]
        rejected = self._notes_action("reject", note["id"])
        saved = rejected["notes"][0]
        self.assertEqual(saved["status"], "rejected")
        self.assertIn(shown, saved.get("rejectedAnswers") or [])
        self.assertEqual(saved["question"], note["question"])
        self.assertTrue(saved.get("citedLines"))
        self.assertEqual(saved["evidenceRevision"], "REV1")
        self.assertFalse(saved.get("correction"))

        def different_reading(payload: dict) -> str:
            system = (payload.get("messages") or [{}])[0].get("content") or ""
            user = (payload.get("messages") or [{}, {}])[1].get("content") or ""
            cite = {"path": "src/Supplier.cs", "line": 12}
            if "local student" in system or "local teacher" in system:
                claim = "sealed class Supplier"
                if shown == claim:
                    claim = "public sealed class Supplier"
                body = {
                    "claim": claim,
                    "citations": [cite],
                    "hypothesis": False,
                    "unknown": False,
                }
                if "local teacher" in system:
                    body.update({"keep": True, "reason": "cited line"})
                self.assertIn("Rejected answers:", user)
                self.assertIn(shown, user)
                self.assertIn("public sealed class Supplier", user)
                return json.dumps(body)
            return chat_router(payload)

        self.ollama.stop()
        self.ollama = RecordingServer(ollama_handler([SANITIZER, OVERSEER], different_reading)).start()
        write_config(self.config_path, self.ollama.url, self.api.url + "/v1/chat")
        retried, retry_document = self._retry(note["id"])
        self.assertEqual(retried.returncode, 0, retried.stdout + retried.stderr)
        self.assertTrue(retry_document["ok"])
        stored = json.loads(self.store_text())
        updated = next(item for item in stored["notes"] if item.get("id") == note["id"])
        self.assertEqual(updated["status"], "proposed")
        self.assertTrue(updated.get("claim"))
        self.assertNotEqual(updated["claim"], shown)
        self.assertIn(shown, updated.get("rejectedAnswers") or [])

    def test_same_rejected_answer_is_not_offered_again(self):
        learned, _document = self.learn(sample_pack())
        self.assertEqual(learned.returncode, 0, learned.stdout + learned.stderr)
        note = next(item for item in self._supplier_notes() if item.get("claim"))
        shown = note["claim"]
        self._notes_action("reject", note["id"])

        def repeat_reading(payload: dict) -> str:
            system = (payload.get("messages") or [{}])[0].get("content") or ""
            cite = {"path": "src/Supplier.cs", "line": 12}
            if "local student" in system or "local teacher" in system:
                body = {
                    "claim": shown,
                    "citations": [cite],
                    "hypothesis": False,
                    "unknown": False,
                }
                if "local teacher" in system:
                    body.update({"keep": True, "reason": "cited line"})
                return json.dumps(body)
            return chat_router(payload)

        self.ollama.stop()
        self.ollama = RecordingServer(ollama_handler([SANITIZER, OVERSEER], repeat_reading)).start()
        write_config(self.config_path, self.ollama.url, self.api.url + "/v1/chat")
        retried, retry_document = self._retry(note["id"])
        self.assertEqual(retried.returncode, 0, retried.stdout + retried.stderr)
        self.assertTrue(retry_document["ok"])
        stored = json.loads(self.store_text())
        updated = next(item for item in stored["notes"] if item.get("id") == note["id"])
        self.assertNotEqual(updated.get("claim"), shown)
        self.assertIn(shown, updated.get("rejectedAnswers") or [])

    def test_retry_bound_leaves_the_question_unknown(self):
        learned, _document = self.learn(sample_pack())
        self.assertEqual(learned.returncode, 0, learned.stdout + learned.stderr)
        note = next(item for item in self._supplier_notes() if item.get("claim"))
        readings = ["class Supplier", "Supplier", "public class Supplier"]
        current = note
        for index, claim in enumerate(readings):
            shown = current["claim"]
            self._notes_action("reject", current["id"])

            def next_reading(payload: dict, claim=claim) -> str:
                system = (payload.get("messages") or [{}])[0].get("content") or ""
                cite = {"path": "src/Supplier.cs", "line": 12}
                if "local student" in system or "local teacher" in system:
                    body = {
                        "claim": claim,
                        "citations": [cite],
                        "hypothesis": False,
                        "unknown": False,
                    }
                    if "local teacher" in system:
                        body.update({"keep": True, "reason": "cited line"})
                    return json.dumps(body)
                return chat_router(payload)

            self.ollama.stop()
            self.ollama = RecordingServer(ollama_handler([SANITIZER, OVERSEER], next_reading)).start()
            write_config(self.config_path, self.ollama.url, self.api.url + "/v1/chat")
            if index < 2:
                retried, retry_document = self._retry(current["id"])
                self.assertEqual(retried.returncode, 0, retried.stdout + retried.stderr)
                self.assertTrue(retry_document["ok"])
                stored = json.loads(self.store_text())
                current = next(item for item in stored["notes"] if item.get("id") == note["id"])
                self.assertEqual(current["status"], "proposed")
                self.assertNotEqual(current.get("claim"), shown)
            else:
                stored = json.loads(self.store_text())
                current = next(item for item in stored["notes"] if item.get("id") == note["id"])
                self.assertEqual(current["status"], "unknown")
                self.assertEqual(current["reason"], "retry bound reached")
                self.assertTrue(current.get("rejectedAnswers"))

    def test_yes_stores_the_shown_answer_as_confirmed(self):
        learned, _document = self.learn(sample_pack())
        self.assertEqual(learned.returncode, 0, learned.stdout + learned.stderr)
        note = next(item for item in self._supplier_notes() if item.get("claim"))
        confirmed = self._notes_action("confirm", note["id"])
        saved = confirmed["notes"][0]
        self.assertEqual(saved["status"], "accepted")
        self.assertTrue(saved.get("confirmed"))
        self.assertEqual(saved["claim"], note["claim"])

    def test_empty_citations_do_not_show_the_first_pack_block(self):
        from engine.pack import cited_line_excerpts, cited_line_records

        parsed = parse_pack(sample_pack())
        self.assertEqual(cited_line_records(parsed, []), [])
        self.assertEqual(cited_line_excerpts(parsed), [])

    def test_name_lookup_matches_exactly_not_by_substring(self):
        from engine.pack import cited_line_excerpts

        pack = sample_pack()
        pack["entities"].append(
            {
                "name": "ISupplierRepository",
                "kind": "type",
                "area": "Purchasing",
                "facts": ["ISupplierRepository lists Supplier."],
                "citations": [{"path": "src/ISupplierRepository.cs", "line": 4, "revision": "REV1"}],
            }
        )
        pack["citedLines"].extend(
            [
                {"path": "src/ISupplierRepository.cs", "line": 4, "text": "public interface ISupplierRepository"},
                {"path": "src/ISupplierRepository.cs", "line": 5, "text": "{"},
                {"path": "src/ISupplierRepository.cs", "line": 6, "text": "Supplier Load();"},
            ]
        )
        parsed = parse_pack(pack)
        excerpts = cited_line_excerpts(parsed, "Supplier")
        self.assertTrue(any("src/Supplier.cs" in item for item in excerpts))
        self.assertFalse(any("ISupplierRepository.cs" in item for item in excerpts))
        interface = cited_line_excerpts(
            parsed, "ISupplierRepository", [{"path": "src/ISupplierRepository.cs", "line": 4}]
        )
        self.assertTrue(any("ISupplierRepository.cs" in item for item in interface))
        self.assertFalse(any("src/Supplier.cs:" in item for item in interface))

    def test_throw_question_needs_a_throw_or_empty_method(self):
        planned, _not_yet = build_learn_questions(parse_pack(sample_pack()))
        questions = [item["question"] for item in planned]
        self.assertNotIn("Does a cited method on Supplier throw or stay empty?", questions)
        pack = sample_pack()
        pack["citedLines"].append(
            {"path": "src/Supplier.cs", "line": 15, "text": "public void UpdateDescription() { }"}
        )
        planned, _not_yet = build_learn_questions(parse_pack(pack))
        self.assertIn(
            "Does a cited method on Supplier throw or stay empty?",
            [item["question"] for item in planned],
        )

    def test_project_name_question_needs_the_name_on_a_shown_line(self):
        pack = sample_pack()
        pack["citedLines"] = [item for item in pack["citedLines"] if "Synthetic Shop" not in item["text"]]
        planned, _not_yet = build_learn_questions(parse_pack(pack))
        self.assertNotIn(
            "What is the shown name of Synthetic Shop?",
            [item["question"] for item in planned],
        )

    def test_each_question_is_asked_once(self):
        planned, _not_yet = build_learn_questions(parse_pack(sample_pack()))
        questions = [item["question"] for item in planned]
        self.assertEqual(len(questions), len(set(questions)))
        self.assertEqual(questions.count("How does Supplier link to Order?"), 1)

    def test_citation_path_matches_the_shown_lines(self):
        pack = sample_pack()
        pack["entities"].append(
            {
                "name": "ISupplierRepository",
                "kind": "type",
                "area": "Purchasing",
                "facts": ["ISupplierRepository lists Supplier."],
                "citations": [{"path": "src/ISupplierRepository.cs", "line": 4, "revision": "REV1"}],
            }
        )
        pack["links"].append(
            {
                "from": "Supplier",
                "to": "ISupplierRepository",
                "kind": "uses",
                "citations": [{"path": "src/ISupplierRepository.cs", "line": 4, "revision": "REV1"}],
            }
        )
        pack["citedLines"].extend(
            [
                {"path": "src/ISupplierRepository.cs", "line": 4, "text": "public interface ISupplierRepository"},
                {"path": "src/ISupplierRepository.cs", "line": 5, "text": "{"},
                {"path": "src/ISupplierRepository.cs", "line": 6, "text": "Supplier Load();"},
            ]
        )

        def empty_citation_router(payload: dict) -> str:
            system = (payload.get("messages") or [{}])[0].get("content") or ""
            user = (payload.get("messages") or [{}, {}])[1].get("content") or ""
            if "local student" in system or "local teacher" in system:
                claim = "Supplier ISupplierRepository"
                if "What does the shown declaration list for ISupplierRepository?" in user:
                    claim = "public interface ISupplierRepository"
                body = {
                    "claim": claim,
                    "citations": [],
                    "hypothesis": False,
                    "unknown": False,
                }
                if "local teacher" in system:
                    body.update({"keep": True, "reason": "cited"})
                return json.dumps(body)
            return chat_router(payload)

        self.ollama.stop()
        self.ollama = RecordingServer(ollama_handler([SANITIZER, OVERSEER], empty_citation_router)).start()
        write_config(self.config_path, self.ollama.url, self.api.url + "/v1/chat")
        result, document = self.learn(pack, session_id="sess-cite")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        stored = json.loads(self.store_text())
        link_notes = [
            note
            for note in stored["notes"]
            if note.get("question") == "How does Supplier link to ISupplierRepository?"
        ]
        self.assertTrue(link_notes)
        for note in link_notes:
            paths = {str(item.get("path") or "") for item in note.get("citedLines") or []}
            self.assertEqual(paths, {"src/ISupplierRepository.cs"})
            cite_paths = {str(item.get("path") or "") for item in note.get("citations") or []}
            self.assertEqual(cite_paths, {"src/ISupplierRepository.cs"})

    def test_session_asks_a_short_batch_and_the_next_session_continues(self):
        pack = large_pack()
        first, first_document = self.learn(pack, session_id="sess-one")
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        stored = json.loads(self.store_text())
        first_notes = [note for note in stored["notes"] if note.get("sessionId") == "sess-one"]
        self.assertGreaterEqual(len(first_notes), 10)
        self.assertLessEqual(len(first_notes), 15)
        self.assertEqual(first_document.get("asked"), len(first_notes))
        first_questions = {note.get("question") for note in first_notes}
        second, second_document = self.learn(pack, session_id="sess-two")
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        stored = json.loads(self.store_text())
        second_notes = [note for note in stored["notes"] if note.get("sessionId") == "sess-two"]
        self.assertGreaterEqual(len(second_notes), 1)
        self.assertLessEqual(len(second_notes), 15)
        second_questions = {note.get("question") for note in second_notes}
        self.assertFalse(first_questions & second_questions)
        listed = run_engine(
            ["notes"],
            stdin=json.dumps(
                {
                    "schema": "engine.notes.v1",
                    "caller": "adapt",
                    "projectKey": "synthetic-shop",
                    "action": "list",
                    "sessionId": "sess-two",
                }
            ),
            env=self.env,
        )
        self.assertEqual(listed.returncode, 0, listed.stdout + listed.stderr)
        listed_notes = json.loads(listed.stdout)["notes"]
        self.assertTrue(listed_notes)
        self.assertTrue(all(note.get("sessionId") == "sess-two" for note in listed_notes))
        self.assertEqual(second_document.get("sessionId"), "sess-two")

    def test_delete_session_removes_that_session_notes(self):
        learned, _document = self.learn(sample_pack(), session_id="sess-del")
        self.assertEqual(learned.returncode, 0, learned.stdout + learned.stderr)
        stored = json.loads(self.store_text())
        self.assertTrue(any(note.get("sessionId") == "sess-del" for note in stored["notes"]))
        deleted = run_engine(
            ["notes"],
            stdin=json.dumps(
                {
                    "schema": "engine.notes.v1",
                    "caller": "adapt",
                    "projectKey": "synthetic-shop",
                    "action": "deleteSession",
                    "sessionId": "sess-del",
                }
            ),
            env=self.env,
        )
        self.assertEqual(deleted.returncode, 0, deleted.stdout + deleted.stderr)
        stored = json.loads(self.store_text())
        self.assertFalse(any(note.get("sessionId") == "sess-del" for note in stored["notes"]))


def large_pack() -> dict:
    pack = sample_pack()
    entities = []
    for index in range(48):
        name = "Supplier" if index == 0 else ("Order" if index == 1 else f"Entity{index:02d}")
        path = "src/Supplier.cs" if name == "Supplier" else ("src/Order.cs" if name == "Order" else f"src/{name}.cs")
        line = 12 if name == "Supplier" else (8 if name == "Order" else index + 1)
        entities.append(
            {
                "name": name,
                "kind": "type",
                "area": "Purchasing",
                "facts": [
                    f"{name} fact {fact} is a cited local statement with enough words to grow the pack."
                    for fact in range(4)
                ],
                "citations": [
                    {"path": path, "line": line + cite, "revision": "REV1"}
                    for cite in range(4)
                ],
            }
        )
    pack["entities"] = entities
    pack["links"] = [
        {
            "from": entities[index]["name"],
            "to": entities[(index + 1) % len(entities)]["name"],
            "kind": "uses",
            "citations": [{"path": "src/Supplier.cs", "line": 12, "revision": "REV1"}],
        }
        for index in range(48)
    ]
    pack["features"] = [
        {
            "name": f"Feature{index}",
            "facts": [f"Feature {index} fact {fact} stays in the reviewed pack." for fact in range(4)],
            "citations": [{"path": "docs/Purchasing.md", "line": 3, "revision": "REV1"}],
        }
        for index in range(24)
    ]
    pack["docs"] = [
        {
            "heading": f"Heading {index}",
            "facts": [f"Doc {index} fact {fact} stays in the reviewed pack." for fact in range(4)],
            "citations": [{"path": "docs/Purchasing.md", "line": 3, "revision": "REV1"}],
        }
        for index in range(24)
    ]
    pack["tickets"] = [
        {
            "id": f"ADP-{index}",
            "title": f"Show history for item {index}",
            "citations": [{"path": "docs/Purchasing.md", "line": 9, "revision": "REV1"}],
        }
        for index in range(24)
    ]
    pack["unknowns"] = [f"Unknown fact {index} stayed unresolved." for index in range(24)]
    pack["scanLimits"] = [f"Scan limit {index} stayed in force." for index in range(12)]
    return pack


if __name__ == "__main__":
    unittest.main()
