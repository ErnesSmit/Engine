"""Synthetic Engine tests. No live model is required."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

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
        self.assertEqual(result.stdout.strip(), "Engine 0.2.0")

    def test_runtime_identity(self):
        result = run_engine(["--runtime-identity"])
        self.assertEqual(result.returncode, 0, result.stderr)
        document = json.loads(result.stdout)
        self.assertEqual(document["schema"], "engine.identity.v1")
        self.assertEqual(document["tool"], "engine")
        self.assertEqual(document["version"], "0.2.0")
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


if __name__ == "__main__":
    unittest.main()
