"""Unit tests for WavePacer and prompt/token governance in ollama_client."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import ollama_client  # noqa: E402


class WavePacerTests(unittest.TestCase):
    def test_prompt_ceiling_and_num_predict_clamped_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "wave_ledger.json"
            pacer = ollama_client.WavePacer(ledger_path=ledger)
            captured: dict = {}

            def fake_http(url: str, *, payload=None, timeout_s=15.0):
                if url.endswith("/api/tags"):
                    return {"models": [{"name": "qwen2.5:3b-instruct"}]}
                captured["payload"] = payload
                return {
                    "response": json.dumps({"ok": True}),
                    "prompt_eval_count": 42,
                    "eval_count": 12,
                }

            long_prompt = "A" * 2500
            with patch.object(ollama_client, "_http_json", side_effect=fake_http):
                res = ollama_client.generate_json(
                    long_prompt,
                    schema_hint={"ok": "bool"},
                    model="qwen2.5:3b-instruct",
                    num_predict=500,
                    pacer=pacer,
                    factory="home",
                )

            self.assertEqual(res, {"ok": True})
            self.assertLessEqual(len(captured["payload"]["prompt"]), 1200)
            self.assertEqual(captured["payload"]["options"]["num_predict"], 200)
            snap = pacer.snapshot()
            self.assertEqual(snap["uncached_calls"], 1)
            self.assertEqual(snap["prompt_tokens"], 42)
            self.assertEqual(snap["completion_tokens"], 12)
            self.assertIn("home", snap["by_factory"])

    def test_global_uncached_call_budget_enforced_across_factories(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger = Path(tmpdir) / "wave_ledger.json"
            pacer = ollama_client.WavePacer(ledger_path=ledger)

            def fake_http(url: str, *, payload=None, timeout_s=15.0):
                if url.endswith("/api/tags"):
                    return {"models": [{"name": "qwen2.5:3b-instruct"}]}
                return {
                    "response": json.dumps({"status": "ok"}),
                    "prompt_eval_count": 100,
                    "eval_count": 20,
                }

            with patch.object(ollama_client, "_http_json", side_effect=fake_http):
                for idx in range(8):
                    fac = "home" if idx % 2 == 0 else "contract-ops"
                    res = ollama_client.generate_json(
                        f"Task {idx}",
                        model="qwen2.5:3b-instruct",
                        pacer=pacer,
                        factory=fac,
                    )
                    self.assertEqual(res, {"status": "ok"})

                # 9th uncached call from app-foundry must fail closed
                blocked = ollama_client.generate_json(
                    "Task 9",
                    model="qwen2.5:3b-instruct",
                    pacer=pacer,
                    factory="app-foundry",
                )
                self.assertIsNone(blocked)

            snap = pacer.snapshot()
            self.assertEqual(snap["uncached_calls"], 8)
            self.assertEqual(snap["throttled_calls"], 1)
            self.assertEqual(snap["by_factory"]["home"]["uncached_calls"], 4)
            self.assertEqual(snap["by_factory"]["contract-ops"]["uncached_calls"], 4)
            self.assertEqual(snap["by_factory"]["app-foundry"]["throttled_calls"], 1)


if __name__ == "__main__":
    unittest.main()
