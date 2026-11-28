"""Verify exact token-ID streaming without a live HTTP or GPU server."""

import importlib.util
import json
import unittest

from agentic_serving.replay import completion_payload, generate, metadata


@unittest.skipUnless(importlib.util.find_spec("httpx"), "Requires httpx")
class StreamTests(unittest.IsolatedAsyncioTestCase):
    async def generate_fixture(self, ids, requested=2, text_delta="",
                               fragment=False, newline="\n", done=True):
        import httpx

        body = completion_payload("model", [11, 12], requested,
                                  metadata("r", "digest", "s", 0, False), 0)

        def handle(request):
            self.assertEqual(json.loads(request.content)["vllm_xargs"],
                             body["vllm_xargs"])
            events = [{"choices": [{"text": text_delta, "token_ids": [t]}]}
                      for t in ids]
            events.append({"choices": [], "usage": {
                "prompt_tokens": 2, "completion_tokens": len(ids)
            }})
            text = "".join("data: " + json.dumps(e, ensure_ascii=False)
                           + newline * 2 for e in events)
            if done:
                text += "data: [DONE]" + newline * 2
            if fragment:
                class Bytes(httpx.AsyncByteStream):
                    async def __aiter__(self):
                        for value in text.encode("utf-8"):
                            yield bytes([value])
                return httpx.Response(200, stream=Bytes())
            return httpx.Response(200, text=text)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            return await generate(client, "http://test/v1", body)

    async def test_first_token_is_observed_even_when_text_delta_is_empty(self):
        ids, usage, first, duration, _ = await self.generate_fixture([42, 43])
        self.assertEqual(ids, [42, 43])
        self.assertEqual(usage["completion_tokens"], 2)
        self.assertIsNotNone(first)
        self.assertGreaterEqual(duration, first)

    async def test_output_drift_fails_instead_of_silently_changing_next_prompt(self):
        with self.assertRaisesRegex(RuntimeError, "Expected 2 output IDs, got 1"):
            await self.generate_fixture([42])

    async def test_unicode_json_strings_survive_fragmented_sse_for_all_line_endings(self):
        for newline in ("\n", "\r\n", "\r"):
            with self.subTest(newline=repr(newline)):
                ids, _, first, _, _ = await self.generate_fixture(
                    [42, 43], text_delta="字\x85\u2028\u2029", fragment=True,
                    newline=newline,
                )
                self.assertEqual(ids, [42, 43])
                self.assertIsNotNone(first)

    async def test_truncated_response_cannot_pass_even_with_all_tokens_and_usage(self):
        with self.assertRaisesRegex(RuntimeError, "without \\[DONE\\]"):
            await self.generate_fixture([42, 43], done=False)


if __name__ == "__main__":
    unittest.main()
