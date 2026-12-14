"""Local HTTP proof that the opt-in observer captures both generation paths."""
import json
import unittest
from unittest.mock import patch

from core.agent import engine
from providers import client
from tests.qualify_video_session_live import request_observer
from tests import test_video_generation as fixture
from tests.test_video_preparation import tensor_video


class LiveRequestObserverTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = fixture.GenerateVideoTests.asyncSetUp
    asyncTearDown = fixture.GenerateVideoTests.asyncTearDown

    async def test_all_direct_agent_pairs_capture_every_real_http_request(self):
        node = self.nodes["generate"].LLMGenerate
        tools = {"assets_tool": False, "web_tool": False, "inspect_workflow_tool": True,
                 "tool_mode": "native", "tool_registration": "dynamic"}
        for a, b in ((False, True), (True, False), (True, True)):
            with self.subTest(parent_agent=a, child_agent=b):
                self.requests.clear()
                observations = []
                self.mode = "agent" if a else "normal"
                with patch.object(client, "chat_stream", side_effect=request_observer(
                        client.chat_stream, observations, "direct")), \
                        patch.object(engine, "chat_turn", side_effect=request_observer(
                            engine.chat_turn, observations, "agent")):
                    first = await node.execute(
                        self.model, video=tensor_video(), prompt="observe",
                        agent_config=tools if a else None)
                    parent_count = len(observations)
                    self.mode = "agent" if b else "normal"
                    await node.execute(self.model, session=first[2], prompt="follow",
                                       agent_config=tools if b else None)
                self.assertEqual(len(observations), len(self.requests))
                self.assertGreater(parent_count, 0)
                self.assertGreater(len(observations), parent_count)
                self.assertEqual({r["path"] for r in observations[:parent_count]}, {"agent" if a else "direct"})
                self.assertEqual({r["path"] for r in observations[parent_count:]}, {"agent" if b else "direct"})
                self.assertNotIn("data:image/png;base64,", json.dumps(observations))
                for sent, observed in zip(self.requests, observations):
                    self.assertEqual([m["role"] for m in sent["messages"]],
                                     [m["role"] for m in observed["messages"]])
