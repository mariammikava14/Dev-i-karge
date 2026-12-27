from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx

from bot.cogs.search import build_agent_embeds
from bot.db.database import Database
from bot.services.agent import AgentResponse, AgentSource, DiscordRAGAgent
from bot.services.embedder import EmbedClient
from bot.services.ingestion import AttachmentInput, IngestionService
from bot.services.retriever import RAGRetriever, SearchContext
from bot.services.tools import build_default_registry
from bot.services.vector_store import VectorStore


class _FakeChannel:
    def __init__(self, cid: int, name: str, messages: list[SimpleNamespace]) -> None:
        self.id = cid
        self.name = name
        self._messages = messages

    def permissions_for(self, _member: object) -> SimpleNamespace:
        return SimpleNamespace(view_channel=True, read_message_history=True)

    async def history(self, limit: int = 50):
        for msg in self._messages[:limit]:
            yield msg


def _make_tool_call(call_id: str, name: str, arguments: dict | str) -> SimpleNamespace:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=raw),
    )


def _make_completion(
    content: str | None = None,
    tool_calls: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=tool_calls),
            )
        ]
    )


class _ScriptedOpenAI:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)


class TestAgentAndSearchTools(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.db = Database(":memory:")
        await self.db.connect()
        self.embed_offline = False

        def embed_handler(request: httpx.Request) -> httpx.Response:
            if self.embed_offline:
                return httpx.Response(503, text="RTX server offline")
            body = json.loads(request.content)
            vecs: list[list[float]] = []
            for text in body["texts"]:
                low = text.lower()
                if "deadline" in low or "exam" in low or "გამოცდ" in low or "დედლაინ" in low:
                    vecs.append([1.0, 0.0, 0.0, 0.0])
                elif "docker" in low or "qdrant" in low:
                    vecs.append([0.0, 1.0, 0.0, 0.0])
                else:
                    vecs.append([0.0, 0.0, 1.0, 0.0])
            return httpx.Response(
                200,
                json={
                    "model": "intfloat/multilingual-e5-small",
                    "dimensions": 4,
                    "count": len(vecs),
                    "elapsed_ms": 1.2,
                    "embeddings": vecs,
                },
            )

        self.embedder = EmbedClient(
            "http://mock-rtx",
            max_retries=1,
            retry_backoff=0.0,
            transport=httpx.MockTransport(embed_handler),
        )
        await self.embedder.start()
        self.store = VectorStore(":memory:", "agent_unit_tests")
        await self.store.connect()

        self.ingestion = IngestionService(self.db, self.embedder, self.store)

        async def dl_exam() -> bytes:
            return b"Stage 2 deadline is December 27, 23:59. Submit the GitHub repository URL."

        async def dl_docker() -> bytes:
            return b"Run docker compose up -d to start Qdrant locally on port 6333."

        async def dl_secret() -> bytes:
            return b"Private staff exam answer key and internal deadline discussion."

        await self.ingestion.ingest_attachment(
            AttachmentInput(
                attachment_id=501,
                guild_id=1,
                channel_id=10,
                channel_name="assignments",
                message_id=1001,
                author_id=7,
                author_name="Luka",
                filename="stage2_deadline.txt",
                content_type="text/plain",
                file_size=80,
                message_content="Stage 2 instructions",
                created_at="2026-12-26T10:00:00+00:00",
                download_fn=dl_exam,
            )
        )
        await self.ingestion.ingest_attachment(
            AttachmentInput(
                attachment_id=502,
                guild_id=1,
                channel_id=11,
                channel_name="devops",
                message_id=1002,
                author_id=8,
                author_name="Mariam",
                filename="qdrant_setup.md",
                content_type="text/markdown",
                file_size=70,
                message_content="Docker instructions",
                created_at="2026-12-26T11:00:00+00:00",
                download_fn=dl_docker,
            )
        )
        await self.ingestion.ingest_attachment(
            AttachmentInput(
                attachment_id=503,
                guild_id=1,
                channel_id=99,
                channel_name="staff-private",
                message_id=1003,
                author_id=9,
                author_name="Admin",
                filename="secret_exam.txt",
                content_type="text/plain",
                file_size=70,
                message_content=None,
                created_at="2026-12-26T12:00:00+00:00",
                download_fn=dl_secret,
            )
        )

        pub_msg = SimpleNamespace(
            id=2001,
            content="Reminder: Stage 2 GitHub link must be uploaded before midnight Dec 27.",
            author=SimpleNamespace(id=7, name="8LUKALEA8", display_name="Luka", bot=False),
            attachments=[SimpleNamespace(filename="stage2_deadline.txt")],
            created_at=datetime(2026, 12, 26, 18, 0, tzinfo=timezone.utc),
            jump_url="https://discord.com/channels/1/10/2001",
        )
        bot_msg = SimpleNamespace(
            id=2002,
            content="Bot echo about midnight Dec 27 deadline.",
            author=SimpleNamespace(id=999, name="Devikarge", display_name="Devikarge", bot=True),
            attachments=[],
            created_at=datetime(2026, 12, 26, 18, 1, tzinfo=timezone.utc),
            jump_url="https://discord.com/channels/1/10/2002",
        )
        priv_msg = SimpleNamespace(
            id=2003,
            content="Staff private note about deadline extension.",
            author=SimpleNamespace(id=9, name="Admin", display_name="Admin", bot=False),
            attachments=[],
            created_at=datetime(2026, 12, 26, 18, 5, tzinfo=timezone.utc),
            jump_url="https://discord.com/channels/1/99/2003",
        )

        self.guild = SimpleNamespace(
            me=SimpleNamespace(id=999),
            text_channels=[
                _FakeChannel(10, "assignments", [pub_msg, bot_msg]),
                _FakeChannel(11, "devops", []),
                _FakeChannel(99, "staff-private", [priv_msg]),
            ],
            threads=[],
        )

        self.retriever = RAGRetriever(self.db, self.embedder, self.store)
        self.registry = build_default_registry(self.db, self.retriever)
        self.ctx = SearchContext(
            guild_id=1,
            user_id=50,
            user_name="Student",
            current_channel_id=10,
            allowed_channel_ids=(10, 11),
            guild=self.guild,
        )

    async def asyncTearDown(self) -> None:
        await self.store.close()
        await self.embedder.close()
        await self.db.close()

    async def test_registry_wires_all_four_tools_with_authors(self) -> None:
        self.assertEqual(len(self.registry.tool_names), 4)
        self.assertEqual(len(self.registry.openai_schemas()), 4)
        authors = {spec.name: spec.author for spec in self.registry.specs()}
        self.assertEqual(
            authors,
            {
                "list_files": "mariammikava14",
                "read_file_section": "mariammikava14",
                "search_file_contents": "8LUKALEA8",
                "search_channel_messages": "8LUKALEA8",
            },
        )

    async def test_registry_unknown_tool_and_bad_json_recovery(self) -> None:
        unknown = await self.registry.execute("nonexistent_tool", "{}", self.ctx)
        self.assertIn("error", unknown)
        self.assertTrue(unknown["recoverable"])
        self.assertIn("search_file_contents", unknown["available_tools"])

        bad_json = await self.registry.execute("search_file_contents", "{broken", self.ctx)
        self.assertIn("error", bad_json)
        self.assertTrue(bad_json["recoverable"])

    async def test_search_file_contents_enforces_permissions_and_filters(self) -> None:
        res = await self.registry.execute(
            "search_file_contents",
            {"query": "deadline exam", "author_name": "luka"},
            self.ctx,
        )
        self.assertEqual(res["count"], 1)
        self.assertEqual(res["matches"][0]["attachment_id"], 501)
        # Private channel attachment 503 must never appear even with matching vector
        all_hits = await self.registry.execute(
            "search_file_contents",
            {"query": "deadline exam", "limit": 10},
            self.ctx,
        )
        returned_ids = {m["attachment_id"] for m in all_hits["matches"]}
        self.assertEqual(returned_ids, {501})

    async def test_search_file_contents_validation_and_offline_fallback_hint(self) -> None:
        empty_q = await self.registry.execute("search_file_contents", {"query": "   "}, self.ctx)
        self.assertIn("error", empty_q)

        bad_limit = await self.registry.execute(
            "search_file_contents",
            {"query": "docker", "limit": 99},
            self.ctx,
        )
        self.assertIn("error", bad_limit)

        self.embed_offline = True
        offline = await self.registry.execute(
            "search_file_contents",
            {"query": "deadline"},
            self.ctx,
        )
        self.assertIn("error", offline)
        self.assertTrue(offline["recoverable"])
        self.assertIn("list_files", offline["hint"])

    async def test_search_channel_messages_permissions_and_no_guild(self) -> None:
        res = await self.registry.execute(
            "search_channel_messages",
            {"query": "deadline"},
            self.ctx,
        )
        self.assertEqual(res["count"], 1)
        # Bot message (2002) and private staff message (2003) must both be excluded
        self.assertEqual(res["messages"][0]["message_id"], 2001)

        no_guild_ctx = SearchContext(
            guild_id=1,
            user_id=50,
            user_name="Student",
            current_channel_id=10,
            allowed_channel_ids=(10,),
            guild=None,
        )
        err = await self.registry.execute("search_channel_messages", {"query": "deadline"}, no_guild_ctx)
        self.assertIn("error", err)
        self.assertTrue(err["recoverable"])

    async def test_agent_parallel_and_chained_tool_calling(self) -> None:
        fake_llm = _ScriptedOpenAI(
            [
                _make_completion(
                    tool_calls=[
                        _make_tool_call("tc1", "search_file_contents", {"query": "stage 2 deadline"}),
                        _make_tool_call("tc2", "search_channel_messages", {"query": "deadline"}),
                    ]
                ),
                _make_completion(
                    tool_calls=[
                        _make_tool_call("tc3", "read_file_section", {"attachment_id": 501, "chunk_index": 0}),
                    ]
                ),
                _make_completion(
                    content="მე-2 ეტაპის დედლაინია 27 დეკემბერი, 23:59 (`stage2_deadline.txt`)."
                ),
            ]
        )
        agent = DiscordRAGAgent(self.registry, api_key="", client=fake_llm, max_steps=5)
        response = await agent.answer("როდისაა მე-2 ეტაპის დედლაინი?", self.ctx)

        self.assertEqual(response.steps, 3)
        self.assertEqual(
            response.tools_used,
            ["search_file_contents", "search_channel_messages", "read_file_section"],
        )
        self.assertIn("27 დეკემბერი", response.answer)
        source_names = {s.filename for s in response.sources}
        self.assertIn("stage2_deadline.txt", source_names)

    async def test_agent_gracefully_pivots_when_embed_api_offline(self) -> None:
        self.embed_offline = True
        fake_llm = _ScriptedOpenAI(
            [
                _make_completion(
                    tool_calls=[_make_tool_call("e1", "search_file_contents", {"query": "docker qdrant"})]
                ),
                _make_completion(
                    tool_calls=[_make_tool_call("e2", "list_files", {"channel_name": "devops"})]
                ),
                _make_completion(
                    tool_calls=[_make_tool_call("e3", "read_file_section", {"attachment_id": 502, "chunk_index": 0})]
                ),
                _make_completion(
                    content="სემანტიკური ძებნა დროებით მიუწვდომელია, მაგრამ `qdrant_setup.md`-ის მიხედვით Qdrant ეშვება `docker compose up -d`-ით პორტზე 6333."
                ),
            ]
        )
        agent = DiscordRAGAgent(self.registry, api_key="", client=fake_llm, max_steps=6)
        response = await agent.answer("როგორ გავუშვა Qdrant?", self.ctx)

        self.assertEqual(
            response.tools_used,
            ["search_file_contents", "list_files", "read_file_section"],
        )
        self.assertIn("6333", response.answer)
        self.assertEqual(response.sources[0].filename, "qdrant_setup.md")

    async def test_agent_max_steps_forces_final_synthesis(self) -> None:
        fake_llm = _ScriptedOpenAI(
            [
                _make_completion(tool_calls=[_make_tool_call("m1", "unknown_tool", {})]),
                _make_completion(tool_calls=[_make_tool_call("m2", "list_files", {})]),
                _make_completion(content="მიღებული ფაილების მიხედვით სერვერში ორი ფაილია."),
            ]
        )
        agent = DiscordRAGAgent(self.registry, api_key="", client=fake_llm, max_steps=2)
        response = await agent.answer("რა ფაილებია სერვერში?", self.ctx)

        self.assertEqual(response.steps, 2)
        self.assertEqual(len(fake_llm.calls), 3)
        self.assertNotIn("tools", fake_llm.calls[-1])
        self.assertIn("ორი ფაილია", response.answer)

    def test_build_agent_embeds_splits_long_answers_and_shows_footer(self) -> None:
        long_text = ("ეს არის გრძელი პასუხის აბზაცი ფაილების ძებნის შესახებ.\n\n" * 110).strip()
        resp = AgentResponse(
            answer=long_text,
            sources=[
                AgentSource(
                    filename="stage2_deadline.txt",
                    channel_name="assignments",
                    author_name="Luka",
                    jump_url="https://discord.com/channels/1/10/1001",
                    page_number=1,
                    attachment_id=501,
                )
            ],
            tools_used=["search_file_contents", "read_file_section"],
            steps=2,
        )
        embeds = build_agent_embeds("გრძელი შეკითხვა", resp)
        self.assertGreaterEqual(len(embeds), 2)
        self.assertTrue(any(f.name == "Sources" for f in embeds[-1].fields))
        self.assertIn("search_file_contents -> read_file_section", embeds[-1].footer.text)


if __name__ == "__main__":
    unittest.main()
