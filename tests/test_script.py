import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch
from io import BytesIO

import httpx
from langchain_core.embeddings.fake import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from streamlit.testing.v1 import AppTest
from supabase import ClientOptions, create_client

import script

ROOT = Path(__file__).resolve().parents[1]
OFFLINE_SETTINGS = {
    "OPENAI_API_KEY": "offline-openai",
    "SUPABASE_API_KEY": "offline-supabase",
    "SUPABASE_PROJ_URL": "https://fixture.test",
}


class RuntimeTests(unittest.TestCase):
    def test_pdf_reader_accepts_readable_and_blank_pages(self):
        writer = PdfWriter()
        page = writer.add_blank_page(width=200, height=200)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 20 140 Td (Fixture text) Tj ET")
        page[NameObject("/Contents")] = writer._add_object(stream)
        writer.add_blank_page(width=200, height=200)
        pdf = BytesIO()
        writer.write(pdf)
        pdf.seek(0)
        self.assertEqual(script.ingest([pdf]), ["Fixture text"])
        self.assertEqual(script.get_text_batches(""), [])

    def test_supabase_http_contract_and_two_turn_conversation(self):
        seen = []

        def response(request):
            payload = json.loads(request.content)
            self.assertEqual(request.url.host, "fixture.test")
            self.assertEqual(request.headers["apikey"], "offline-supabase")
            self.assertEqual(request.method, "POST")
            seen.append(request.url.path)
            if request.url.path == "/rest/v1/documents":
                self.assertEqual(payload[0]["content"], "Fixture document")
                self.assertEqual(payload[0]["metadata"], {})
                self.assertEqual(len(payload[0]["embedding"]), 1536)
                return httpx.Response(201, json=[{"id": 1}])

            self.assertEqual(request.url.path, "/rest/v1/rpc/match_documents")
            self.assertEqual(len(payload["query_embedding"]), 1536)
            self.assertEqual(request.url.params["limit"], "4")
            return httpx.Response(
                200,
                json=[
                    {"content": "Fixture document", "metadata": {}, "similarity": 0.9}
                ],
            )

        embeddings = DeterministicFakeEmbedding(size=1536)
        chat = FakeListChatModel(
            responses=["First answer", "Rephrased follow-up", "Second answer"]
        )
        with (
            httpx.Client(transport=httpx.MockTransport(response)) as http,
            patch.dict(os.environ, OFFLINE_SETTINGS),
        ):
            supabase = create_client(
                OFFLINE_SETTINGS["SUPABASE_PROJ_URL"],
                OFFLINE_SETTINGS["SUPABASE_API_KEY"],
                options=ClientOptions(
                    httpx_client=http,
                    auto_refresh_token=False,
                    persist_session=False,
                    postgrest_client_retry=False,
                ),
            )
            with (
                patch.object(
                    script, "OpenAIEmbeddings", return_value=embeddings
                ) as embedding_factory,
                patch.object(script, "create_client", return_value=supabase),
                patch.object(script, "ChatOpenAI", return_value=chat) as chat_factory,
            ):
                vector_db = script.init_vector_db(["Fixture document"])
                chain = script.get_conversation_chain(vector_db)
                first = chain.invoke({"question": "First question"})
                second = chain.invoke({"question": "Follow-up"})

        embedding_factory.assert_called_once_with(
            api_key="offline-openai", model="text-embedding-ada-002"
        )
        chat_factory.assert_called_once_with(
            api_key="offline-openai", model="gpt-3.5-turbo", temperature=0.7
        )
        self.assertEqual(first["answer"], "First answer")
        self.assertEqual(second["answer"], "Second answer")
        self.assertEqual(
            [m.content for m in second["chat_history"]],
            ["First question", "First answer", "Follow-up", "Second answer"],
        )
        self.assertEqual(
            seen,
            [
                "/rest/v1/documents",
                "/rest/v1/rpc/match_documents",
                "/rest/v1/rpc/match_documents",
            ],
        )


class UIContractTests(unittest.TestCase):
    def test_chat_before_processing_does_not_call_provider(self):
        app = AppTest.from_file(str(ROOT / "src/script.py")).run()
        self.assertEqual(len(app.exception), 0)
        app.chat_input[0].set_value("Hello").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(
            app.warning[0].value,
            "Process your documents before starting a conversation.",
        )

    def test_chat_history_survives_reruns_without_repeating_the_request(self):
        class Conversation:
            def __init__(self):
                self.calls = 0

            def invoke(self, inputs):
                self.calls += 1
                return {
                    "chat_history": [
                        HumanMessage(content=inputs["question"]),
                        AIMessage(content="Fixture answer"),
                    ]
                }

        app = AppTest.from_file(str(ROOT / "src/script.py")).run()
        conversation = Conversation()
        app.session_state["conversation"] = conversation
        app.chat_input[0].set_value("Fixture question").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual([m.name for m in app.chat_message], ["user", "assistant"])
        self.assertEqual(
            [m.markdown[0].value for m in app.chat_message],
            ["Fixture question", "Fixture answer"],
        )
        app.run()
        self.assertEqual(
            [m.markdown[0].value for m in app.chat_message],
            ["Fixture question", "Fixture answer"],
        )
        self.assertEqual(conversation.calls, 1)
