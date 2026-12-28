import os

import streamlit as st
from dotenv import load_dotenv
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from pypdf import PdfReader
from supabase import create_client


class ProviderConfigurationError(ValueError):
    pass


def required_setting(name):
    value = os.getenv(name)
    if not value:
        raise ProviderConfigurationError(f"Set {name} before contacting the provider.")
    return value


def generate_answer(user_input):
    conversation = st.session_state.conversation
    if conversation is None:
        st.warning("Process your documents before starting a conversation.")
        return

    response = conversation.invoke({"question": user_input})
    st.session_state.chat_history = response["chat_history"]


def ingest(pdfs):
    return get_text_batches(get_text(pdfs))


def get_text(pdfs):
    return "".join(
        page.extract_text() or "" for pdf in pdfs for page in PdfReader(pdf).pages
    )


def get_text_batches(text):
    text_splitter = CharacterTextSplitter(
        separator="\n", chunk_size=1000, chunk_overlap=100
    )
    return text_splitter.split_text(text)


def init_vector_db(text_batches):
    embeddings = OpenAIEmbeddings(
        api_key=required_setting("OPENAI_API_KEY"),
        model="text-embedding-ada-002",
    )
    supabase = create_client(
        required_setting("SUPABASE_PROJ_URL"), required_setting("SUPABASE_API_KEY")
    )
    return SupabaseVectorStore.from_texts(
        text_batches,
        embeddings,
        client=supabase,
        table_name="documents",
        query_name="match_documents",
    )


def get_conversation_chain(vector_db):
    llm = ChatOpenAI(
        api_key=required_setting("OPENAI_API_KEY"),
        model="gpt-3.5-turbo",
        temperature=0.7,
    )
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_db.as_retriever(search_type="similarity"),
        memory=memory,
    )


def main():
    load_dotenv()
    st.header("Welcome to Jays Trainable Chatbot")
    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    with st.sidebar:
        st.subheader("Your documents")
        pdfs = st.file_uploader(
            "Upload your PDFs here and click on 'Process'", accept_multiple_files=True
        )
        if st.button("Process"):
            with st.spinner("Processing"):
                text_batches = ingest(pdfs)
                if not text_batches:
                    st.warning("Upload a PDF containing readable text.")
                else:
                    try:
                        vector_db = init_vector_db(text_batches)
                        st.session_state.conversation = get_conversation_chain(
                            vector_db
                        )
                    except ProviderConfigurationError as error:
                        st.error(str(error))
                    else:
                        st.session_state.chat_history = []

    if user_input := st.chat_input("Talk to the bot"):
        generate_answer(user_input)

    for message in st.session_state.chat_history:
        role = "user" if isinstance(message, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.markdown(message.content)


if __name__ == "__main__":
    main()
