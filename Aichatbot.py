import os

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL_NAME = "openai/gpt-oss-120b"


def get_api_key() -> str:
    """Resolve the Groq API key from env, Streamlit secrets, or sidebar input."""
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key

    try:
        secret_key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        if secret_key:
            return secret_key
    except Exception:
        # st.secrets raises when no secrets.toml file exists locally
        pass

    return st.sidebar.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Or set GROQ_API_KEY in .env or .streamlit/secrets.toml",
    ).strip()


@st.cache_resource
def get_groq_client(api_key: str) -> Groq:
    """Cache the Groq client per API key across Streamlit reruns."""
    return Groq(api_key=api_key)


st.set_page_config(
    page_title="Kishan Chatbot",
    page_icon="🤖",
)

st.title("Kishan Chatbot")

api_key = get_api_key()

if not api_key:
    st.warning(
        "Groq API key is missing. Enter it in the sidebar, or set "
        "`GROQ_API_KEY` in a `.env` file or `.streamlit/secrets.toml`."
    )
    st.stop()

client = get_groq_client(api_key)

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.sidebar.button("Clear chat", use_container_width=True):
    st.session_state.messages = []
    st.rerun()

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
prompt = st.chat_input("Ask me anything...")

if prompt and prompt.strip():
    user_text = prompt.strip()

    with st.chat_message("user"):
        st.markdown(user_text)

    pending_messages = st.session_state.messages + [
        {"role": "user", "content": user_text}
    ]

    # Groq response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=pending_messages,
                )
                if not response.choices:
                    st.error("Groq returned an empty response.")
                    answer = None
                else:
                    answer = response.choices[0].message.content or ""
            except Exception as exc:
                st.error(f"Failed to get response from Groq: {exc}")
                answer = None

        if answer is not None:
            st.markdown(answer)
            st.session_state.messages = pending_messages + [
                {"role": "assistant", "content": answer}
            ]
