
import time

import httpx
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# Configuration
# --------------------------------------------------

API_BASE_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Efficient RAG Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# Styling
# --------------------------------------------------

st.markdown(
    """
    <style>
        .stApp {
            background-color: #0e1117;
        }

        [data-testid="stMetric"] {
            background-color: #1c2333;
            padding: 18px;
            border-radius: 12px;
            border: 1px solid #30384a;
        }

        .answer-box {
            background-color: #1c2333;
            padding: 20px;
            border-radius: 12px;
            border: 1px solid #30384a;
            line-height: 1.7;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# API helpers
# --------------------------------------------------

def check_api_health():
    try:
        response = httpx.get(
            f"{API_BASE_URL}/health",
            timeout=5.0,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError:
        return None


def execute_query(query, top_k):
    try:
        response = httpx.post(
            f"{API_BASE_URL}/query",
            json={
                "query": query,
                "top_k": top_k,
            },
            timeout=120.0,
        )
        response.raise_for_status()
        return response.json(), None

    except httpx.HTTPError as error:
        return None, str(error)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.title("🧠 Efficient RAG")
st.sidebar.caption("Retrieval-Augmented Generation Platform")

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "RAG Playground",
        "Retrieval Analytics",
    ],
)

st.sidebar.divider()

st.sidebar.caption("Backend Configuration")
st.sidebar.code(API_BASE_URL)

health = check_api_health()

if health:
    st.sidebar.success(
        f"API Connected · v{health.get('version', 'Unknown')}"
    )
else:
    st.sidebar.error("API Disconnected")


# --------------------------------------------------
# Overview
# --------------------------------------------------

if page == "Overview":

    st.title("Dashboard Overview")
    st.caption(
        "Monitor your Efficient RAG system and its API."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "API Status",
            "Healthy" if health else "Offline",
        )

    with col2:
        st.metric(
            "API Version",
            health.get("version", "Unknown") if health else "-",
        )

    with col3:
        st.metric(
            "Backend",
            "FastAPI",
        )

    st.divider()

    st.subheader("System Architecture")

    st.markdown(
        """
        ```
        User Query
             |
             v
        FastAPI (M6)
             |
             v
        RAG Generator (M5)
             |
             v
        Hybrid Retriever (M4)
             |
             +------ Dense Retrieval (M2)
             |
             +------ Binary Retrieval (M3)
             |
             v
        Document Processing (M1)
        ```
        """
    )

    st.info(
        "Submit questions through the RAG Playground "
        "to inspect retrieval results and generated answers."
    )


# --------------------------------------------------
# RAG Playground
# --------------------------------------------------

elif page == "RAG Playground":

    st.title("RAG Playground")
    st.caption(
        "Ask questions and retrieve answers from your knowledge base."
    )

    query = st.text_area(
        "Enter your question",
        placeholder="What is machine learning?",
        height=120,
    )

    top_k = st.slider(
        "Number of chunks to retrieve",
        min_value=1,
        max_value=20,
        value=5,
    )

    if st.button(
        "Generate Answer",
        type="primary",
        use_container_width=True,
    ):

        if not query.strip():
            st.warning("Please enter a question.")

        else:

            with st.spinner("Retrieving context and generating answer..."):

                result, error = execute_query(
                    query.strip(),
                    top_k,
                )

            if error:
                st.error(f"API request failed: {error}")

            else:

                st.session_state["last_result"] = result

                st.success("Query completed successfully.")

    result = st.session_state.get("last_result")

    if result:

        st.divider()
        st.subheader("Generated Answer")

        st.markdown(
            f'<div class="answer-box">{result.get("answer", "")}</div>',
            unsafe_allow_html=True,
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Retrieved Chunks",
                result.get("num_chunks_retrieved", 0),
            )

        with col2:
            st.metric(
                "Latency",
                f'{result.get("latency_ms", 0):.2f} ms',
            )

        with col3:
            st.metric(
                "Context Status",
                "Sufficient"
                if result.get("has_sufficient_context")
                else "Insufficient",
            )

        st.divider()

        st.subheader("Retrieved Sources")

        metadata = result.get("retrieval_metadata", [])

        if metadata:

            for item in metadata:

                with st.expander(
                    f'{item.get("rank", "-")}. '
                    f'{item.get("chunk_id", "Unknown chunk")}'
                ):

                    st.write(
                        "Fusion Score:",
                        item.get("fusion_score", 0),
                    )

                    st.write(
                        "Rank:",
                        item.get("rank", "-"),
                    )

        else:
            st.info("No retrieval metadata available.")


# --------------------------------------------------
# Retrieval Analytics
# --------------------------------------------------

elif page == "Retrieval Analytics":

    st.title("Retrieval Analytics")

    st.caption(
        "Inspect the retrieval ranking from your latest query."
    )

    result = st.session_state.get("last_result")

    if not result:

        st.info(
            "Run a query in RAG Playground to see retrieval analytics."
        )

    else:

        metadata = result.get("retrieval_metadata", [])

        if metadata:

            st.subheader("Fusion Score Distribution")

            fig = px.bar(
                metadata,
                x="chunk_id",
                y="fusion_score",
                color="fusion_score",
                text_auto=True,
                title="Hybrid Retrieval Ranking",
                labels={
                    "chunk_id": "Document Chunk",
                    "fusion_score": "Fusion Score",
                },
            )
            fig.update_traces(
                texttemplate="%{y:.4f}",
                textposition="outside",
            )

            fig.update_layout(
                template="plotly_dark",
                xaxis_tickangle=-30,
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            st.subheader("Retrieval Details")

            st.dataframe(
                metadata,
                use_container_width=True,
                hide_index=True,
            )

        else:
            st.info("No retrieval data available.")
