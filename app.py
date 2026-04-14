import streamlit as st
import pandas as pd
import numpy as np
import ast
import re
import torch

from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from langchain_openai import ChatOpenAI
from my_llm_utils import get_embeddings


# =========================
# CONFIG (vLLM Qwen)
# =========================
USE_REMOTE = True

REMOTE_VLLM_URL = "http://burger.si.umich.edu:8001/v1"
LOCAL_VLLM_URL = "http://localhost:8001/v1"

VLLM_BASE_URL = REMOTE_VLLM_URL if USE_REMOTE else LOCAL_VLLM_URL

MODEL_NAME = "Qwen/Qwen3.5-4B"


# =========================
# QWEN LLM (NO HF, NO TOKENS)
# =========================
def get_llm():
    return ChatOpenAI(
        model=MODEL_NAME,
        base_url=VLLM_BASE_URL,
        api_key="EMPTY"   # required but ignored by vLLM
    )

llm = get_llm()


# =========================
# EMBEDDINGS (OLLAMA)
# =========================
embeddings_model = get_embeddings()


# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    df = pd.read_pickle('/Users/stellajohnson/Desktop/REL PROJ/plk_data/alamo.pkl')

    def parse_embedding(x):
        if isinstance(x, np.ndarray):
            return x
        if isinstance(x, list):
            return np.array(x, dtype=np.float32)
        if isinstance(x, str):
            try:
                return np.array(ast.literal_eval(x), dtype=np.float32)
            except:
                return None
        return None

    df["king_james_bible_kjv_embed"] = df["king_james_bible_kjv_embed"].apply(parse_embedding)
    df = df.dropna(subset=["king_james_bible_kjv_embed"])

    return df.reset_index(drop=True)

df = load_data()


# =========================
# VECTOR MATRIX
# =========================
embedding_matrix = np.vstack(df["king_james_bible_kjv_embed"].values).astype(np.float32)
embedding_matrix = embedding_matrix / np.linalg.norm(embedding_matrix, axis=1, keepdims=True)


# =========================
# PARSE VERSE
# =========================
def parse_reference(query):
    pattern = r"([1-3]?\s?[A-Za-z]+)\s+(\d+):(\d+)"
    match = re.match(pattern, query.strip())

    if match:
        return (
            match.group(1).strip(),
            int(match.group(2)),
            int(match.group(3))
        )
    return None


# =========================
# EMBEDDING QUERY
# =========================
def get_query_embedding(query):
    parsed = parse_reference(query)

    if parsed:
        book, chapter, verse = parsed

        match = df[
            (df["book_name"].str.lower() == book.lower()) &
            (df["chapter"] == chapter) &
            (df["verse"] == verse)
        ]

        if len(match) > 0:
            return match.iloc[0]["king_james_bible_kjv_embed"]

    return np.array(
        embeddings_model.embed_query(query),
        dtype=np.float32
    )


# =========================
# VECTOR SEARCH
# =========================
def find_similar(query_embedding, top_k=5, reverse=False):
    query_embedding = query_embedding / np.linalg.norm(query_embedding)
    sims = np.dot(embedding_matrix, query_embedding)

    idxs = np.argsort(sims)[:top_k] if reverse else np.argsort(-sims)[:top_k]

    results = []
    for idx in idxs:
        row = df.iloc[idx]
        results.append({
            "reference": f"{row['book_name']} {row['chapter']}:{row['verse']}",
            "text": row["king_james_bible_kjv"],
            "score": float(sims[idx])
        })

    return results


# =========================
# STABLE DIFFUSION
# =========================
@st.cache_resource
def load_sd():
    model_id = "runwayml/stable-diffusion-v1-5"

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        safety_checker=None
    )

    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = pipe.to(device)

    if device == "cuda":
        pipe.enable_attention_slicing()

    return pipe


sd_pipe = load_sd()


def generate_image(prompt):
    with torch.inference_mode():
        return sd_pipe(
            prompt,
            num_inference_steps=30,
            guidance_scale=7.5
        ).images[0]


# =========================
# QWEN PROMPT GENERATION (vLLM)
# =========================
def verse_to_prompt(text):
    messages = [
        {
            "role": "user",
            "content": f"""
You are a cinematic art director.

Turn this Bible verse into a detailed Stable Diffusion prompt.

Return ONLY the prompt.

Verse:
{text}
"""
        }
    ]

    response = llm.invoke(messages)
    return response.content.strip()


# =========================
# UI
# =========================
st.title("📖 Bible Semantic Explorer")

query = st.text_input("Enter a verse (Genesis 1:4) or concept:")
mode = st.selectbox("Mode", ["similar", "opposite", "image"])


if st.button("Run") and query:
    with st.spinner("Processing..."):

        query_emb = get_query_embedding(query)

        if query_emb is None:
            st.error("Could not process query.")
        else:

            # SIMILAR / OPPOSITE
            if mode in ["similar", "opposite"]:

                results = find_similar(
                    query_emb,
                    top_k=5,
                    reverse=(mode == "opposite")
                )

                st.subheader(f"{mode.title()} Verses")

                for r in results:
                    st.markdown(f"**{r['reference']}**")
                    st.write(r["text"])
                    st.caption(f"Score: {r['score']:.3f}")
                    st.write("---")


            # IMAGE MODE
            elif mode == "image":

                parsed = parse_reference(query)

                if parsed:
                    book, chapter, verse = parsed
                    match = df[
                        (df["book_name"].str.lower() == book.lower()) &
                        (df["chapter"] == chapter) &
                        (df["verse"] == verse)
                    ]

                    text = (
                        match.iloc[0]["king_james_bible_kjv"]
                        if len(match) > 0 else query
                    )
                else:
                    text = query

                st.subheader("Generated Image Prompt Source")
                st.write(text)

                with st.spinner("Generating image..."):
                    prompt = verse_to_prompt(text)
                    img = generate_image(prompt)
                    st.image(img, use_container_width=True)