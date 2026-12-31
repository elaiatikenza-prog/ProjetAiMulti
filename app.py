"""
MaintiDoc — Interface Streamlit simple et professionnelle (Blanc · Noir · Bleu).

Lancer : python -m streamlit run app.py
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import requests
import streamlit as st

from src.config import (
    DEFAULT_PDF,
    LLM_MODEL,
    OLLAMA_BASE_URL,
    PDF_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    QUERY_IMAGES_DIR,
    VLM_MODEL,
)

st.set_page_config(
    page_title="MaintiDoc",
    page_icon=":material/description:",
    layout="centered",
)

SUGGESTIONS = {
    ":blue[:material/hub:] Architecture du Transformer": "Explique l'architecture générale du modèle Transformer (Figure 1).",
    ":blue[:material/table_chart:] Scores BLEU (EN-DE / EN-FR)": "Quels sont les scores BLEU du Transformer big sur EN-DE et EN-FR ?",
    ":blue[:material/image:] Scaled Dot-Product Attention": "Montre-moi la figure du mécanisme Scaled Dot-Product Attention.",
    ":blue[:material/psychology:] Rôle du Multi-Head Attention": "Quel est le rôle du mécanisme Multi-Head Attention ?",
}


# ---------------------------------------------------------------- ressources
@st.cache_resource(show_spinner="Chargement de CLIP…")
def load_embedder():
    from src.embeddings.clip_embedder import get_embedder

    return get_embedder()


@st.cache_resource(show_spinner="Connexion à ChromaDB…")
def load_store():
    from src.vectorstore.stores import get_store

    return get_store()


def ollama_models() -> list[str]:
    try:
        tags = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2).json()
        return [m["name"] for m in tags.get("models", [])]
    except Exception:
        return []


def save_query_image(uploaded) -> str:
    QUERY_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(uploaded.name).suffix.lower() or ".png"
    path = QUERY_IMAGES_DIR / f"{uuid.uuid4().hex[:10]}{suffix}"
    path.write_bytes(uploaded.getvalue())
    return path.relative_to(PROJECT_ROOT).as_posix()


def resolve_local_file(p: str | None) -> Path | None:
    """Résoudre un chemin d'image en toute sécurité sans jamais planter."""
    if not p:
        return None
    candidate = Path(p)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    if candidate.is_file():
        return candidate
    # Secours si manifest.json contenait un chemin d'une autre machine
    name = Path(p).name
    for folder in (PROCESSED_DIR, PROJECT_ROOT / "data"):
        found = next(folder.rglob(name), None)
        if found and found.is_file():
            return found
    return None


# ---------------------------------------------------------------- état session
st.session_state.setdefault("messages", [])
st.session_state.setdefault("thread_id", str(uuid.uuid4()))

store = load_store()
models = ollama_models()
indexed_docs = store.list_documents()
total_elements = store.count()
llm_options = [m for m in models if "vl" not in m] or [LLM_MODEL]
active_llm = llm_options[0]

# ---------------------------------------------------------------- barre latérale
with st.sidebar:
    st.markdown("### :material/description: MaintiDoc")
    if models:
        st.badge(f"Ollama · {active_llm}", icon=":material/check_circle:", color="blue")
    else:
        st.badge("Mode démo · CLIP + ChromaDB", icon=":material/bolt:", color="blue")

    st.space("small")
    st.markdown("**Document PDF**")
    uploaded_pdf = st.file_uploader("Importer un manuel PDF", type=["pdf"], label_visibility="collapsed")

    with st.container(horizontal=True):
        run_upload = st.button(
            "Indexer",
            type="primary",
            disabled=uploaded_pdf is None,
            width="stretch",
        )
        run_default = st.button(
            "PDF exemple",
            width="stretch",
            help="Indexer Attention Is All You Need",
        )

    if run_upload or run_default:
        if run_upload:
            PDF_DIR.mkdir(parents=True, exist_ok=True)
            pdf_path = PDF_DIR / Path(uploaded_pdf.name).name
            pdf_path.write_bytes(uploaded_pdf.getvalue())
        else:
            pdf_path = DEFAULT_PDF
        load_embedder()
        from src.indexing.indexer import index_pdf

        with st.status(f"Indexation de {pdf_path.name}…", expanded=False) as status:
            summary = index_pdf(
                pdf_path,
                force=False,
                describe_images=True,
                progress=st.write,
            )
            status.update(label="Indexation terminée", state="complete")
        st.toast(f"{summary.get('total', 0)} éléments indexés")
        st.rerun()

    st.space("small")
    st.markdown("**Base vectorielle**")
    if indexed_docs:
        for d in indexed_docs:
            st.caption(f"{d['pdf']} · {d['elements']} vecteurs")
    else:
        st.caption("Aucun document indexé")

    st.space("small")
    show_trace = st.toggle("Afficher la trace ReAct", value=True)
    if st.button("Nouvelle conversation", icon=":material/refresh:", width="stretch"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()


# ---------------------------------------------------------------- helpers affichage
def render_step(step: dict) -> None:
    if step["kind"] == "reasoning":
        st.markdown(f":blue[:material/psychology:] **Raisonnement** · `{step['t']} s`")
        st.caption(step["text"][:1500])
    elif step["kind"] == "action":
        st.markdown(f":blue[:material/build:] **Action** · `{step['t']} s` → `{step['tool']}`")
        st.code(json.dumps(step["args"], ensure_ascii=False, indent=1), language="json")
    elif step["kind"] == "observation":
        sources = step["data"].get("sources")
        st.markdown(f":blue[:material/visibility:] **Observation** · `{step['t']} s` ← `{step['tool']}`")
        if sources is None:
            st.caption(json.dumps(step["data"], ensure_ascii=False)[:1200])
        else:
            st.dataframe(
                [
                    {
                        "Réf": s["ref"],
                        "Type": s["type"],
                        "Page": s["page"],
                        "Similarité": round(float(s["similarite"]), 3),
                        "Extrait": (s.get("contenu") or s.get("description_vlm") or "")[:150],
                    }
                    for s in sources
                ],
                hide_index=True,
                width="stretch",
            )


def render_images(images: list[str]) -> None:
    files = [f for i in images if (f := resolve_local_file(i)) is not None]
    if files:
        st.markdown("**Figures associées**")
        cols = st.columns(min(3, len(files)))
        for idx, file_path in enumerate(files):
            cols[idx % len(cols)].image(str(file_path), caption=file_path.name, width="stretch")


def run_agent_turn(question_text: str, image_rel: str | None = None) -> None:
    st.session_state.messages.append({"role": "user", "content": question_text, "image": image_rel})
    with st.chat_message("user"):
        if (img_file := resolve_local_file(image_rel)) is not None:
            st.image(str(img_file), width=220)
        st.markdown(question_text)

    from src.agent.graph import stream_agent

    load_embedder()
    steps, images, answer = [], [], ""
    with st.chat_message("assistant"):
        with st.status("Recherche et analyse en cours…", expanded=show_trace) as status:
            try:
                for step in stream_agent(
                    question_text,
                    image_rel,
                    thread_id=st.session_state.thread_id,
                    model=active_llm,
                    reasoning=False,
                ):
                    steps.append(step)
                    if step["kind"] == "answer":
                        answer = step["text"]
                    else:
                        if show_trace:
                            render_step(step)
                        if step["kind"] == "action":
                            status.update(label=f"Outil : `{step['tool']}`…")
                        if step["kind"] == "observation":
                            for src in step["data"].get("sources", []):
                                if src.get("type") == "image" and src.get("image") not in images:
                                    images.append(src["image"])
                n_calls = sum(s["kind"] == "action" for s in steps)
                status.update(
                    label=f"Terminé · {n_calls} outil(s)",
                    state="complete",
                    expanded=False,
                )
            except Exception as error:
                status.update(label="Erreur", state="error")
                answer = f"Erreur lors du traitement : `{error}`"
        st.markdown(answer)
        render_images(images)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "steps": steps, "images": images}
    )


# ---------------------------------------------------------------- interface principale unique
st.title("MaintiDoc")
st.caption(
    f"Assistant documentaire multimodal · **{total_elements} vecteurs** indexés"
    + (f" ({indexed_docs[0]['pdf']})" if indexed_docs else "")
)

if total_elements == 0:
    st.info("La base vectorielle est vide. Cliquez sur **PDF exemple** dans la barre latérale.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if (img_file := resolve_local_file(msg.get("image"))) is not None:
            st.image(str(img_file), width=220)
        if msg.get("steps") and show_trace:
            with st.expander("Trace ReAct", expanded=False):
                for step in msg["steps"]:
                    if step["kind"] != "answer":
                        render_step(step)
        st.markdown(msg["content"])
        render_images(msg.get("images", []))

selected_suggestion = None
if not st.session_state.messages:
    selected_suggestion = st.pills(
        "Suggestions",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
    )

prompt = st.chat_input(
    "Posez votre question ou joignez une image…",
    accept_file=True,
    file_type=["png", "jpg", "jpeg", "webp"],
)

if selected_suggestion:
    run_agent_turn(SUGGESTIONS[selected_suggestion], None)
    st.rerun()
elif prompt:
    user_text = (prompt.text or "").strip() or "Que représente cette image dans les documents ?"
    img_rel = save_query_image(prompt.files[0]) if prompt.files else None
    run_agent_turn(user_text, img_rel)
