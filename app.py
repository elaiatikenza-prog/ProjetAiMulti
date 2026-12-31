"""
MaintiDoc — Interface Streamlit professionnelle du RAG multimodal agentique.

Lancer : streamlit run app.py
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import requests
import streamlit as st

from src.config import (
    CLIP_MODEL_NAME,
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
    page_title="MaintiDoc — RAG multimodal agentique",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
)

SUGGESTIONS = {
    ":blue[:material/hub:] Architecture du Transformer": "Explique l'architecture générale du modèle Transformer (Figure 1).",
    ":green[:material/table_chart:] Scores BLEU (EN-DE / EN-FR)": "Quels sont les scores BLEU du Transformer big sur EN-DE et EN-FR ?",
    ":orange[:material/image:] Scaled Dot-Product Attention": "Montre-moi la figure du mécanisme Scaled Dot-Product Attention.",
    ":violet[:material/psychology:] Rôle du Multi-Head Attention": "Quel est le rôle du mécanisme Multi-Head Attention ?",
}


# ---------------------------------------------------------------- ressources
@st.cache_resource(show_spinner="Chargement de l'encodeur multimodal CLIP…")
def load_embedder():
    from src.embeddings.clip_embedder import get_embedder

    return get_embedder()


@st.cache_resource(show_spinner="Connexion à la base vectorielle…")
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


def abs_path(p: str | None) -> Path | None:
    if not p:
        return None
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


# ---------------------------------------------------------------- état session
st.session_state.setdefault("messages", [])
st.session_state.setdefault("thread_id", str(uuid.uuid4()))

store = load_store()
models = ollama_models()
indexed_docs = store.list_documents()
total_elements = store.count()

# ---------------------------------------------------------------- barre latérale
with st.sidebar:
    st.markdown("### :material/precision_manufacturing: MaintiDoc")
    st.caption("Assistant documentaire multimodal · CLIP · LangGraph")

    if models:
        st.badge("Ollama actif", icon=":material/check_circle:", color="green")
    else:
        st.badge("Mode démo locale", icon=":material/bolt:", color="orange")
        st.caption(f"CLIP + {store.backend} actifs sans serveur Ollama.")

    st.space("small")
    st.subheader("Base documentaire")
    uploaded_pdf = st.file_uploader("Importer un manuel PDF", type=["pdf"])
    describe = st.checkbox(
        "Descriptions VLM des figures",
        value=True,
        help=f"Utilise {VLM_MODEL} ou le cache local pour décrire les figures.",
    )
    force = st.checkbox("Forcer la réindexation", value=False)

    with st.container(horizontal=True):
        run_upload = st.button(
            "Indexer",
            icon=":material/upload_file:",
            disabled=uploaded_pdf is None,
            width="stretch",
        )
        run_default = st.button(
            "PDF exemple",
            icon=":material/auto_stories:",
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

        with st.status(f"Indexation de {pdf_path.name}…", expanded=True) as status:
            summary = index_pdf(
                pdf_path,
                force=force,
                describe_images=describe,
                progress=st.write,
            )
            status.update(label="Indexation terminée", state="complete", expanded=False)
        st.toast(f"{summary.get('total', 0)} éléments indexés", icon=":material/check_circle:")
        st.rerun()

    st.space("small")
    st.subheader("Configuration agent")
    llm_options = [m for m in models if "vl" not in m] or [LLM_MODEL]
    llm = st.selectbox("Modèle LLM", llm_options)
    reasoning = st.toggle("Raisonnement détaillé", value=False)
    show_trace = st.toggle("Afficher la trace ReAct", value=True)

    if st.button("Nouvelle conversation", icon=":material/refresh:", width="stretch"):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()


# ---------------------------------------------------------------- helpers affichage
def render_step(step: dict) -> None:
    if step["kind"] == "reasoning":
        st.markdown(f":material/psychology: **Raisonnement** · `{step['t']} s`")
        st.caption(step["text"][:1500])
    elif step["kind"] == "action":
        st.markdown(f":material/build: **Action** · `{step['t']} s` → `{step['tool']}`")
        st.code(json.dumps(step["args"], ensure_ascii=False, indent=1), language="json")
    elif step["kind"] == "observation":
        sources = step["data"].get("sources")
        st.markdown(f":material/visibility: **Observation** · `{step['t']} s` ← `{step['tool']}`")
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
                        "Extrait": (s.get("contenu") or s.get("description_vlm") or "")[:160],
                    }
                    for s in sources
                ],
                hide_index=True,
                width="stretch",
            )


def render_images(images: list[str]) -> None:
    files = [abs_path(i) for i in images if abs_path(i) and abs_path(i).is_file()]
    if files:
        st.markdown("**Figures associées**")
        cols = st.columns(min(3, len(files)))
        for idx, file_path in enumerate(files):
            cols[idx % len(cols)].image(str(file_path), caption=file_path.name, width="stretch")


def run_agent_turn(question_text: str, image_rel: str | None = None) -> None:
    st.session_state.messages.append({"role": "user", "content": question_text, "image": image_rel})
    with st.chat_message("user"):
        if image_rel:
            st.image(str(abs_path(image_rel)), width=240)
        st.markdown(question_text)

    from src.agent.graph import stream_agent

    load_embedder()
    steps, images, answer = [], [], ""
    with st.chat_message("assistant"):
        with st.status("Analyse et recherche multimodale en cours…", expanded=show_trace) as status:
            try:
                for step in stream_agent(
                    question_text,
                    image_rel,
                    thread_id=st.session_state.thread_id,
                    model=llm,
                    reasoning=reasoning,
                ):
                    steps.append(step)
                    if step["kind"] == "answer":
                        answer = step["text"]
                    else:
                        if show_trace:
                            render_step(step)
                        if step["kind"] == "action":
                            status.update(label=f"Exécution de `{step['tool']}`…")
                        if step["kind"] == "observation":
                            for src in step["data"].get("sources", []):
                                if src.get("type") == "image" and src.get("image") not in images:
                                    images.append(src["image"])
                n_calls = sum(s["kind"] == "action" for s in steps)
                status.update(
                    label=f"Terminé — {n_calls} outil(s) utilisé(s)",
                    state="complete",
                    expanded=False,
                )
            except Exception as error:
                status.update(label="Erreur d'exécution", state="error")
                answer = f"Une erreur est survenue pendant l'exécution de l'agent : `{error}`"
        st.markdown(answer)
        render_images(images)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "steps": steps, "images": images}
    )


# ---------------------------------------------------------------- en-tête & KPIs
st.title("MaintiDoc — Assistant RAG multimodal")
st.caption(
    "Analyse documentaire et recherche croisée texte / tableaux / figures "
    "(PyMuPDF · OpenCLIP · ChromaDB · LangGraph)"
)

kpi1, kpi2, kpi3 = st.columns(3)
with kpi1.container(border=True):
    st.metric(
        "Documents indexés",
        f"{len(indexed_docs)}",
        indexed_docs[0]["pdf"] if indexed_docs else "Aucun PDF",
        delta_color="off",
    )
with kpi2.container(border=True):
    st.metric(
        "Vecteurs multimodaux",
        f"{total_elements}",
        f"Base {store.backend}",
        delta_color="off",
    )
with kpi3.container(border=True):
    st.metric(
        "Encodeur & moteur",
        CLIP_MODEL_NAME,
        f"Ollama ({llm})" if models else "Mode démo CLIP local",
        delta_color="off",
    )

st.space("small")

# ---------------------------------------------------------------- onglets principaux
tab_agent, tab_search, tab_content = st.tabs(
    [
        ":material/chat: Assistant Agent RAG",
        ":material/search: Recherche Multimodale",
        ":material/folder_open: Contenu Extrait",
    ]
)

with tab_agent:
    if total_elements == 0:
        st.info("La base vectorielle est vide. Cliquez sur **PDF exemple** dans la barre latérale pour indexer le document.")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("image"):
                st.image(str(abs_path(msg["image"])), width=240)
            if msg.get("steps") and show_trace:
                with st.expander("Trace ReAct (raisonnement & sources)", expanded=False):
                    for step in msg["steps"]:
                        if step["kind"] != "answer":
                            render_step(step)
            st.markdown(msg["content"])
            render_images(msg.get("images", []))

    selected_suggestion = None
    if not st.session_state.messages:
        st.caption("Exemples de requêtes à tester :")
        selected_suggestion = st.pills(
            "Suggestions",
            list(SUGGESTIONS.keys()),
            label_visibility="collapsed",
        )

    prompt = st.chat_input(
        "Posez une question sur le document ou joignez une image…",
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

with tab_search:
    st.markdown(
        "Recherche directe par **similarité cosinus** dans l'espace latent CLIP "
        "(requête texte ou image, sans appel LLM)."
    )

    mode = st.segmented_control(
        "Type de requête",
        ["Texte", "Image"],
        default="Texte",
        width="content",
    )

    col_left, col_right = st.columns([3, 1])
    with col_right:
        filtre = st.pills(
            "Modalité",
            ["tous", "texte", "image", "tableau"],
            default="tous",
        )
        k = st.slider("Nombre de résultats (k)", 1, 15, 5)

    query_text, query_img = None, None
    with col_left:
        if mode == "Image":
            query_img = st.file_uploader(
                "Charger une image requête",
                type=["png", "jpg", "jpeg", "webp"],
                key="search_img_uploader",
            )
        else:
            query_text = st.text_input(
                "Requête de recherche (de préférence en anglais pour CLIP)",
                "scaled dot-product attention diagram",
            )

    if st.button("Lancer la recherche", type="primary", icon=":material/search:"):
        if not query_text and not query_img:
            st.warning("Veuillez saisir une requête ou sélectionner une image.")
        else:
            from PIL import Image
            from src.retrieval.search import rechercher

            load_embedder()
            results = rechercher(
                texte=query_text or None,
                image=Image.open(query_img) if query_img else None,
                type_resultat=filtre or "tous",
                k=k,
            )
            if not results:
                st.warning("Aucun résultat trouvé.")
            for rank, r in enumerate(results, start=1):
                with st.container(border=True):
                    badge_color = {"image": "orange", "tableau": "green"}.get(r["type"], "blue")
                    st.markdown(
                        f"**#{rank}** :{badge_color}-badge[{r['type'].upper()}] "
                        f"**{r['pdf']}** · Page {r['page']} · "
                        f"Similarité cosinus : `{r['similarity']:.3f}`"
                    )
                    if r["type"] == "image" and r["image"]:
                        ci, ct = st.columns([1, 2])
                        ci.image(r["image"], width="stretch")
                        ct.caption(r["description"] or "(pas de description VLM)")
                    else:
                        st.write(r["document"])
                        if r["type"] == "tableau" and r["image"]:
                            st.image(r["image"], width="stretch")

with tab_content:
    manifests = sorted(PROCESSED_DIR.glob("*/manifest.json"))
    if not manifests:
        st.info("Aucun document extrait pour l'instant.")
    for mf in manifests:
        data = json.loads(mf.read_text(encoding="utf-8"))
        with st.expander(
            f"{data['pdf']} — {len(data['pages'])} pages · "
            f"{len(data['images'])} figures · {len(data['tables'])} tableaux",
            expanded=True,
        ):
            st.markdown("#### Figures extraites")
            from src.multimodal.image_describer import CACHE_FILE, cache_key

            cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.is_file() else {}
            for img in data["images"]:
                with st.container(border=True):
                    ci, ct = st.columns([1, 2])
                    ci.image(img["path"], caption=f"Page {img['page']} — {img['filename']}", width="stretch")
                    if img.get("caption"):
                        ct.markdown(
                            f"**Légende :** {img['caption']}"
                            + (f" _(partie {img['position']})_" if img.get("position") else "")
                        )
                    ct.caption(cache.get(cache_key(img["path"]), "(pas de description VLM)"))

            st.markdown("#### Tableaux détectés")
            for tb in data["tables"]:
                with st.container(border=True):
                    st.caption(f"Page {tb['page']}")
                    c_img, c_md = st.columns([1, 1])
                    c_img.image(tb["preview"], width="stretch")
                    c_md.markdown(Path(tb["path"]).read_text(encoding="utf-8"))
