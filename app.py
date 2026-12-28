import html
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

from fashion_search.data import get_transforms
from fashion_search.models import FashionEncoder
from fashion_search.utils import search_similar

INDEX_PATH = Path("DATA/processed/baseline_embeddings.pt")
STYLE_PATH = Path("assets/style.css")
FAVICON_PATH = Path("assets/favicon.svg")
CATEGORIES = ["All", "Apparel", "Accessories", "Footwear"]


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@st.cache_resource
def load_encoder() -> tuple[FashionEncoder, torch.device]:
    device = get_device()
    model = FashionEncoder(pretrained=True).to(device)
    model.eval()
    return model, device


@st.cache_resource
def load_catalog() -> tuple[pd.DataFrame, torch.Tensor]:
    data = torch.load(INDEX_PATH, map_location="cpu", weights_only=False)
    df = pd.read_csv(data["csv_path"])
    embeddings: torch.Tensor = data["embeddings"]
    return df, embeddings


def load_css() -> None:
    if STYLE_PATH.exists():
        css = STYLE_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def encode_image(image: Image.Image) -> torch.Tensor:
    model, device = load_encoder()
    transform = get_transforms(is_train=False)
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = model(tensor).cpu()
    return embedding


def crop_image(
    image: Image.Image,
    left_pct: int,
    right_pct: int,
    top_pct: int,
    bottom_pct: int,
) -> Image.Image:
    width, height = image.size
    left = int(width * left_pct / 100)
    right = int(width * right_pct / 100)
    top = int(height * top_pct / 100)
    bottom = int(height * bottom_pct / 100)
    if right <= left + 4 or bottom <= top + 4:
        return image
    return image.crop((left, top, right, bottom))


def build_category_mask(df: pd.DataFrame, category: str) -> torch.Tensor | None:
    if category == "All":
        return None
    mask = df["masterCategory"] == category
    return torch.tensor(mask.to_numpy(), dtype=torch.bool)


def init_state() -> None:
    defaults: dict[str, object] = {
        "query_image": None,
        "query_caption": "",
        "selected_category": "All",
        "top_k": 6,
        "detail_item": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_header() -> None:
    st.markdown(
        """
        <div class="mishel-topbar">
            <div class="mishel-brand-group">
                <span class="mishel-logo"><span class="m-acute">M</span>ISHEL</span>
                <span class="mishel-divider">|</span>
                <span class="mishel-subbrand">FASHION ATELIER</span>
            </div>
            <div class="mishel-tagline">VISUAL SEARCH FOR FASHION</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_upload_view() -> None:
    st.markdown(
        """
        <div class="upload-hero">
            <h1 class="editorial-heading">Search by image</h1>
            <p class="editorial-subheading">
                Upload a look or garment to find visually similar pieces
                from our curated archive.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, center_col, _ = st.columns([1.2, 2.6, 1.2])
    with center_col:
        uploaded = st.file_uploader(
            "Drop an image here",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )
        if uploaded is not None:
            st.session_state["query_image"] = Image.open(uploaded).convert("RGB")
            st.session_state["query_caption"] = uploaded.name
            st.session_state["detail_item"] = None
            st.rerun()


def render_item_detail(df: pd.DataFrame) -> None:
    item_idx, similarity = st.session_state["detail_item"]
    row = df.iloc[item_idx]

    if st.button("← Back to results", key="back_to_results"):
        st.session_state["detail_item"] = None
        st.rerun()

    st.write("")
    left_col, right_col = st.columns([1.05, 1.35], gap="large")
    with left_col:
        st.image(row["image_path"], width="stretch")

    with right_col:
        title = html.escape(str(row["productDisplayName"]))
        article = html.escape(str(row["articleType"]))
        colour = html.escape(str(row["baseColour"]))
        master = html.escape(str(row["masterCategory"]))
        sub = html.escape(str(row["subCategory"]))
        gender = html.escape(str(row["gender"]))
        season = html.escape(str(row["season"]))
        usage = html.escape(str(row["usage"]))

        st.markdown(
            f"""
            <div class="detail-title">{title}</div>
            <div class="detail-sim">
                Similarity <strong>{similarity:.2f}</strong>
            </div>
            <div class="detail-desc">
                A {colour.lower()} {article.lower()} from the {gender.lower()}
                {master.lower()} archive, styled for {usage.lower()} wear.
            </div>
            <div class="detail-specs">
                <div>
                    <div class="spec-label">Category</div>
                    <div class="spec-value">{master} · {sub}</div>
                </div>
                <div>
                    <div class="spec-label">Article Type</div>
                    <div class="spec-value">{article}</div>
                </div>
                <div>
                    <div class="spec-label">Colour</div>
                    <div class="spec-value">{colour}</div>
                </div>
                <div>
                    <div class="spec-label">Gender & Season</div>
                    <div class="spec-value">{gender} · {season}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button(
            "Find similar to this piece",
            key="search_from_detail",
            type="primary",
        ):
            st.session_state["query_image"] = Image.open(row["image_path"]).convert(
                "RGB"
            )
            st.session_state["query_caption"] = str(row["productDisplayName"])
            st.session_state["detail_item"] = None
            st.rerun()


def render_results_view(df: pd.DataFrame, embeddings: torch.Tensor) -> None:
    query_img: Image.Image = st.session_state["query_image"]
    left_col, right_col = st.columns([1.0, 2.05], gap="large")

    with left_col:
        with st.expander("Crop garment", expanded=False):
            left_pct, right_pct = st.slider(
                "Horizontal range (%)", 0, 100, (0, 100), key="crop_x"
            )
            top_pct, bottom_pct = st.slider(
                "Vertical range (%)", 0, 100, (0, 100), key="crop_y"
            )

        active_img = crop_image(query_img, left_pct, right_pct, top_pct, bottom_pct)
        st.image(active_img, width="stretch")

        if st.session_state["query_caption"]:
            st.caption(st.session_state["query_caption"])

        if st.button("Upload new image", key="reset_query", width="stretch"):
            st.session_state["query_image"] = None
            st.session_state["query_caption"] = ""
            st.session_state["detail_item"] = None
            st.rerun()

    with right_col:
        head_col, topk_col = st.columns([3.0, 1.0])
        with head_col:
            st.markdown(
                '<h1 class="editorial-heading">Find similar looks</h1>',
                unsafe_allow_html=True,
            )
        with topk_col:
            top_k = st.selectbox(
                "Top-K",
                options=[3, 6, 9, 12],
                index=[3, 6, 9, 12].index(int(st.session_state["top_k"])),
            )
            st.session_state["top_k"] = top_k

        pill_cols = st.columns(len(CATEGORIES))
        for col, cat in zip(pill_cols, CATEGORIES, strict=True):
            is_selected = st.session_state["selected_category"] == cat
            with col:
                if st.button(
                    cat,
                    key=f"cat_{cat}",
                    type="primary" if is_selected else "secondary",
                    width="stretch",
                ):
                    st.session_state["selected_category"] = cat
                    st.rerun()

        query_embedding = encode_image(active_img)
        mask = build_category_mask(df, str(st.session_state["selected_category"]))
        scores, indices = search_similar(
            query_embedding,
            embeddings,
            top_k=int(st.session_state["top_k"]),
            mask=mask,
        )

        selected_category = str(st.session_state["selected_category"])
        st.markdown(
            f"""
            <div class="results-meta">
                <span>{len(indices)} results · {selected_category}</span>
                <span>Sorted by Similarity</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not indices:
            st.info("No matching pieces found for this category.")
            return

        for row_start in range(0, len(indices), 3):
            grid_cols = st.columns(3, gap="medium")
            batch_indices = indices[row_start : row_start + 3]
            batch_scores = scores[row_start : row_start + 3]
            for col, item_idx, score in zip(
                grid_cols, batch_indices, batch_scores, strict=False
            ):
                row = df.iloc[item_idx]
                title = html.escape(str(row["productDisplayName"]))
                sub = html.escape(f"{row['articleType']} · {row['baseColour']}")
                with col:
                    st.image(row["image_path"], width="stretch")
                    st.markdown(
                        f"""
                        <div class="product-card-meta">
                            <div class="product-title">{title}</div>
                            <div class="product-sim">
                                Similarity <strong>{score:.2f}</strong>
                            </div>
                            <div class="product-sub">{sub}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        "View item",
                        key=f"view_{item_idx}",
                        width="stretch",
                    ):
                        st.session_state["detail_item"] = (item_idx, score)
                        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="ḾISHEL | Visual Search for Fashion",
        page_icon=str(FAVICON_PATH) if FAVICON_PATH.exists() else "Ḿ",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    load_css()
    init_state()
    render_header()

    if not INDEX_PATH.exists():
        st.error("Catalog index not found. Run `python -m scripts.build_index` first.")
        return

    df, embeddings = load_catalog()

    if st.session_state["detail_item"] is not None:
        render_item_detail(df)
    elif st.session_state["query_image"] is None:
        render_upload_view()
    else:
        render_results_view(df, embeddings)


if __name__ == "__main__":
    main()
