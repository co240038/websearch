"""PDF key points — Streamlit app.

Upload a PDF -> extract text -> key points (bullets) + overall summary.
"""

import streamlit as st

from websearch.document.pipeline import analyze_pdf

st.set_page_config(
    page_title="PDF key points",
    page_icon=":material/summarize:",
)

st.title("PDF key points")
st.caption("Upload a PDF to get its key points as a bulleted list, "
           "followed by a summary of the whole document.")

uploaded = st.file_uploader(
    "Choose a PDF",
    type=["pdf"],
    accept_multiple_files=False,
)

if uploaded is None:
    st.stop()

max_points = st.slider(
    "Maximum key points",
    min_value=3,
    max_value=12,
    value=7,
    help="Fewer points = only the most important; more = broader coverage.",
)

if st.button("Analyze", type="primary", icon=":material/search:"):
    with st.spinner("Extracting text and identifying key points…"):
        result = analyze_pdf(
            uploaded.getvalue(),
            filename=uploaded.name,
            max_points=max_points,
        )

    if not result.ok:
        st.error(result.error, title="Could not analyze this PDF")
        st.stop()

    cols = st.columns(3)
    cols[0].metric("Pages", result.page_count)
    cols[1].metric("Pages with text", result.pages_with_text)
    cols[2].metric("Key points", len(result.key_points))

    for warning in result.warnings:
        st.warning(warning)

    if result.tables:
        with st.expander(f"Tables found ({len(result.tables)})"):
            for t in result.tables:
                st.caption(
                    f"Page {t.page} — {t.n_rows} rows × {t.n_cols} columns "
                    f"({t.source})"
                )
                st.table(t.rows)

    st.divider()
    st.markdown(result.formatted)

    st.download_button(
        "Download as Markdown",
        data=result.formatted,
        file_name=f"{uploaded.name.rsplit('.', 1)[0]}-keypoints.md",
        mime="text/markdown",
        icon=":material/download:",
    )
