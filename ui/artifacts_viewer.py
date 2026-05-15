from __future__ import annotations
from typing import List
import streamlit as st
import pandas as pd
from core import Artifact


def render_artifacts(artifacts: List[Artifact], title: str = "Artifacts"):
    """Render all artifacts grouped by origin module in expandable sections."""
    if not artifacts:
        st.info("No artifacts to display.")
        return

    # Group by origin module
    by_module: dict = {}
    for art in artifacts:
        by_module.setdefault(art.origin_module, []).append(art)

    for module_name, arts in by_module.items():
        with st.expander(f"**{module_name}** ({len(arts)} artifact(s))", expanded=False):
            for art in arts:
                path_label = (", ".join(f"{k}={v}" for k, v in art.hierarchy_path.items())
                              if art.hierarchy_path else "root")
                st.markdown(f"**{art.title}** — node: `{path_label}`")
                if art.description:
                    st.caption(art.description)

                if art.type == "table" and isinstance(art.payload, pd.DataFrame):
                    st.dataframe(art.payload, use_container_width=True)
                    _csv_download(art)
                elif art.type == "plot" and isinstance(art.payload, bytes):
                    st.image(art.payload, use_container_width=True)
                    _png_download(art)
                elif art.type == "text":
                    if str(art.payload).startswith("WARNING") or str(art.payload).startswith("BLOCKING"):
                        st.warning(art.payload)
                    elif str(art.payload).startswith("ERROR"):
                        st.error(art.payload)
                    elif art.title == "Narrative Report":
                        st.markdown(art.payload)
                    else:
                        st.info(art.payload)
                st.divider()


def render_artifacts_by_type(artifacts: List[Artifact]):
    """Render artifacts in tabs: Tables | Plots | Text | Warnings."""
    tables = [a for a in artifacts if a.type == "table"]
    plots = [a for a in artifacts if a.type == "plot"]
    texts = [a for a in artifacts if a.type == "text" and not _is_warning(a)]
    warnings = [a for a in artifacts if a.type == "text" and _is_warning(a)]

    tab_labels = []
    if warnings:
        tab_labels.append(f"⚠ Warnings ({len(warnings)})")
    tab_labels += [f"Tables ({len(tables)})", f"Plots ({len(plots)})", f"Text ({len(texts)})"]

    tabs = st.tabs(tab_labels)
    tab_idx = 0

    if warnings:
        with tabs[tab_idx]:
            for art in warnings:
                st.warning(art.payload)
        tab_idx += 1

    with tabs[tab_idx]:
        if tables:
            for art in tables:
                path_label = (", ".join(f"{k}={v}" for k, v in art.hierarchy_path.items())
                              if art.hierarchy_path else "root")
                st.subheader(f"{art.title} [{path_label}]")
                st.caption(f"Module: {art.origin_module}")
                st.dataframe(art.payload, use_container_width=True)
                _csv_download(art)
                st.divider()
        else:
            st.info("No table artifacts.")
    tab_idx += 1

    with tabs[tab_idx]:
        if plots:
            cols = st.columns(2)
            for i, art in enumerate(plots):
                path_label = (", ".join(f"{k}={v}" for k, v in art.hierarchy_path.items())
                              if art.hierarchy_path else "root")
                with cols[i % 2]:
                    st.caption(f"{art.title} [{path_label}]")
                    st.image(art.payload, use_container_width=True)
                    _png_download(art)
        else:
            st.info("No plot artifacts.")
    tab_idx += 1

    with tabs[tab_idx]:
        if texts:
            for art in texts:
                if art.title == "Narrative Report":
                    st.markdown(art.payload)
                else:
                    st.info(art.payload)
        else:
            st.info("No text artifacts.")


def _is_warning(art: Artifact) -> bool:
    p = str(art.payload)
    return p.startswith("WARNING") or p.startswith("BLOCKING") or p.startswith("ERROR")


def _csv_download(art: Artifact):
    if isinstance(art.payload, pd.DataFrame):
        csv = art.payload.to_csv(index=False).encode("utf-8")
        st.download_button(f"Download {art.title}.csv", csv,
                           file_name=f"{art.title.replace(' ', '_')}.csv",
                           mime="text/csv", key=f"dl_csv_{id(art)}")


def _png_download(art: Artifact):
    if isinstance(art.payload, bytes):
        st.download_button(f"Download {art.title}.png", art.payload,
                           file_name=f"{art.title.replace(' ', '_')}.png",
                           mime="image/png", key=f"dl_png_{id(art)}")
