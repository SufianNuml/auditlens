"""Page setup and footer, the same on every page."""

from importlib.metadata import PackageNotFoundError, version

import streamlit as st

from auditlens.config import settings

APP_NAME = "AuditLens"


def app_version() -> str:
    """The installed package version, or 'dev'."""
    try:
        return version("auditlens")
    except PackageNotFoundError:  # running from a source tree that was not installed
        return "dev"


def page(title: str, intro: str) -> None:
    """Every page starts the same way: browser tab title, heading, one-line purpose."""
    st.set_page_config(page_title=f"{title} · {APP_NAME}", layout="wide")
    st.title(title)
    st.caption(intro)


def footer() -> None:
    """Model and version on every page: it helps when results differ between machines."""
    st.divider()
    st.caption(
        f"{APP_NAME} {app_version()} · model {settings.ollama_model} · "
        "runs on this machine only, nothing is sent anywhere"
    )
