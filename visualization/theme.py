"""Pirate visual identity: palette, typography and global CSS injection.

This module is UI-only (it is fine for it to import Streamlit -- the
separation-of-concerns rule in the spec applies to the RL logic in
``environments/``, ``agents/``, ``training/`` and ``experiments/``, not to
the presentation layer). No external fonts or CDNs are used so the app has
no runtime network dependency, per spec section 3.
"""

from __future__ import annotations

import streamlit as st

# ---------------------------------------------------------------------------
# Palette -- aged map parchment, dark ship timber, brass and lantern light,
# plus one accent colour per room (see config.defaults.ROOM_METADATA).
# ---------------------------------------------------------------------------
PALETTE = {
    "parchment": "#ede0c8",
    "parchment_dark": "#d9c9a3",
    "ink": "#2b1d0e",
    "wood": "#3b2a1a",
    "wood_dark": "#241a10",
    "brass": "#b8860b",
    "brass_light": "#d4a12b",
    "rope": "#8a6d3b",
    "lantern": "#ffb703",
    "ocean": "#023047",
    "ocean_light": "#219ebc",
    "danger": "#9b2226",
    "success": "#2d6a4f",
}

FONT_STACK_SERIF = "'Iowan Old Style', 'Palatino Linotype', Palatino, Georgia, 'Times New Roman', serif"
FONT_STACK_MONO = "'Cascadia Code', 'Consolas', 'SFMono-Regular', Menlo, monospace"

_CSS_TEMPLATE = """
<style>
:root {{
    --parchment: {parchment};
    --parchment-dark: {parchment_dark};
    --ink: {ink};
    --wood: {wood};
    --wood-dark: {wood_dark};
    --brass: {brass};
    --brass-light: {brass_light};
    --rope: {rope};
    --lantern: {lantern};
    --ocean: {ocean};
    --ocean-light: {ocean_light};
    --danger: {danger};
    --success: {success};
}}

.stApp {{
    background:
        radial-gradient(circle at 15% 10%, rgba(184,134,11,0.10), transparent 45%),
        radial-gradient(circle at 85% 90%, rgba(2,48,71,0.12), transparent 50%),
        var(--parchment);
    color: var(--ink);
    font-family: {font_serif};
}}

section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, var(--wood) 0%, var(--wood-dark) 100%);
    color: var(--parchment);
    border-right: 4px solid var(--brass);
}}
section[data-testid="stSidebar"] * {{
    color: var(--parchment) !important;
}}

h1, h2, h3, h4 {{
    font-family: {font_serif};
    color: var(--wood-dark);
    letter-spacing: 0.02em;
}}

.pte-card {{
    background: rgba(255,255,255,0.35);
    border: 1px solid rgba(184,134,11,0.45);
    border-left: 6px solid var(--brass);
    border-radius: 10px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 1rem;
    box-shadow: 0 2px 6px rgba(43,29,14,0.15);
}}

.pte-badge {{
    display: inline-block;
    padding: 0.15rem 0.6rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    margin-right: 0.4rem;
}}
.pte-badge-done {{ background: var(--success); color: white; }}
.pte-badge-locked {{ background: #6b6b6b; color: white; }}
.pte-badge-current {{ background: var(--lantern); color: var(--ink); }}
.pte-badge-available {{ background: var(--ocean-light); color: white; }}

.pte-status-line {{
    font-family: {font_mono};
    font-size: 0.85rem;
    color: var(--wood);
    background: rgba(217,201,163,0.6);
    border-radius: 6px;
    padding: 0.35rem 0.6rem;
    display: inline-block;
}}

hr.pte-rule {{
    border: none;
    border-top: 2px dashed var(--rope);
    margin: 1.2rem 0;
}}

.stButton>button {{
    background: linear-gradient(180deg, var(--brass-light), var(--brass));
    color: var(--ink);
    border: 1px solid var(--wood-dark);
    border-radius: 8px;
    font-weight: 600;
    box-shadow: 0 2px 3px rgba(0,0,0,0.25);
}}
.stButton>button:hover {{
    filter: brightness(1.08);
    border-color: var(--brass);
}}
</style>
"""


def inject_global_css() -> None:
    """Inject the pirate theme's global CSS once per page render."""
    st.markdown(
        _CSS_TEMPLATE.format(font_serif=FONT_STACK_SERIF, font_mono=FONT_STACK_MONO, **PALETTE),
        unsafe_allow_html=True,
    )


def status_badge(label: str, kind: str) -> str:
    """Return HTML for a small pirate-styled status badge.

    ``kind`` is one of "done", "locked", "current", "available".
    """
    return f'<span class="pte-badge pte-badge-{kind}">{label}</span>'


def card(html_content: str, accent_color: str | None = None) -> None:
    """Render ``html_content`` inside a parchment-style card.

    ``accent_color`` overrides the card's left-border colour (defaults to
    brass) -- used on the landing page to give each room its own accent
    from ``config.defaults.ROOM_METADATA``.
    """
    style = f' style="border-left-color: {accent_color};"' if accent_color else ""
    st.markdown(f'<div class="pte-card"{style}>{html_content}</div>', unsafe_allow_html=True)
