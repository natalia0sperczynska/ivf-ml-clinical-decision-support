"""Visual theme for the interface.

An editorial, document-like look: white ground, a narrow measure, a monospaced
family for labels and headings, thin rules instead of boxes, and soft fills
with a darker outline of the same hue. The intent is a page that reads as a
clinical report rather than a dashboard, and that survives a projector.

The hues come from the project's own presentation: a deep rose for anything
the model asserts, a pale rose for grounds and rules. The ground stays white
rather than tinted, because a tinted page reads as marketing and this one has
to read as a report.
"""

from __future__ import annotations

# Ground and ink. The ink is a warm near-black rather than a neutral one, so
# it sits with the rose rather than against it.
PAPER = "#ffffff"
INK = "#2a2125"
MUTED = "#7a6b6e"
RULE = "#ecdcd9"
WASH = "#fdf1ed"

# One hue, at two strengths: the deep rose carries anything the model asserts,
# the pale one fills. A second hue would compete with the figures.
ROSE = "#d4919c"
ROSE_EDGE = "#b4576a"
ROSE_DEEP = "#9e2a3c"

# The figures keep their own palette (:mod:`ivf.plots`); these names are the
# page's, and are aliased so nothing importing the old ones breaks.
BLUE, BLUE_EDGE, BLUE_DEEP = ROSE, ROSE_EDGE, ROSE_DEEP
ORANGE = "#f0a868"
ORANGE_EDGE = "#c2763a"
GREEN = "#7fb894"
GREEN_EDGE = "#4a8a63"
PURPLE = "#9d8ec9"
PURPLE_EDGE = "#6b5ba3"

MONO = '"JetBrains Mono", "IBM Plex Mono", "SF Mono", "DejaVu Sans Mono", monospace'
SANS = '"Inter", "Helvetica Neue", "DejaVu Sans", sans-serif'

CSS = f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&display=swap');

  .stApp {{
    background: {PAPER};
    color: {INK};
    font-family: {MONO};
    font-size: 13px;
    line-height: 1.6;
  }}
  .block-container {{ max-width: 1120px; padding-top: 2.2rem; }}

  h1, h2, h3, h4 {{
    font-family: {MONO};
    font-weight: 600;
    color: {INK};
    letter-spacing: -0.01em;
  }}
  h1 {{ font-size: 21px; margin-bottom: 0.2rem; }}
  h2 {{ font-size: 15px; margin-top: 1.6rem; }}
  h3 {{ font-size: 14px; margin-top: 1.4rem; margin-bottom: 0.6rem; }}

  /* Masthead: product name, then a thin rule. */
  .masthead {{
    display: flex; align-items: baseline; gap: 14px;
    padding-bottom: 10px; margin-bottom: 26px;
    border-bottom: 2px solid {ROSE_DEEP};
  }}
  .masthead .name {{ font-size: 15px; font-weight: 600; letter-spacing: -0.01em; }}
  .masthead .tag {{ font-size: 12px; color: {MUTED}; }}

  /* Section label above a block of content. */
  .label {{
    font-size: 11px; font-weight: 500; letter-spacing: 0.08em;
    text-transform: uppercase; color: {MUTED}; margin-bottom: 8px;
  }}

  /* The headline number. No box, just scale and a rule beneath. */
  .figure {{ padding: 4px 0 10px 0; }}
  .figure .value {{
    font-size: 54px; font-weight: 600; line-height: 1.05;
    letter-spacing: -0.03em; color: {ROSE_DEEP};
  }}
  .figure .unit {{ font-size: 13px; color: {MUTED}; margin-top: 2px; }}
  .figure .range {{
    font-size: 12px; color: {MUTED}; margin-top: 10px;
    padding-top: 10px; border-top: 1px solid {RULE};
  }}

  /* Quiet explanatory paragraph. */
  .note {{ font-size: 12px; color: {MUTED}; line-height: 1.65; }}
  .note b {{ color: {INK}; font-weight: 500; }}

  /* Soft-ground aside for interpretation and limits. */
  .aside {{
    background: {WASH};
    border-left: none;
    padding: 12px 14px;
    font-size: 12px;
    color: {MUTED};
    line-height: 1.65;
    margin-top: 18px;
  }}
  .aside b {{ color: {INK}; font-weight: 500; }}

  /* Controls: underlined fields, no heavy boxes. */
  [data-testid="stSidebar"] {{
    background: {WASH};
    border-right: 1px solid {RULE};
  }}
  [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
    border-radius: 0 !important;
  }}
  [data-testid="stSidebar"] * {{ font-family: {MONO}; font-size: 12px; }}
  /* Streamlit draws its icons as ligatures in a Material font. A blanket
     font-family rule above would override it, and the ligature's name
     ("keyboard_double_arrow_left") would render as literal text, so the icon
     fonts are restored here. */
  [data-testid="stIconMaterial"],
  span[class*="material-symbols"],
  span[class*="material-icons"],
  .material-icons, .material-symbols-rounded, .material-symbols-outlined {{
    font-family: "Material Symbols Rounded", "Material Symbols Outlined",
                 "Material Icons" !important;
    font-size: 20px !important;
    font-weight: normal !important;
    letter-spacing: normal !important;
    text-transform: none !important;
  }}
  [data-testid="stSidebarUserContent"] {{ margin-top: -1rem !important; }}
  [data-testid="stSidebar"] h1,
  [data-testid="stSidebar"] h1 * {{
    font-size: 24px !important;
    line-height: 1.2;
    padding-top: 0 !important;
    margin-top: 0 !important;
    margin-bottom: 0.75rem !important;
  }}
  /* Control labels: readable, not decorative. Streamlit's default is a pale
     grey that disappears on a light ground. */
  [data-testid="stSidebar"] label,
  [data-testid="stSidebar"] label p,
  .stSlider label, .stSelectbox label, .stNumberInput label {{
    color: {INK} !important;
    font-size: 12px !important;
    font-weight: 500 !important;
  }}
  [data-testid="stSidebar"] .stMarkdown p {{ color: {INK}; }}

  /* Fields: white with a hairline, never a filled dark block. */
  .stSelectbox div[data-baseweb="select"] > div,
  .stNumberInput [data-testid="stNumberInputContainer"] {{
    background: {PAPER} !important;
    color: {INK} !important;
    border: 1px solid {RULE} !important;
    border-radius: 0 !important;
    font-family: {MONO};
    font-size: 12px;
  }}
  .stNumberInput input {{
    background: transparent !important;
    color: {INK} !important;
    border: 0 !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    font-family: {MONO};
    font-size: 12px;
  }}
  .stSelectbox div[data-baseweb="select"] svg {{ fill: {MUTED}; }}
  [data-baseweb="popover"] li {{
    font-family: {MONO} !important; font-size: 12px !important;
  }}
  /* Steppers on the number input. */
  .stNumberInput button {{
    background: {PAPER} !important;
    color: {INK} !important;
    border: 1px solid {RULE} !important;
  }}

  /* Sliders: Streamlit's accent is red by default. */
  .stSlider [data-baseweb="slider"] [role="slider"] {{
    background: {ROSE_DEEP} !important;
    border-color: {ROSE_DEEP} !important;
    box-shadow: none !important;
  }}
  .stSlider [data-baseweb="slider"] div[data-testid="stSliderTickBar"] {{
    background: {RULE} !important;
  }}
  .stSlider [data-baseweb="slider"] > div > div > div {{
    background: {ROSE} !important;
  }}
  .stSlider [data-testid="stThumbValue"] {{
    color: {ROSE_DEEP} !important; font-size: 11px !important;
  }}

  .stButton > button {{
    background: {PAPER}; color: {INK};
    border: 1px solid {INK}; border-radius: 2px;
    font-family: {MONO}; font-size: 12px; font-weight: 500;
    padding: 6px 18px;
  }}

  /* The patient form is long. Capping the dialog makes it scroll inside its
     own frame rather than pushing past the bottom of the screen. */
  div[role="dialog"] {{ max-height: 86vh; }}
  div[role="dialog"] > div {{ max-height: 80vh; overflow-y: auto; }}
  /* Compact fields: the default padding on a number input is generous, and
     fifty of them add up. */
  div[role="dialog"] .stNumberInput input,
  div[role="dialog"] .stSelectbox div[data-baseweb="select"] > div {{
    padding-top: 2px !important;
    padding-bottom: 2px !important;
  }}
  div[role="dialog"] [data-testid="stWidgetLabel"] p {{
    font-size: 11px !important;
    margin-bottom: 1px !important;
  }}
  div[role="dialog"] [data-testid="stVerticalBlock"] {{ gap: 0.4rem; }}

  [data-testid="stHeader"] {{ background: transparent; }}
  footer, #MainMenu {{ visibility: hidden; }}
  hr {{ border-color: {RULE}; }}
</style>
"""


def masthead(name: str, tagline: str) -> str:
    """Product name and one-line description above a rule."""
    return (
        f'<div class="masthead"><span class="name">{name}</span>'
        f'<span class="tag">{tagline}</span></div>'
    )


def label(text: str) -> str:
    """Small caps section label."""
    return f'<div class="label">{text}</div>'


def figure(value: str, unit: str, range_note: str = "") -> str:
    """The headline number, its unit, and an optional range beneath a rule."""
    extra = f'<div class="range">{range_note}</div>' if range_note else ""
    return (
        f'<div class="figure"><div class="value">{value}</div>'
        f'<div class="unit">{unit}</div>{extra}</div>'
    )


def note(html: str) -> str:
    """Quiet explanatory paragraph."""
    return f'<div class="note">{html}</div>'


def aside(html: str) -> str:
    """Soft-ground block for interpretation and limitations."""
    return f'<div class="aside">{html}</div>'
