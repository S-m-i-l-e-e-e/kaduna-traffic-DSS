# ================================================================================
# KADUNA STATE ROAD TRAFFIC CRASH DSS v2.0
# WITH AGENCY-SPECIFIC RECOMMENDATION SYSTEM
# ================================================================================
# Description: Complete rebuild with Nigerian-context action recommendations
# ================================================================================

import json
import os
import warnings
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from datetime import datetime
import base64
from io import BytesIO

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

st.set_page_config(
    page_title="Kaduna Traffic Crash DSS v2.0",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================================================================================
# CSS STYLING
# ================================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Great+Vibes&display=swap');

/* GLOBAL BACKGROUND */
.stApp {
    background: linear-gradient(135deg, #ffffff 0%, #fff5f7 25%, #fef0f5 50%, #f8f0fa 75%, #ffffff 100%) !important;
    background-attachment: fixed !important;
}
section.main > div {background: transparent !important;}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ffffff 0%, #fff0f5 50%, #f5e6f0 100%) !important;
    border-right: 1px solid rgba(200, 160, 180, 0.2) !important;
}
section[data-testid="stSidebar"] > div {background: transparent !important;}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #1a0a1a !important;
    text-shadow: none !important;
}
section[data-testid="stSidebar"] .stRadio > div {
    background: rgba(255, 230, 240, 0.8) !important;
    border-radius: 10px !important;
    padding: 6px !important;
    border: 1px solid rgba(220, 180, 200, 0.3) !important;
}

/* TYPOGRAPHY */
html, body, [class*="css"] {
    font-family: 'Cambria', 'Georgia', 'Times New Roman', serif !important;
    color: #0a0a0a !important;
}

.main-header {
    font-family: 'Great Vibes', cursive !important;
    font-size: 3.5rem !important;
    color: #c06070 !important;
    text-align: center !important;
    margin-bottom: 0.5rem !important;
    text-shadow: 1px 1px 3px rgba(0,0,0,0.08) !important;
    line-height: 1.2 !important;
}

.sub-header {
    font-family: 'Cambria', 'Georgia', serif !important;
    font-size: 1.2rem !important;
    color: #1a0a1a !important;
    text-align: center !important;
    margin-bottom: 1.5rem !important;
}

/* METRIC CARDS */
.metric-card {
    background: rgba(255, 255, 255, 0.95) !important;
    border-radius: 16px !important;
    padding: 1.2rem !important;
    text-align: center !important;
    box-shadow: 0 4px 20px rgba(200, 160, 180, 0.12) !important;
    border: 1px solid rgba(220, 180, 200, 0.25) !important;
    color: #1a0a1a !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease !important;
}
.metric-card:hover {
    transform: translateY(-3px) !important;
    box-shadow: 0 8px 30px rgba(200, 160, 180, 0.18) !important;
}
.metric-card h4 {
    color: #c06070 !important;
    margin-bottom: 0.5rem !important;
    font-weight: 600 !important;
}

/* INFO / WARNING / ERROR BOXES */
.info-box {
    background: rgba(255, 255, 255, 0.95) !important;
    border-radius: 14px !important;
    padding: 1.5rem !important;
    border-left: 5px solid #d4a5b5 !important;
    color: #1a0a1a !important;
    box-shadow: 0 4px 15px rgba(200, 160, 180, 0.1) !important;
}
.info-box h4 {
    color: #c06070 !important;
    margin-top: 0 !important;
}

.warning-box {
    background: rgba(255, 250, 240, 0.95) !important;
    border-radius: 14px !important;
    padding: 1rem !important;
    border-left: 5px solid #f0c040 !important;
    color: #3a2a0a !important;
}

.error-box {
    background: rgba(255, 240, 240, 0.95) !important;
    border-radius: 14px !important;
    padding: 1rem !important;
    border-left: 5px solid #e07070 !important;
    color: #3a0a0a !important;
}

/* PREDICTION CARDS */
.prediction-mild {
    background: linear-gradient(135deg, rgba(120, 200, 140, 0.9), rgba(100, 190, 130, 0.7)) !important;
    border-left: 5px solid #5cb85c !important;
    border-radius: 16px !important;
    padding: 1.5rem !important;
    color: white !important;
    box-shadow: 0 6px 25px rgba(100, 190, 130, 0.25) !important;
}

.prediction-moderate {
    background: linear-gradient(135deg, rgba(240, 180, 80, 0.9), rgba(230, 160, 60, 0.7)) !important;
    border-left: 5px solid #f0ad4e !important;
    border-radius: 16px !important;
    padding: 1.5rem !important;
    color: white !important;
    box-shadow: 0 6px 25px rgba(240, 180, 80, 0.25) !important;
}

.prediction-severe {
    background: linear-gradient(135deg, rgba(220, 100, 100, 0.9), rgba(200, 80, 80, 0.7)) !important;
    border-left: 5px solid #d9534f !important;
    border-radius: 16px !important;
    padding: 1.5rem !important;
    color: white !important;
    box-shadow: 0 6px 25px rgba(220, 100, 100, 0.3) !important;
    animation: pulse 2.5s infinite !important;
}

@keyframes pulse {
    0% {transform: scale(1); box-shadow: 0 6px 25px rgba(220, 100, 100, 0.25);}
    50% {transform: scale(1.008); box-shadow: 0 8px 35px rgba(220, 100, 100, 0.4);}
    100% {transform: scale(1); box-shadow: 0 6px 25px rgba(220, 100, 100, 0.25);}
}

.override-banner {
    background: rgba(255, 248, 230, 0.95) !important;
    border: 2px solid #f0c040 !important;
    border-radius: 12px !important;
    padding: 1rem !important;
    color: #3a2a0a !important;
    margin: 0.5rem 0 !important;
}

/* RECOMMENDATION CARDS */
.recommendation-card {
    background: rgba(255, 255, 255, 0.95) !important;
    border-radius: 14px !important;
    padding: 1.2rem !important;
    border-left: 4px solid #d4a5b5 !important;
    color: #1a0a1a !important;
    margin-bottom: 0.8rem !important;
    box-shadow: 0 3px 12px rgba(200, 160, 180, 0.1) !important;
    transition: transform 0.2s ease !important;
}
.recommendation-card:hover {
    transform: translateX(4px) !important;
    box-shadow: 0 5px 20px rgba(200, 160, 180, 0.15) !important;
}
.recommendation-card h5 {
    color: #c06070 !important;
    margin-top: 0 !important;
    margin-bottom: 0.5rem !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
}
.recommendation-card .priority-high {
    color: #c05050 !important;
    font-weight: bold !important;
}
.recommendation-card .priority-medium {
    color: #d09030 !important;
    font-weight: bold !important;
}
.recommendation-card .priority-low {
    color: #50a060 !important;
    font-weight: bold !important;
}

.agency-frsc { border-left-color: #e07070 !important; }
.agency-sema { border-left-color: #60a0d0 !important; }
.agency-ministry { border-left-color: #60c080 !important; }
.agency-lga { border-left-color: #e0b040 !important; }
.agency-health { border-left-color: #a070c0 !important; }

/* BUTTONS */
.stButton > button {
    background: linear-gradient(135deg, #e8a0b0, #d4a0c0) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'Cambria', serif !important;
    font-weight: bold !important;
    padding: 0.75rem 2rem !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(200, 140, 170, 0.25) !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #f0b0c0, #e0b0d0) !important;
    box-shadow: 0 6px 25px rgba(200, 140, 170, 0.4) !important;
    transform: translateY(-2px) !important;
}

/* INPUT FIELDS */
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] > div > div {
    background: rgba(255, 255, 255, 0.95) !important;
    color: #1a0a1a !important;
    border: 1px solid rgba(220, 180, 200, 0.4) !important;
    border-radius: 10px !important;
    box-shadow: 0 2px 8px rgba(200, 160, 180, 0.08) !important;
}
[data-testid="stNumberInput"] input:focus,
[data-testid="stSelectbox"] > div > div:focus {
    border-color: #d4a5b5 !important;
    box-shadow: 0 0 0 3px rgba(212, 165, 181, 0.15) !important;
}
[data-testid="stNumberInput"] label,
[data-testid="stSelectbox"] label {
    color: #c06070 !important;
    font-weight: 600 !important;
}

/* DROPDOWN MENU POPUP - light pink with black text */
/* Target the popup container */
[data-testid="stSelectbox"] [data-baseweb="popover"],
[data-testid="stMultiselect"] [data-baseweb="popover"],
[data-baseweb="popover"] {
    background: #fff0f5 !important;
    border: 1px solid #d4a5b5 !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 15px rgba(200, 160, 180, 0.2) !important;
}

/* Target the menu/list inside popup */
[data-testid="stSelectbox"] [data-baseweb="menu"],
[data-testid="stMultiselect"] [data-baseweb="menu"],
[data-baseweb="menu"] {
    background: #fff0f5 !important;
    border-radius: 10px !important;
}

/* Target list items - multiple selectors for compatibility */
[data-testid="stSelectbox"] li,
[data-testid="stMultiselect"] li,
[data-baseweb="menu"] li,
[data-testid="stSelectbox"] [role="option"],
[data-testid="stMultiselect"] [role="option"] {
    background: #fff0f5 !important;
    color: #0a0a0a !important;
}

/* Hover state */
[data-testid="stSelectbox"] li:hover,
[data-testid="stMultiselect"] li:hover,
[data-baseweb="menu"] li:hover,
[data-testid="stSelectbox"] [role="option"]:hover,
[data-testid="stMultiselect"] [role="option"]:hover {
    background: #f8d0e0 !important;
    color: #0a0a0a !important;
}

/* Selected state */
[data-testid="stSelectbox"] [aria-selected="true"],
[data-testid="stMultiselect"] [aria-selected="true"] {
    background: #f0c0d0 !important;
    color: #0a0a0a !important;
}

/* The dropdown input box itself (closed state) */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiselect"] [data-baseweb="select"] > div,
[data-testid="stSelectbox"] [data-baseweb="input"] > div,
[data-testid="stMultiselect"] [data-baseweb="input"] > div {
    background: #fff8fa !important;
    border: 1px solid #d4a5b5 !important;
    color: #0a0a0a !important;
}

/* SVG arrow icon in dropdown */
[data-testid="stSelectbox"] svg,
[data-testid="stMultiselect"] svg {
    fill: #c06070 !important;
}

/* Placeholder text */
[data-testid="stSelectbox"] input::placeholder,
[data-testid="stMultiselect"] input::placeholder {
    color: #5a4a5a !important;
}

/* All text inside dropdown */
[data-testid="stSelectbox"] [data-baseweb="select"] *,
[data-testid="stMultiselect"] [data-baseweb="select"] * {
    color: #0a0a0a !important;
}

/* DATA TABLES */
[data-testid="stDataFrame"] {
    background: rgba(255, 255, 255, 0.95) !important;
    border-radius: 12px !important;
    box-shadow: 0 4px 15px rgba(200, 160, 180, 0.1) !important;
    border: 1px solid rgba(220, 180, 200, 0.2) !important;
}
[data-testid="stDataFrame"] th {
    background: linear-gradient(135deg, #f0d8e0, #e8d0e0) !important;
    color: #2a0a1a !important;
    font-weight: 600 !important;
}
[data-testid="stDataFrame"] td {
    color: #1a0a1a !important;
}
[data-testid="stDataFrame"] tr:nth-child(even) {
    background: rgba(255, 245, 250, 0.5) !important;
}

/* METRICS */
[data-testid="stMetricValue"] {
    color: #c06070 !important;
    font-weight: bold !important;
}
[data-testid="stMetricLabel"] {
    color: #1a0a1a !important;
}

/* EXPANDERS */
.streamlit-expanderHeader {
    background: rgba(255, 255, 255, 0.9) !important;
    color: #c06070 !important;
    border-radius: 10px !important;
    border: 1px solid rgba(220, 180, 200, 0.3) !important;
    font-weight: 500 !important;
}
.streamlit-expanderContent {
    background: rgba(255, 255, 255, 0.85) !important;
    color: #1a0a1a !important;
    border-radius: 0 0 10px 10px !important;
}

/* TABS */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255, 255, 255, 0.7) !important;
    border-radius: 12px 12px 0 0 !important;
    border-bottom: 1px solid rgba(220, 180, 200, 0.2) !important;
}
.stTabs [data-baseweb="tab"] {
    color: #1a0a1a !important;
    font-weight: 500 !important;
}
.stTabs [aria-selected="true"] {
    color: #c06070 !important;
    border-bottom: 2px solid #c06070 !important;
    font-weight: 600 !important;
}

/* DOWNLOAD BUTTONS */
.stDownloadButton > button {
    background: rgba(255, 230, 240, 0.8) !important;
    color: #3a0a1a !important;
    border: 1px solid rgba(220, 180, 200, 0.4) !important;
    border-radius: 10px !important;
    font-weight: 500 !important;
    transition: all 0.2s ease !important;
}
.stDownloadButton > button:hover {
    background: rgba(255, 220, 235, 0.95) !important;
    box-shadow: 0 4px 15px rgba(200, 160, 180, 0.2) !important;
    color: #1a0a1a !important;
}

/* SLIDER & OTHER WIDGETS */
[data-testid="stSlider"] > div {
    background: transparent !important;
}
[data-testid="stSlider"] [role="slider"] {
    background: #d4a5b5 !important;
    border-color: #c06070 !important;
}

/* HIDE DEFAULT ELEMENTS */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* SCROLLBAR */
::-webkit-scrollbar {
    width: 8px;
}
::-webkit-scrollbar-track {
    background: rgba(255, 245, 250, 0.5);
}
::-webkit-scrollbar-thumb {
    background: rgba(200, 160, 180, 0.4);
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: rgba(200, 160, 180, 0.6);
}

/* PORTAL DROPDOWNS - Streamlit renders these outside the component tree */
/* We target them by the data-baseweb attributes that appear on the body portal */
[data-portal="true"] [data-baseweb="popover"],
[data-portal="true"] [data-baseweb="menu"],
body [data-baseweb="popover"],
body [data-baseweb="menu"] {
    background: #fff0f5 !important;
    border: 1px solid #d4a5b5 !important;
    border-radius: 10px !important;
}

/* Target ALL elements inside the dropdown menu */
[data-portal="true"] [data-baseweb="menu"] *,
body [data-baseweb="menu"] *,
[data-portal="true"] [data-baseweb="popover"] *,
body [data-baseweb="popover"] * {
    background: #fff0f5 !important;
    color: #0a0a0a !important;
}

/* But keep hover states working */
[data-portal="true"] [data-baseweb="menu"] li:hover,
body [data-baseweb="menu"] li:hover,
[data-portal="true"] [role="option"]:hover,
body [role="option"]:hover,
[data-portal="true"] [data-baseweb="menu"] [data-baseweb="menu-item"]:hover,
body [data-baseweb="menu"] [data-baseweb="menu-item"]:hover {
    background: #f8d0e0 !important;
    color: #0a0a0a !important;
}

/* Selected state */
[data-portal="true"] [aria-selected="true"],
body [aria-selected="true"] {
    background: #f0c0d0 !important;
    color: #0a0a0a !important;
}

/* Override any dark backgrounds that might be set inline */
[data-baseweb="menu"] [style*="background: rgb(19"],
[data-baseweb="menu"] [style*="background-color: rgb(19"],
[data-baseweb="menu"] [style*="background: #1"],
[data-baseweb="menu"] [style*="background-color: #1"] {
    background: #fff0f5 !important;
    color: #0a0a0a !important;
}

/* TOOLTIPS - the small box that appears on hover */
/* Target ALL possible tooltip selectors aggressively */
[data-testid="stTooltip"],
[data-baseweb="tooltip"],
[role="tooltip"],
[data-testid="stTooltip"] > div,
[data-baseweb="tooltip"] > div,
[role="tooltip"] > div,
[data-testid="stTooltip"] > div > div,
[data-baseweb="tooltip"] > div > div,
[role="tooltip"] > div > div,
[data-testid="stTooltip"] [class*="stTooltip"],
[data-baseweb="tooltip"] [class*="tooltip"] {
    background: #fff0f5 !important;
    border: 1px solid #d4a5b5 !important;
    border-radius: 8px !important;
    color: #0a0a0a !important;
    box-shadow: 0 2px 10px rgba(200, 160, 180, 0.2) !important;
}

/* Force ALL text inside tooltips to be dark */
[data-testid="stTooltip"] *,
[data-baseweb="tooltip"] *,
[role="tooltip"] * {
    color: #0a0a0a !important;
    background: #fff0f5 !important;
}

/* But keep the tooltip arrow/pointer styled too */
[data-testid="stTooltip"] [class*="arrow"],
[data-baseweb="tooltip"] [class*="arrow"] {
    background: #fff0f5 !important;
    border-color: #d4a5b5 !important;
}

/* CATCH-ALL: Force all readable text to be very dark */
p, span, div, li, td, th, label, h1, h2, h3, h4, h5, h6, small, strong, em,
.stMarkdown p, .stMarkdown span, .stMarkdown div,
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] span,
[data-testid="stMarkdownContainer"] div,
[data-testid="stText"] p,
[data-testid="stText"] span,
[data-testid="stDataFrame"] td,
[data-testid="stDataFrame"] th,
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stNumberInput"] label,
[data-testid="stSelectbox"] label,
[data-testid="stMultiselect"] label,
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4,
.streamlit-expanderHeader,
.streamlit-expanderContent,
.stTabs [data-baseweb="tab"] {
    color: #0a0a0a !important;
}

/* But keep white text inside prediction cards */
.prediction-mild, .prediction-moderate, .prediction-severe,
.prediction-mild *, .prediction-moderate *, .prediction-severe * {
    color: white !important;
}

/* And keep metric labels slightly lighter */
[data-testid="stMetricLabel"] {
    color: #3a2a3a !important;
}

/* But keep prediction cards white */
.prediction-mild *, .prediction-moderate *, .prediction-severe * {
    color: white !important;
}
</style>
""", unsafe_allow_html=True)

# JavaScript to force dropdown styling
st.markdown("""
<script>
function styleDropdowns() {
    var menus = document.querySelectorAll('[data-baseweb="menu"], [data-baseweb="popover"], [role="listbox"]');
    menus.forEach(function(menu) {
        menu.style.background = '#fff0f5';
        menu.style.border = '1px solid #d4a5b5';
        menu.style.borderRadius = '10px';
        menu.style.boxShadow = '0 4px 15px rgba(200, 160, 180, 0.2)';
        var items = menu.querySelectorAll('li, [role="option"]');
        items.forEach(function(item) {
            item.style.background = '#fff0f5';
            item.style.color = '#0a0a0a';
        });
    });

    // Style tooltips - very aggressive
    var tooltips = document.querySelectorAll('[data-testid="stTooltip"], [data-baseweb="tooltip"], [role="tooltip"]');
    tooltips.forEach(function(tip) {
        tip.style.setProperty('background', '#fff0f5', 'important');
        tip.style.setProperty('border', '1px solid #d4a5b5', 'important');
        tip.style.setProperty('border-radius', '8px', 'important');
        tip.style.setProperty('color', '#0a0a0a', 'important');
        tip.style.setProperty('box-shadow', '0 2px 10px rgba(200, 160, 180, 0.2)', 'important');
        var tipChildren = tip.querySelectorAll('*');
        tipChildren.forEach(function(child) {
            child.style.setProperty('background', '#fff0f5', 'important');
            child.style.setProperty('color', '#0a0a0a', 'important');
        });
    });
}
styleDropdowns();
setInterval(styleDropdowns, 500);
var observer = new MutationObserver(function(mutations) {
    styleDropdowns();
});
observer.observe(document.body, { childList: true, subtree: true });
</script>
""", unsafe_allow_html=True)
st.markdown(
    """
    <style>
    /* Change the background of the main selector box */
    div[data-baseweb="select"] > div {
        background-color: #E6E6FA !important; /* Lilac */
    }
    
    /* Change the text color of the items inside the selector box */
    div[data-baseweb="select"] span {
        color: black !important;
    }

    /* Change the background and text color of selected tags (pill-like items) */
    span[data-baseweb="tag"] {
        background-color: #D8BFD8 !important; /* Thistle/Lilac variation */
        color: black !important;
    }
    
    /* Change the dropdown menu list items background and text */
    div[role="listbox"] ul {
        background-color: #E6E6FA !important;
    }
    div[role="listbox"] ul li {
        color: black !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ================================================================================
# CONSTANTS AND CONFIGURATION
# ================================================================================
CORE_LGAS = ['Chikun', 'Igabi', 'Zaria', 'Kaduna North', 'Lere', 'Kagarko', 'Birnin Gwari', 'Makarfi']
QUARTERS = ['Q1', 'Q2', 'Q3', 'Q4']

SECTORS = {
    'Kaduna North Sector': ['Zaria', 'Makarfi', 'Kudan', 'Ikara', 'Kubau', 'Soba', 'Sabon Gari'],
    'Kaduna Southern Sector': ['Zangon Kataf', "Jema'a", 'Kaura', 'Kauru', 'Jaba', 'Sanga', 'Kachia', 'Kagarko'],
    'Kaduna Western Sector': ['Birnin Gwari', 'Giwa', 'Igabi'],
    'Kaduna Eastern Sector': ['Kaduna North', 'Kaduna South', 'Chikun', 'Kajuru', 'Lere']
}

INPUT_LIMITS = {
    'vehicles': {'min': 0, 'max': 280, 'max_realistic': 120, 'label': 'Number of Vehicles'},
    'speeding': {'min': 0, 'max': 120, 'max_realistic': 60, 'label': 'Speeding Violations'},
    'drunk': {'min': 0, 'max': 5, 'max_realistic': 2, 'label': 'Drunk Driving Cases'},
    'weather': {'min': 0, 'max': 60, 'max_realistic': 20, 'label': 'Poor Weather Incidents'},
    'road': {'min': 0, 'max': 55, 'max_realistic': 20, 'label': 'Bad Road Conditions'},
    'faulty': {'min': 0, 'max': 120, 'max_realistic': 20, 'label': 'Faulty Vehicles'},
    'bad_driving': {'min': 0, 'max': 220, 'max_realistic': 40, 'label': 'Bad Driving Cases'}
}

MAX_REALISTIC_ACCIDENTS = 120
ABSOLUTE_MAX_ACCIDENTS = 150
MAX_KILLED = 250
MAX_INJURED = 600

# ================================================================================
# RECOMMENDATION ENGINE - NIGERIAN CONTEXT ACTIONS
# ================================================================================
RECOMMENDATION_DB = {
    'severity': {
        'Mild': {
            'frsc': [
                ('MEDIUM', 'Deploy routine patrol units on identified corridors'),
                ('LOW', 'Conduct spot checks for vehicle roadworthiness'),
                ('LOW', 'Issue advisory radio messages on safe driving practices')
            ],
            'sema': [
                ('LOW', 'Maintain standby ambulance at zonal command'),
                ('LOW', 'Verify emergency contact lines are operational')
            ],
            'ministry': [
                ('LOW', 'Schedule routine road maintenance inspection'),
                ('LOW', 'Clear drainage channels ahead of forecast rain')
            ],
            'lga': [
                ('LOW', 'Brief LGA traffic marshals on current risk factors'),
                ('LOW', 'Monitor market day traffic flow patterns')
            ],
            'health': [
                ('LOW', 'Ensure primary health centres have trauma first-aid kits'),
                ('LOW', 'Confirm referral pathways to General Hospitals are clear')
            ]
        },
        'Moderate': {
            'frsc': [
                ('HIGH', 'Deploy enhanced patrol with breathalyzer units on high-risk routes'),
                ('HIGH', 'Establish temporary speed checkpoints at identified black spots'),
                ('MEDIUM', 'Coordinate with VIO for vehicle inspection blitz'),
                ('MEDIUM', 'Issue public safety alert via NTA Kaduna and social media')
            ],
            'sema': [
                ('HIGH', 'Pre-position ambulance and rescue equipment at sector hub'),
                ('MEDIUM', 'Activate emergency operations centre for 24-hour monitoring'),
                ('MEDIUM', 'Brief volunteer emergency response teams')
            ],
            'ministry': [
                ('MEDIUM', 'Deploy road maintenance crew to patch critical potholes within 48 hours'),
                ('MEDIUM', 'Install temporary warning signs at identified bad road sections'),
                ('LOW', 'Coordinate with Federal Controller of Works for federal road segments')
            ],
            'lga': [
                ('MEDIUM', 'Restrict heavy vehicle movement during peak hours where feasible'),
                ('MEDIUM', 'Mobilize LGA traffic wardens to high-volume junctions'),
                ('LOW', 'Suspend non-essential road digging/construction permits')
            ],
            'health': [
                ('MEDIUM', 'Alert General Hospitals in sector to prepare trauma bays'),
                ('MEDIUM', 'Verify blood bank supplies at Barau Dikko and St. Gerald\'s'),
                ('LOW', 'Brief orthopaedic and surgical teams on standby protocol')
            ]
        },
        'Severe': {
            'frsc': [
                ('CRITICAL', 'Declare emergency traffic protocol - all patrol units deployed'),
                ('CRITICAL', 'Request military police support for traffic control if needed'),
                ('HIGH', 'Establish 24-hour command post at sector FRSC office'),
                ('HIGH', 'Deploy tow trucks and heavy rescue equipment to standby positions'),
                ('MEDIUM', 'Coordinate with NURTW and NARTO to suspend night journeys')
            ],
            'sema': [
                ('CRITICAL', 'Full activation of State Emergency Operations Centre (SEOC)'),
                ('CRITICAL', 'Deploy all available ambulances and fire service units to sector'),
                ('HIGH', 'Request NEMA backup for mass casualty incident preparedness'),
                ('HIGH', 'Activate LGA emergency response committees')
            ],
            'ministry': [
                ('HIGH', 'Emergency road repair - deploy asphalt crew within 24 hours'),
                ('HIGH', 'Coordinate with KADIPA for traffic diversion routes if needed'),
                ('MEDIUM', 'Suspend all road construction permits in affected sector'),
                ('MEDIUM', 'Deploy flood control measures if weather-related')
            ],
            'lga': [
                ('HIGH', 'Implement LGA-level curfew on commercial vehicle night operations'),
                ('MEDIUM', 'Open temporary holding areas for accident debris clearance'),
                ('MEDIUM', 'Coordinate with traditional leaders for community traffic safety messaging')
            ],
            'health': [
                ('CRITICAL', 'Activate mass casualty protocol at all tertiary hospitals'),
                ('HIGH', 'Request emergency blood donation drive via radio/TV'),
                ('HIGH', 'Deploy mobile medical units to sector if available'),
                ('MEDIUM', 'Alert private hospitals (Ahmadu Bello University Teaching Hospital, etc.) for referral surge')
            ]
        }
    },
    'casualty_pattern': {
        'high_fatality': {
            'frsc': [
                ('HIGH', 'Focus enforcement on speed reduction - deploy speed guns and rumble strips'),
                ('HIGH', 'Inspect commercial vehicles for passenger capacity violations')
            ],
            'sema': [
                ('HIGH', 'Pre-position body bags and mortuary services coordination'),
                ('MEDIUM', 'Alert cemetery/morgue facilities for capacity management')
            ],
            'health': [
                ('HIGH', 'Prepare trauma resuscitation teams - fatality-prone crashes need immediate airway management'),
                ('MEDIUM', 'Verify availability of O-negative blood supplies')
            ]
        },
        'high_injury': {
            'frsc': [
                ('MEDIUM', 'Enforce seatbelt and helmet compliance - injury reduction focus'),
                ('MEDIUM', 'Target motorcycle (okada) regulation - major injury source')
            ],
            'sema': [
                ('HIGH', 'Pre-position splints, stretchers, and spinal immobilization equipment'),
                ('MEDIUM', 'Coordinate with Red Cross for first responder augmentation')
            ],
            'health': [
                ('HIGH', 'Prepare orthopaedic theatre schedules - fracture management surge expected'),
                ('MEDIUM', 'Alert physiotherapy departments for post-crash rehabilitation capacity')
            ]
        },
        'balanced': {
            'frsc': [
                ('MEDIUM', 'Balanced enforcement across all violation types')
            ],
            'sema': [
                ('MEDIUM', 'Standard mass casualty preparedness')
            ],
            'health': [
                ('MEDIUM', 'General trauma preparedness without specialty surge')
            ]
        }
    },
    'dominant_factor': {
        'speeding_spv': {
            'frsc': [
                ('HIGH', 'Deploy speed enforcement cameras or manual speed traps'),
                ('MEDIUM', 'Install temporary speed limit signage and rumble strips')
            ],
            'ministry': [
                ('MEDIUM', 'Review road design for adequate sight distances at curves')
            ]
        },
        'drunk_and_driving_dad': {
            'frsc': [
                ('HIGH', 'Deploy breathalyzer checkpoints at entertainment district exits'),
                ('HIGH', 'Coordinate with Nigeria Police for DUI prosecution support')
            ]
        },
        'poor_weather': {
            'ministry': [
                ('HIGH', 'Emergency drainage clearance and pothole patching'),
                ('MEDIUM', 'Deploy road surface friction treatment if available')
            ],
            'frsc': [
                ('MEDIUM', 'Issue weather-specific travel advisories')
            ]
        },
        'bad_road': {
            'ministry': [
                ('CRITICAL', 'Emergency repair contract activation - no bureaucratic delays'),
                ('HIGH', 'Install temporary traffic control at worst sections')
            ],
            'lga': [
                ('MEDIUM', 'LGA contribution to material sourcing for emergency repair')
            ]
        },
        'faulty_vehicle': {
            'frsc': [
                ('HIGH', 'Vehicle inspection blitz with VIO at motor parks'),
                ('MEDIUM', 'Target commercial vehicle brake and tyre condition checks')
            ]
        },
        'bad_driving': {
            'frsc': [
                ('HIGH', 'Driver re-education campaign at NURTW/NARTO garages'),
                ('MEDIUM', 'Public awareness campaign on overtaking and lane discipline')
            ],
            'lga': [
                ('MEDIUM', 'Community engagement through traditional and religious leaders')
            ]
        }
    }
}

AGENCY_INFO = {
    'frsc': {'name': 'Federal Road Safety Corps', 'icon': '🚨', 'color': '#e74c3c'},
    'sema': {'name': 'State Emergency Management Agency', 'icon': '🚑', 'color': '#3498db'},
    'ministry': {'name': 'Ministry of Works & Transport', 'icon': '🛣️', 'color': '#2ecc71'},
    'lga': {'name': 'LGA Administration', 'icon': '🏛️', 'color': '#f39c12'},
    'health': {'name': 'Health Services', 'icon': '🏥', 'color': '#9b59b6'}
}

PRIORITY_ICONS = {
    'CRITICAL': '🔴',
    'HIGH': '🟠',
    'MEDIUM': '🟡',
    'LOW': '🟢'
}

# ================================================================================
# GEOJSON LOADING
# ================================================================================
@st.cache_data
def load_nigeria_lga_geojson():
    possible_paths = [
        os.path.join(BASE_DIR, 'nigeria-lga.geojson'),
        os.path.join(BASE_DIR, 'nigeria-lga.geojson.txt'),
        os.path.join(BASE_DIR, 'data', 'nigeria-lga.geojson'),
        os.path.join(BASE_DIR, 'data', 'nigeria-lga.geojson.txt'),
        os.path.join(BASE_DIR, 'geojson', 'nigeria-lga.geojson'),
        os.path.join(BASE_DIR, 'geojson', 'nigeria-lga.geojson.txt'),
    ]
    for path in possible_paths:
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                kaduna_features = []
                for feature in data.get('features', []):
                    props = feature.get('properties', {})
                    state_name = str(props.get('NAME_1', ''))
                    lga_name = str(props.get('NAME_2', ''))
                    if 'Kaduna' in state_name:
                        feature['properties']['LGA'] = lga_name
                        kaduna_features.append(feature)
                if kaduna_features:
                    st.success(f"✅ Loaded {len(kaduna_features)} Kaduna LGAs from {path}")
                    return {"type": "FeatureCollection", "features": kaduna_features}
                else:
                    st.warning(f"⚠️ Found file but no Kaduna LGAs matched.")
                    return None
            except Exception as e:
                st.warning(f"⚠️ Error loading {path}: {e}")
                continue
    return None

def get_kaduna_lga_geojson():
    file_geojson = load_nigeria_lga_geojson()
    if file_geojson is not None and len(file_geojson.get('features', [])) > 0:
        return file_geojson
    st.error("""
    ❌ **GeoJSON file not found!**
    Download: https://raw.githubusercontent.com/qedsoftware/geojson_data/main/nigeria-lga.geojson
    Save as `nigeria-lga.geojson` in the same folder as Dashboard.py
    """)
    st.stop()

# ================================================================================
# MODEL LOADING
# ================================================================================
@st.cache_resource
def load_all_models():
    models_dict = {}
    try:
        models_dict['severity_model'] = joblib.load(os.path.join(BASE_DIR, 'models', 'severity_model.pkl'))
        models_dict['accident_model'] = joblib.load(os.path.join(BASE_DIR, 'models', 'accident_model.pkl'))
        models_dict['kill_model'] = joblib.load(os.path.join(BASE_DIR, 'models', 'kill_model.pkl'))
        models_dict['inj_model'] = joblib.load(os.path.join(BASE_DIR, 'models', 'inj_model.pkl'))
        models_dict['le_lga'] = joblib.load(os.path.join(BASE_DIR, 'models', 'le_lga.pkl'))
        models_dict['le_quarter'] = joblib.load(os.path.join(BASE_DIR, 'models', 'le_quarter.pkl'))
        models_dict['knowledge_base'] = joblib.load(os.path.join(BASE_DIR, 'models', 'knowledge_base.pkl'))
        models_dict['training_summary'] = joblib.load(os.path.join(BASE_DIR, 'models', 'training_summary.pkl'))
        return models_dict
    except FileNotFoundError as e:
        st.error(f"❌ Model file not found: {e}\n\nPlease run 'python train_models.py' first.")
        st.stop()

@st.cache_data
def load_data():
    dataframe = pd.read_csv(os.path.join(BASE_DIR, 'kaduna_accidents_cleaned.csv'))
    lga_to_sector = {}
    for sector, lgas in SECTORS.items():
        for lga in lgas:
            lga_to_sector[lga] = sector
    dataframe['sector'] = dataframe['kaduna_lga'].map(lga_to_sector)
    return dataframe

# ================================================================================
# INPUT VALIDATION
# ================================================================================
def validate_inputs(vehicles, speeding, drunk, weather, road, faulty, bad_driving):
    validation_errors = []
    validation_warnings = []
    inputs = {
        'vehicles': vehicles, 'speeding': speeding, 'drunk': drunk,
        'weather': weather, 'road': road, 'faulty': faulty, 'bad_driving': bad_driving
    }
    for key, value in inputs.items():
        limits = INPUT_LIMITS[key]
        if value > limits['max']:
            validation_errors.append(f"{limits['label']}: {value} exceeds maximum ({limits['max']}).")
        elif value > limits['max_realistic']:
            validation_warnings.append(f"{limits['label']}: {value} is unusually high (typical: 0-{limits['max_realistic']}).")

    factor_score = (speeding * 2.5 + drunk * 3.0 + weather * 1.0 + road * 1.5 + faulty * 1.0 + bad_driving * 2.0)
    if factor_score > 500:
        validation_errors.append(f"Combined factor score ({factor_score:.0f}) is extremely high.")
    elif factor_score > 200:
        validation_warnings.append(f"Combined factor score ({factor_score:.0f}) is very high.")

    return len(validation_errors) == 0, validation_warnings, validation_errors

# ================================================================================
# RULE-BASED PREDICTION
# ================================================================================
def rule_based_predict(models_loaded, lga, quarter, vehicles, speeding, drunk, weather, road, faulty, bad_driving):
    kb_data = models_loaded['knowledge_base']
    baseline = kb_data.get('lga_baselines', {}).get(lga, {
        'avg_accidents': 15.0, 'std_accidents': 10.0, 'avg_killed': 10.0,
        'avg_injured': 50.0, 'avg_vehicles': 30.0, 'kill_ratio': 0.8,
        'inj_ratio': 4.0, 'fatality_rate': 75.0
    })

    avg_vehicles = baseline.get('avg_vehicles', 30.0)
    avg_accidents = baseline.get('avg_accidents', 15.0)
    kill_ratio = baseline.get('kill_ratio', 0.8)
    inj_ratio = baseline.get('inj_ratio', 4.0)

    factors = {
        'speeding_spv': speeding, 'drunk_and_driving_dad': drunk,
        'poor_weather': weather, 'bad_road': road,
        'faulty_vehicle': faulty, 'bad_driving': bad_driving
    }

    fw = kb_data.get('factor_weights', {
        'speeding_spv': 2.5, 'drunk_and_driving_dad': 3.0,
        'poor_weather': 1.0, 'bad_road': 1.5,
        'faulty_vehicle': 1.0, 'bad_driving': 2.0
    })

    total_factor_score = sum(factors[k] * fw.get(k, 1.0) for k in factors)
    factor_modifier = 1 + (total_factor_score / 100)
    vehicle_mod = 1 + (vehicles / avg_vehicles) if avg_vehicles > 0 else 1
    q_mod = kb_data.get('quarter_mods', {}).get(quarter, {'acc_mod': 1.0, 'kill_mod': 1.0, 'inj_mod': 1.0})

    predicted_acc = avg_accidents * factor_modifier * vehicle_mod * q_mod.get('acc_mod', 1.0)
    predicted_acc = min(ABSOLUTE_MAX_ACCIDENTS, max(1, round(predicted_acc)))

    severity_label = 'Mild' if predicted_acc <= 10 else 'Moderate' if predicted_acc <= 25 else 'Severe'
    predicted_killed = min(MAX_KILLED, max(0, round(predicted_acc * kill_ratio * q_mod.get('kill_mod', 1.0))))
    predicted_injured = min(MAX_INJURED, max(0, round(predicted_acc * inj_ratio * q_mod.get('inj_mod', 1.0))))

    return {
        'predicted_accidents': int(predicted_acc),
        'predicted_killed': int(predicted_killed),
        'predicted_injured': int(predicted_injured),
        'severity': severity_label,
        'method': 'rule_based',
        'confidence': 0.55,
        'ml_confidence': 0.0,
        'factor_score': round(total_factor_score, 1)
    }

# ================================================================================
# HYBRID PREDICTION
# ================================================================================
def hybrid_predict(models_loaded, lga, quarter, vehicles, speeding, drunk, weather, road, faulty, bad_driving, input_warnings=None):
    kb_data = models_loaded['knowledge_base']
    le_lga = models_loaded['le_lga']
    le_quarter = models_loaded['le_quarter']

    if lga not in CORE_LGAS:
        return {'error': f'LGA {lga} not in training data. Available: {CORE_LGAS}'}

    lga_enc = le_lga.transform([lga])[0]
    q_enc = le_quarter.transform([quarter])[0]
    features = np.array([[lga_enc, q_enc, speeding, drunk, weather, road, faulty, bad_driving, vehicles]])

    ml_accidents = models_loaded['accident_model'].predict(features)[0]
    ml_severity = models_loaded['severity_model'].predict(features)[0]
    ml_severity_proba = models_loaded['severity_model'].predict_proba(features)[0]
    ml_confidence = float(np.max(ml_severity_proba))

    trees = np.array([tree.predict(features)[0] for tree in models_loaded['accident_model'].estimators_])
    regression_uncertainty = float(np.std(trees)) / (ml_accidents + 1)

    rule_result = rule_based_predict(models_loaded, lga, quarter, vehicles, speeding, drunk, weather, road, faulty, bad_driving)

    use_rule_based = False
    override_reason = ""

    if ml_confidence < 0.61:
        use_rule_based = True
        override_reason = f"ML confidence too low ({ml_confidence:.2f} < 0.61)"
    elif regression_uncertainty > 0.5:
        use_rule_based = True
        override_reason = f"High prediction uncertainty ({regression_uncertainty:.2f})"
    elif ml_accidents < 1 or ml_accidents > MAX_REALISTIC_ACCIDENTS * 1.5:
        use_rule_based = True
        override_reason = f"ML predicted unrealistic value ({ml_accidents:.1f})"
    elif input_warnings and len(input_warnings) > 0:
        use_rule_based = True
        override_reason = f"Input values outside training distribution ({len(input_warnings)} warnings)"

    if use_rule_based:
        result = rule_result.copy()
        result['override_reason'] = override_reason
        result['ml_prediction'] = round(float(ml_accidents), 1)
        result['ml_severity'] = str(ml_severity)
        return result

    final_accidents = min(ABSOLUTE_MAX_ACCIDENTS, max(1, round(ml_accidents)))
    severity_label = 'Mild' if final_accidents <= 10 else 'Moderate' if final_accidents <= 25 else 'Severe'

    kill_ratio = models_loaded['kill_model'].predict(features)[0]
    inj_ratio = models_loaded['inj_model'].predict(features)[0]

    q_mod = kb_data.get('quarter_mods', {}).get(quarter, {'kill_mod': 1.0, 'inj_mod': 1.0})
    baseline = kb_data.get('lga_baselines', {}).get(lga, {'kill_ratio': 0.8, 'inj_ratio': 4.0})

    blended_kill = 0.5 * kill_ratio + 0.5 * baseline.get('kill_ratio', 0.8)
    blended_inj = 0.5 * inj_ratio + 0.5 * baseline.get('inj_ratio', 4.0)

    predicted_killed = min(MAX_KILLED, max(0, round(final_accidents * blended_kill * q_mod.get('kill_mod', 1.0))))
    predicted_injured = min(MAX_INJURED, max(0, round(final_accidents * blended_inj * q_mod.get('inj_mod', 1.0))))

    return {
        'predicted_accidents': int(final_accidents),
        'predicted_killed': int(predicted_killed),
        'predicted_injured': int(predicted_injured),
        'severity': severity_label,
        'method': 'ml_hybrid',
        'confidence': round(ml_confidence, 2),
        'ml_confidence': round(ml_confidence, 2),
        'regression_uncertainty': round(regression_uncertainty, 2),
        'override_reason': None,
        'factor_score': rule_result['factor_score']
    }

# ================================================================================
# RECOMMENDATION GENERATION ENGINE
# ================================================================================
def generate_recommendations(result, inputs, lga, quarter, sector_name):
    """
    Generate context-aware, agency-specific recommendations based on:
    - Severity level (Mild/Moderate/Severe)
    - Casualty pattern (high fatality vs high injury vs balanced)
    - Dominant causal factor
    - Quarter seasonality
    - Sector context
    """
    severity = result['severity']
    predicted_acc = result['predicted_accidents']
    predicted_killed = result['predicted_killed']
    predicted_injured = result['predicted_injured']

    # Determine casualty pattern
    fatality_rate = predicted_killed / max(predicted_acc, 1) * 100
    injury_rate = predicted_injured / max(predicted_acc, 1) * 100

    if fatality_rate > injury_rate * 1.5:
        casualty_pattern = 'high_fatality'
        casualty_desc = f"High Fatality Pattern ({fatality_rate:.1f}% fatality rate vs {injury_rate:.1f}% injury rate)"
    elif injury_rate > fatality_rate * 1.5:
        casualty_pattern = 'high_injury'
        casualty_desc = f"High Injury Pattern ({injury_rate:.1f}% injury rate vs {fatality_rate:.1f}% fatality rate)"
    else:
        casualty_pattern = 'balanced'
        casualty_desc = f"Balanced Casualty Pattern ({fatality_rate:.1f}% fatality, {injury_rate:.1f}% injury)"

    # Determine dominant factor
    factor_scores = {
        'speeding_spv': inputs['speeding'] * 2.5,
        'drunk_and_driving_dad': inputs['drunk'] * 3.0,
        'poor_weather': inputs['weather'] * 1.0,
        'bad_road': inputs['road'] * 1.5,
        'faulty_vehicle': inputs['faulty'] * 1.0,
        'bad_driving': inputs['bad_driving'] * 2.0
    }
    dominant_factor = max(factor_scores, key=factor_scores.get)
    factor_names = {
        'speeding_spv': 'Speeding Violations',
        'drunk_and_driving_dad': 'Drunk Driving',
        'poor_weather': 'Poor Weather',
        'bad_road': 'Bad Road Conditions',
        'faulty_vehicle': 'Faulty Vehicles',
        'bad_driving': 'Bad Driving Behavior'
    }
    dominant_factor_name = factor_names[dominant_factor]

    # Build recommendations
    recommendations = {
        'severity': severity,
        'casualty_pattern': casualty_pattern,
        'casualty_desc': casualty_desc,
        'dominant_factor': dominant_factor,
        'dominant_factor_name': dominant_factor_name,
        'agencies': {}
    }

    # Get base severity recommendations
    for agency, actions in RECOMMENDATION_DB['severity'][severity].items():
        recommendations['agencies'][agency] = list(actions)

    # Add casualty pattern specific recommendations
    if casualty_pattern in RECOMMENDATION_DB['casualty_pattern']:
        for agency, actions in RECOMMENDATION_DB['casualty_pattern'][casualty_pattern].items():
            if agency not in recommendations['agencies']:
                recommendations['agencies'][agency] = []
            recommendations['agencies'][agency].extend(actions)

    # Add dominant factor recommendations
    if dominant_factor in RECOMMENDATION_DB['dominant_factor']:
        for agency, actions in RECOMMENDATION_DB['dominant_factor'][dominant_factor].items():
            if agency not in recommendations['agencies']:
                recommendations['agencies'][agency] = []
            recommendations['agencies'][agency].extend(actions)

    # Add quarter-specific context
    quarter_context = {
        'Q1': "Harmattan season: reduced visibility, dusty conditions, higher fatality risk per accident",
        'Q2': "Rainy season onset: slippery roads, increased aquaplaning risk, growing traffic volume",
        'Q3': "Peak rainy season: flooding, road erosion, highest accident volume quarter",
        'Q4': "Dry season return: harvest traffic, increased commercial activity, holiday travel surge"
    }
    recommendations['quarter_context'] = quarter_context.get(quarter, "")
    recommendations['sector_name'] = sector_name

    return recommendations


def render_recommendation_card(agency_key, actions, severity):
    """Render a single agency recommendation card without accidental markdown code block triggers"""
    agency = AGENCY_INFO[agency_key]
    priority_class = {
        'CRITICAL': 'priority-high',
        'HIGH': 'priority-high',
        'MEDIUM': 'priority-medium',
        'LOW': 'priority-low'
    }

    # CRITICAL: Keep HTML tags pushed completely to the left boundary edge of strings.
    # Eliminating multi-line indents drops the implicit code-block markdown parsing.
    card_html = f'<div class="recommendation-card agency-{agency_key}"><h5>{agency["icon"]} {agency["name"]}</h5><ul style="margin: 0; padding-left: 1.2rem;">'

    for priority, action in actions:
        p_class = priority_class.get(priority, 'priority-medium')
        icon = PRIORITY_ICONS.get(priority, '⚪')
        card_html += f'<li style="margin-bottom: 0.4rem;"><span class="{p_class}">{icon} [{priority}]</span> {action}</li>'

    card_html += "</ul></div>"
    return card_html


def generate_recommendation_report(result, recommendations, lga, quarter, inputs):
    """Generate a text report for download"""
    report = f"""
KADUNA STATE ROAD TRAFFIC CRASH DSS - ACTION RECOMMENDATION REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}
{'='*70}

SCENARIO SUMMARY
----------------
LGA: {lga}
Quarter: {quarter}
Sector: {recommendations['sector_name']}

INPUT PARAMETERS:
- Vehicles: {inputs['vehicles']}
- Speeding Violations: {inputs['speeding']}
- Drunk Driving: {inputs['drunk']}
- Poor Weather: {inputs['weather']}
- Bad Road Conditions: {inputs['road']}
- Faulty Vehicles: {inputs['faulty']}
- Bad Driving: {inputs['bad_driving']}

PREDICTION RESULTS:
- Severity: {result['severity'].upper()}
- Predicted Accidents: {result['predicted_accidents']}
- Estimated Killed: {result['predicted_killed']}
- Estimated Injured: {result['predicted_injured']}
- Prediction Method: {result['method']}
- Confidence: {result['confidence']:.0%}

CASUALTY ANALYSIS:
- Pattern: {recommendations['casualty_desc']}
- Dominant Factor: {recommendations['dominant_factor_name']}

SEASONAL CONTEXT:
{recommendations['quarter_context']}

{'='*70}
AGENCY-SPECIFIC RECOMMENDED ACTIONS
{'='*70}

"""

    for agency_key, actions in recommendations['agencies'].items():
        agency = AGENCY_INFO[agency_key]
        report += f"{agency['icon']} {agency['name']} {'-'*50}\n"
        for priority, action in actions:
            report += f"  [{priority}] {action}\n"

    report += f"{'='*70}\nEND OF REPORT\n"
    return report

# ================================================================================
# CHOROPLETH MAP FUNCTIONS
# ================================================================================
def create_lga_choropleth_plotly(dataframe, metric='total_accidents', title='Accident Intensity by LGA'):
    if not PLOTLY_AVAILABLE:
        st.error("📦 Plotly not installed. Run: `pip install plotly`")
        return None

    lga_data = dataframe.groupby('kaduna_lga').agg({
        'total_accidents': 'sum', 'num_killed': 'sum',
        'num_injured': 'sum', 'num_vehicles': 'sum'
    }).reset_index()

    all_lgas = [
        'Birnin Gwari', 'Chikun', 'Giwa', 'Igabi', 'Ikara', 'Jaba', "Jema'a",
        'Kachia', 'Kaduna North', 'Kaduna South', 'Kagarko', 'Kajuru', 'Kaura',
        'Kauru', 'Kubau', 'Kudan', 'Lere', 'Makarfi', 'Sabon Gari', 'Sanga',
        'Soba', 'Zangon Kataf', 'Zaria'
    ]

    lga_data_dict = dict(zip(lga_data['kaduna_lga'], lga_data[metric]))
    full_data = {lga: lga_data_dict.get(lga, 0) for lga in all_lgas}
    plot_df = pd.DataFrame({'LGA': list(full_data.keys()), 'value': list(full_data.values())})
    geojson = get_kaduna_lga_geojson()
    max_val = max(plot_df['value']) if max(plot_df['value']) > 0 else 1

    fig = px.choropleth_mapbox(
        plot_df, geojson=geojson, locations='LGA', color='value',
        featureidkey='properties.LGA', color_continuous_scale='Reds',
        range_color=(0, max_val), mapbox_style='white-bg', zoom=7.5,
        center={"lat": 10.5, "lon": 7.7}, opacity=0.85,
        labels={'value': metric.replace('_', ' ').title()},
        title=title, height=600
    )

    fig.update_layout(
        paper_bgcolor='#faf8fa', plot_bgcolor='#faf8fa',
        font=dict(family='Cambria, Georgia, serif', color='#0a0a0a'),
        title_font=dict(size=18, color='#c06070'),
        margin={"r": 0, "t": 50, "l": 0, "b": 0},
        coloraxis_colorbar=dict(
            title=dict(text=metric.replace('_', ' ').title(), font=dict(color='#0a0a0a')),
            tickfont=dict(color='#0a0a0a'), bgcolor='rgba(255, 255, 255, 0.95)',
            bordercolor='rgba(180, 140, 180, 0.3)', borderwidth=1
        )
    )
    fig.update_traces(
        hovertemplate='<b>%{location}</b><br>' + metric.replace('_', ' ').title() + ': %{z:,.0f}<br><extra></extra>',
        marker_line_width=1.5, marker_line_color='rgba(200,200,200,0.6)'
    )
    return fig

def create_sector_choropleth_plotly(dataframe, title='Accident Intensity by Sector'):
    if not PLOTLY_AVAILABLE:
        st.error("📦 Plotly not installed. Run: `pip install plotly`")
        return None

    sector_data = dataframe.groupby('sector').agg({
        'total_accidents': 'sum', 'num_killed': 'sum', 'num_injured': 'sum', 'num_vehicles': 'sum'
    }).reset_index()
    sector_metric_map = dict(zip(sector_data['sector'], sector_data['total_accidents']))

    all_geojson = get_kaduna_lga_geojson()
    sector_geojson = {"type": "FeatureCollection", "features": []}

    for sector_name, lgas in SECTORS.items():
        sector_features = [f for f in all_geojson['features'] if f['properties'].get('LGA') in lgas]
        if sector_features:
            all_coords = []
            for f in sector_features:
                coords = f['geometry']['coordinates'][0]
                all_coords.extend(coords)
            if all_coords:
                lons = [c[0] for c in all_coords]
                lats = [c[1] for c in all_coords]
                min_lon, max_lon = min(lons), max(lons)
                min_lat, max_lat = min(lats), max(lats)
                padding = 0.05
                polygon = [
                    [min_lon - padding, min_lat - padding],
                    [max_lon + padding, min_lat - padding],
                    [max_lon + padding, max_lat + padding],
                    [min_lon - padding, max_lat + padding],
                    [min_lon - padding, min_lat - padding]
                ]
                value = sector_metric_map.get(sector_name, 0)
                sector_geojson["features"].append({
                    "type": "Feature",
                    "properties": {"Sector": sector_name, "LGAs": ", ".join(lgas), "value": int(value)},
                    "geometry": {"type": "Polygon", "coordinates": [polygon]}
                })

    sector_names = list(SECTORS.keys())
    sector_values = [sector_metric_map.get(s, 0) for s in sector_names]
    plot_df = pd.DataFrame({'Sector': sector_names, 'value': sector_values})
    max_val = max(sector_values) if max(sector_values) > 0 else 1

    fig = px.choropleth_mapbox(
        plot_df, geojson=sector_geojson, locations='Sector', color='value',
        featureidkey='properties.Sector', color_continuous_scale='Reds',
        range_color=(0, max_val), mapbox_style='white-bg', zoom=7.5,
        center={"lat": 10.5, "lon": 7.7}, opacity=0.75,
        labels={'value': 'Total Accidents'}, title=title, height=600
    )

    fig.update_layout(
        paper_bgcolor='#faf8fa', plot_bgcolor='#faf8fa',
        font=dict(family='Cambria, Georgia, serif', color='#0a0a0a'),
        title_font=dict(size=18, color='#c06070'), margin={"r": 0, "t": 50, "l": 0, "b": 0},
        coloraxis_colorbar=dict(
            title=dict(text='Total Accidents', font=dict(color='#1a0a1a')),
            tickfont=dict(color='#0a0a0a'), bgcolor='rgba(255, 255, 255, 0.95)',
            bordercolor='rgba(180, 140, 180, 0.3)', borderwidth=1
        )
    )
    fig.update_traces(
        hovertemplate='<b>%{location}</b><br>Total Accidents: %{z:,.0f}<br><extra></extra>',
        marker_line_width=2, marker_line_color='rgba(200,200,200,0.6)'
    )
    return fig

# ================================================================================
# MAIN APPLICATION
# ================================================================================
models = load_all_models()
df = load_data()
kb = models['knowledge_base']
ts = models['training_summary']

st.sidebar.title("🚦 Kaduna Crash DSS v2.0")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", [
    "🏠 Home", "📊 Data Explorer", "🤖 Accident Predictor", 
    "📋 Agency Actions", "📈 Research Analytics", "ℹ️ Model Info"
])

# ================================================================================
# HOME PAGE
# ================================================================================
if page == "🏠 Home":
    st.markdown('<p class="main-header">Kaduna State Road Traffic Crash DSS</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Hybrid ML Decision Support System with Agency-Specific Action Recommendations</p>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1: st.metric("Total LGAs Covered", "23", "8 Core for Prediction")
    with col2: st.metric("Quarters Analyzed", "25", "Q1 2020 - Q1 2026")
    with col3: st.metric("Prediction Method", "Hybrid", "ML + Rule-Based")
    with col4: st.metric("Agencies Served", "5", "FRSC, SEMA, Ministry, LGA, Health")

    st.markdown("""
    <div class="info-box">
    <h4>🎯 About This System</h4>
    <p>This DSS predicts road traffic crash severity, fatalities, and injuries for <strong>8 LGAs</strong> in Kaduna State.</p>
    <p>The system uses a <strong>hybrid architecture</strong>:</p>
    <ul>
        <li><strong>Machine Learning</strong> (Random Forest) for pattern recognition</li>
        <li><strong>Rule-Based Fallback</strong> when ML confidence is below 61%</li>
        <li><strong>Input Validation</strong> prevents absurd values</li>
        <li><strong>Quarterly Seasonality</strong> (Q1 crashes are more fatal)</li>
        <li><strong>LGA-Specific Baselines</strong> for localized accuracy</li>
        <li><strong>Interactive Choropleth Maps</strong> for spatial visualization</li>
        <li><strong>Agency-Specific Recommendations</strong> for actionable response</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📋 Core 8 LGAs with Prediction Support")
    cols = st.columns(4)
    for i, lga_name in enumerate(CORE_LGAS):
        with cols[i % 4]:
            baseline_data = kb.get('lga_baselines', {}).get(lga_name, {})
            avg_acc = baseline_data.get('avg_accidents', 0.0)
            fatality_r = baseline_data.get('fatality_rate', 0.0)
            st.markdown(f"""
            <div class="metric-card">
                <h4>{lga_name}</h4>
                <p>Avg: <strong>{avg_acc:.1f}</strong> accidents/quarter</p>
                <p>Fatality: <strong>{fatality_r:.1f}%</strong></p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🗺️ Sector Division (Research Analysis)")
    for sector_title, sector_lgas in SECTORS.items():
        with st.expander(f"📍 {sector_title} ({len(sector_lgas)} LGAs)"):
            st.write(", ".join(sector_lgas))

    st.markdown("---")
    st.markdown("### 🚨 Agency Action Framework")
    st.markdown("""
    <div class="info-box">
    <h4>How Recommendations Work</h4>
    <p>When you run a prediction, the system automatically generates <strong>agency-specific action cards</strong> based on:</p>
    <ul>
        <li><strong>Severity Level</strong> (Mild → Routine patrols; Severe → Full emergency activation)</li>
        <li><strong>Casualty Pattern</strong> (High fatality → trauma focus; High injury → orthopaedic surge)</li>
        <li><strong>Dominant Factor</strong> (Speeding → speed traps; Bad road → emergency repair)</li>
        <li><strong>Quarter Context</strong> (Q1 Harmattan → visibility measures; Q3 rains → drainage)</li>
    </ul>
    <p>Actions are calibrated to <strong>Nigerian operational realities</strong> — resource constraints, institutional capacity, and proven interventions.</p>
    </div>
    """, unsafe_allow_html=True)

# ================================================================================
# DATA EXPLORER
# ================================================================================
elif page == "📊 Data Explorer":
    st.markdown('<p class="main-header">Data Explorer</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1: selected_lga = st.multiselect("Filter by LGA", df['kaduna_lga'].unique(), default=[])
    with col2: selected_sector = st.multiselect("Filter by Sector", list(SECTORS.keys()), default=[])
    with col3: selected_quarter = st.multiselect("Filter by Quarter", df['quarter_year'].unique(), default=[])

    filtered = df.copy()
    if selected_lga: filtered = filtered[filtered['kaduna_lga'].isin(selected_lga)]
    if selected_sector:
        sector_lgas = [lga for s in selected_sector for lga in SECTORS[s]]
        filtered = filtered[filtered['kaduna_lga'].isin(sector_lgas)]
    if selected_quarter: filtered = filtered[filtered['quarter_year'].isin(selected_quarter)]

    st.markdown(f"**Showing {len(filtered)} records**")
    st.dataframe(filtered, use_container_width=True)

    if len(filtered) > 0:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Accidents", int(filtered['total_accidents'].sum()))
        c2.metric("Total Killed", int(filtered['num_killed'].sum()))
        c3.metric("Total Injured", int(filtered['num_injured'].sum()))
        c4.metric("Total Vehicles", int(filtered['num_vehicles'].sum()))

    st.markdown("### 📥 Download Data")
    csv_data = filtered.to_csv(index=False).encode('utf-8')
    st.download_button("Download Filtered CSV", csv_data, "kaduna_filtered.csv", "text/csv")

# ================================================================================
# ACCIDENT PREDICTOR WITH RECOMMENDATIONS
# ================================================================================
elif page == "🤖 Accident Predictor":
    st.markdown('<p class="main-header">🤖 Accident Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Input scenario parameters to predict crash outcomes and receive agency actions</p>', unsafe_allow_html=True)

    col_input, col_output = st.columns([1, 1.2])

    with col_input:
        st.markdown("### 📍 Scenario Inputs")
        lga = st.selectbox("Local Government Area", CORE_LGAS)
        quarter = st.selectbox("Quarter", QUARTERS, help="Q1 = Jan-Mar (most fatal), Q4 = Oct-Dec (highest volume)")

        # Get sector for this LGA
        sector_name = "Unknown"
        for sector, lgas in SECTORS.items():
            if lga in lgas:
                sector_name = sector
                break

        st.markdown(f"<small>📍 Sector: <strong>{sector_name}</strong></small>", unsafe_allow_html=True)

        st.markdown("#### 🚗 Vehicle & Factor Inputs")
        vehicles = st.number_input("Number of Vehicles Involved (0-280)", min_value=0, max_value=INPUT_LIMITS['vehicles']['max'], value=50,
                                    help=f"Max in training data: {INPUT_LIMITS['vehicles']['max']}")
        col_a, col_b = st.columns(2)
        with col_a:
            speeding = st.number_input("Speeding Violations (0-120)", min_value=0, max_value=INPUT_LIMITS['speeding']['max'], value=20)
            drunk = st.number_input("Drunk Driving Cases (0-5)", min_value=0, max_value=INPUT_LIMITS['drunk']['max'], value=0)
            weather = st.number_input("Poor Weather Incidents (0-60)", min_value=0, max_value=INPUT_LIMITS['weather']['max'], value=5)
        with col_b:
            road = st.number_input("Bad Road Conditions (0-55)", min_value=0, max_value=INPUT_LIMITS['road']['max'], value=8)
            faulty = st.number_input("Faulty Vehicles (0-120)", min_value=0, max_value=INPUT_LIMITS['faulty']['max'], value=3)
            bad_driving = st.number_input("Bad Driving Cases (0-220)", min_value=0, max_value=INPUT_LIMITS['bad_driving']['max'], value=15)

        predict_btn = st.button("🔮 PREDICT & GENERATE ACTIONS", type="primary")

    with col_output:
        st.markdown("### 📊 Prediction Results")

        if predict_btn:
            is_valid, out_warnings, out_errors = validate_inputs(vehicles, speeding, drunk, weather, road, faulty, bad_driving)

            if not is_valid:
                st.markdown('<div class="error-box">', unsafe_allow_html=True)
                st.error("❌ **Input Validation Failed**")
                for err in out_errors: st.write(f"• {err}")
                st.markdown('</div>', unsafe_allow_html=True)
                st.info("Please adjust your inputs to realistic values.")
            else:
                result = hybrid_predict(models, lga, quarter, vehicles, speeding, drunk, weather, road, faulty, bad_driving, out_warnings)

                severity = result['severity']
                css_class = f"prediction-{severity.lower()}"
                method_badge = "🤖 ML Hybrid" if result['method'] == 'ml_hybrid' else "📋 Rule-Based"
                confidence_color = "🟢" if result['confidence'] >= 0.8 else "🟡" if result['confidence'] >= 0.6 else "🔴"

                # Prediction banner
                st.markdown(f"""
                <div class="{css_class}">
                    <h3>{severity.upper()} SEVERITY PREDICTED</h3>
                    <p><strong>Method:</strong> {method_badge} | <strong>Confidence:</strong> {confidence_color} {result['confidence']:.0%}</p>
                </div>
                """, unsafe_allow_html=True)

                if out_warnings:
                    st.markdown('<div class="warning-box">', unsafe_allow_html=True)
                    st.warning("⚠️ **Input Warnings**")
                    for w in out_warnings: st.write(f"• {w}")
                    st.markdown('</div>', unsafe_allow_html=True)

                if result.get('override_reason'):
                    st.markdown(f"""
                    <div class="override-banner">
                        <strong>⚠️ Rule-Based Override Activated</strong><br>
                        {result['override_reason']}<br>
                        <small>ML would have predicted: {result['ml_prediction']} accidents ({result['ml_severity']})</small>
                    </div>
                    """, unsafe_allow_html=True)

                # Metrics
                col_r1, col_r2, col_r3 = st.columns(3)
                fatality_rate = result['predicted_killed'] / max(result['predicted_accidents'], 1) * 100
                injury_rate = result['predicted_injured'] / max(result['predicted_accidents'], 1) * 100

                col_r1.metric("Predicted Accidents", result['predicted_accidents'])
                col_r2.metric("Estimated Killed", result['predicted_killed'], delta=f"{fatality_rate:.0f}% rate")
                col_r3.metric("Estimated Injured", result['predicted_injured'], delta=f"{injury_rate:.0f}% rate")

                if result['predicted_accidents'] >= ABSOLUTE_MAX_ACCIDENTS:
                    st.info(f"📌 Prediction capped at {ABSOLUTE_MAX_ACCIDENTS} accidents (training data limit).")

                # Generate and store recommendations in session state
                inputs_dict = {
                    'vehicles': vehicles, 'speeding': speeding, 'drunk': drunk,
                    'weather': weather, 'road': road, 'faulty': faulty, 'bad_driving': bad_driving
                }

                recommendations = generate_recommendations(result, inputs_dict, lga, quarter, sector_name)
                st.session_state['last_recommendations'] = recommendations
                st.session_state['last_result'] = result
                st.session_state['last_inputs'] = inputs_dict
                st.session_state['last_lga'] = lga
                st.session_state['last_quarter'] = quarter

                # Quick recommendation preview
                st.markdown("---")
                st.markdown("### 🚨 Immediate Agency Actions Preview")

                casualty_pattern = recommendations['casualty_pattern']
                dominant_factor = recommendations['dominant_factor_name']

                st.markdown(f"""
                <div class="info-box">
                    <h4>Scenario Analysis</h4>
                    <p><strong>Casualty Pattern:</strong> {recommendations['casualty_desc']}</p>
                    <p><strong>Dominant Risk Factor:</strong> {dominant_factor}</p>
                    <p><strong>Seasonal Context:</strong> {recommendations['quarter_context']}</p>
                </div>
                """, unsafe_allow_html=True)

                # Show top 3 critical actions across all agencies
                all_actions = []
                for agency, actions in recommendations['agencies'].items():
                    for priority, action in actions:
                        all_actions.append((priority, AGENCY_INFO[agency]['icon'], AGENCY_INFO[agency]['name'], action))

                all_actions.sort(key=lambda x: {'CRITICAL': 0, 'HIGH': 1, 'MEDIUM': 2, 'LOW': 3}.get(x[0], 4))

                st.markdown("#### Top Priority Actions:")
                for i, (priority, icon, agency_name, action) in enumerate(all_actions[:5]):
                    p_color = "#e74c3c" if priority == "CRITICAL" else "#f39c12" if priority == "HIGH" else "#27ae60"
                    st.markdown(f"<span style='color:{p_color}; font-weight:bold;'>[{priority}]</span> {icon} <strong>{agency_name}:</strong> {action}", unsafe_allow_html=True)

                st.info("📋 **Full agency action cards available on the 'Agency Actions' page**")

                # Download report button
                report_text = generate_recommendation_report(result, recommendations, lga, quarter, inputs_dict)
                st.download_button(
                    "📥 Download Action Report",
                    report_text,
                    f"kaduna_action_report_{lga.replace(' ', '_')}_{quarter}.txt",
                    "text/plain"
                )

        else:
            st.info("👈 Fill in the scenario parameters and click **PREDICT & GENERATE ACTIONS** to see results.")
            st.markdown("""
            <div class="info-box">
            <h4>💡 Tips for Better Predictions</h4>
            <ul>
                <li><strong>Chikun</strong> and <strong>Igabi</strong> have the highest accident rates</li>
                <li><strong>Q1</strong> crashes are more likely to be fatal (Harmattan season)</li>
                <li><strong>Speeding</strong> and <strong>Bad Driving</strong> are the strongest predictors</li>
                <li>Input limits are based on actual training data</li>
            </ul>
            </div>
            """, unsafe_allow_html=True)

# ================================================================================
# AGENCY ACTIONS PAGE E
# ================================================================================
elif page == "📋 Agency Actions":
    st.markdown('<p class="main-header">📋 Agency Action Center</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Role-based recommended actions for road safety stakeholders</p>', unsafe_allow_html=True)

    # Check if there's a prediction to show actions for
    if 'last_recommendations' not in st.session_state:
        st.warning("⚠️ No prediction has been generated yet. Please go to the **Accident Predictor** page first and run a prediction.")

        st.markdown("""
        <div class="info-box">
        <h4>How to Use This Page</h4>
        <p>1. Go to <strong>🤖 Accident Predictor</strong></p>
        <p>2. Input your scenario parameters (LGA, quarter, risk factors)</p>
        <p>3. Click <strong>PREDICT & GENERATE ACTIONS</strong></p>
        <p>4. Return here to view detailed agency-specific recommendations</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        rec = st.session_state['last_recommendations']
        result = st.session_state['last_result']
        lga = st.session_state['last_lga']
        quarter = st.session_state['last_quarter']

        # Summary banner
        st.markdown(f"""
        <div class="prediction-{result['severity'].lower()}">
            <h3>Active Scenario: {lga} | {quarter} | {result['severity'].upper()} SEVERITY</h3>
            <p>Predicted: <strong>{result['predicted_accidents']}</strong> accidents | 
               <strong>{result['predicted_killed']}</strong> killed | 
               <strong>{result['predicted_injured']}</strong> injured</p>
        </div>
        """, unsafe_allow_html=True)

        # Scenario analysis
        st.markdown("### 📊 Scenario Analysis")
        col_a1, col_a2, col_a3 = st.columns(3)
        with col_a1:
            st.markdown(f"""
            <div class="metric-card">
                <h4>Casualty Pattern</h4>
                <p>{rec['casualty_desc']}</p>
            </div>
            """, unsafe_allow_html=True)
        with col_a2:
            st.markdown(f"""
            <div class="metric-card">
                <h4>Dominant Factor</h4>
                <p>{rec['dominant_factor_name']}</p>
            </div>
            """, unsafe_allow_html=True)
        with col_a3:
            st.markdown(f"""
            <div class="metric-card">
                <h4>Seasonal Context</h4>
                <p>{rec['quarter_context']}</p>
            </div>
            """, unsafe_allow_html=True)

        # Agency filter
        st.markdown("---")
        st.markdown("### 🎯 Agency-Specific Actions")

        selected_agencies = st.multiselect(
            "Filter by Agency",
            list(AGENCY_INFO.keys()),
            default=list(AGENCY_INFO.keys()),
            format_func=lambda x: f"{AGENCY_INFO[x]['icon']} {AGENCY_INFO[x]['name']}"
        )

        # Display action cards
        for agency_key in selected_agencies:
            if agency_key in rec['agencies']:
                actions = rec['agencies'][agency_key]
                card_html = render_recommendation_card(agency_key, actions, result['severity'])
                st.markdown(card_html, unsafe_allow_html=True)

        # Download full report
        st.markdown("---")
        inputs_dict = st.session_state['last_inputs']
        report_text = generate_recommendation_report(result, rec, lga, quarter, inputs_dict)

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                "📥 Download Full Action Report (TXT)",
                report_text,
                f"kaduna_action_report_{lga.replace(' ', '_')}_{quarter}.txt",
                "text/plain"
            )

        # Generate PDF-like formatted report
        with col_dl2:
            # Create a simple CSV of actions for spreadsheet import
            action_rows = []
            for agency_key, actions in rec['agencies'].items():
                for priority, action in actions:
                    action_rows.append({
                        'Agency': AGENCY_INFO[agency_key]['name'],
                        'Priority': priority,
                        'Action': action,
                        'LGA': lga,
                        'Quarter': quarter,
                        'Severity': result['severity']
                    })

            if action_rows:
                action_df = pd.DataFrame(action_rows)
                csv = action_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "📊 Download Actions Spreadsheet (CSV)",
                    csv,
                    f"kaduna_actions_{lga.replace(' ', '_')}_{quarter}.csv",
                    "text/csv"
                )

        # Historical context
        st.markdown("---")
        st.markdown("### 📈 Historical Context for This LGA")

        lga_hist = df[df['kaduna_lga'] == lga]
        if len(lga_hist) > 0:
            hist_quarter = lga_hist[lga_hist['quarter_year'].str.contains(quarter)]
            if len(hist_quarter) > 0:
                avg_hist_acc = hist_quarter['total_accidents'].mean()
                avg_hist_killed = hist_quarter['num_killed'].mean()
                avg_hist_injured = hist_quarter['num_injured'].mean()

                col_h1, col_h2, col_h3 = st.columns(3)
                col_h1.metric("Historical Avg Accidents", f"{avg_hist_acc:.1f}", 
                             delta=f"{result['predicted_accidents'] - avg_hist_acc:.1f} vs prediction")
                col_h2.metric("Historical Avg Killed", f"{avg_hist_killed:.1f}",
                             delta=f"{result['predicted_killed'] - avg_hist_killed:.1f} vs prediction")
                col_h3.metric("Historical Avg Injured", f"{avg_hist_injured:.1f}",
                             delta=f"{result['predicted_injured'] - avg_hist_injured:.1f} vs prediction")
            else:
                st.info(f"No historical {quarter} data available for {lga}")
        else:
            st.info(f"No historical data available for {lga}")

# ================================================================================
# RESEARCH ANALYTICS
# ================================================================================
elif page == "📈 Research Analytics":
    st.markdown('<p class="main-header">Research Analytics</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Comprehensive analysis of Kaduna State road traffic crash data (All 23 LGAs)</p>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["📈 Trends", "🎯 LGA Analysis", "📅 Quarterly Patterns", "🔗 Correlations", "📍 Sectors", "🗺️ Choropleth Maps"])

    with tab1:
        st.markdown("### Sector Accident Trends Over Time")
        fig, ax = plt.subplots(figsize=(14, 6))
        for sector in SECTORS.keys():
            sector_df = df[df['sector'] == sector].groupby('quarter_year')['total_accidents'].sum().reset_index()
            if len(sector_df) > 0:
                ax.plot(sector_df['quarter_year'], sector_df['total_accidents'], marker='o', label=sector, linewidth=2)
        ax.set_title('Total Accidents by Sector (Q1 2020 - Q1 2026)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Quarter')
        ax.set_ylabel('Total Accidents')
        ax.legend()
        ax.tick_params(axis='x', rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("### Core 8 LGA Trends")
        fig2, ax2 = plt.subplots(figsize=(14, 6))
        for lga_name in CORE_LGAS:
            lga_df = df[(df['kaduna_lga'] == lga_name) & (df['total_accidents'] > 0)]
            if len(lga_df) > 0:
                ax2.plot(lga_df['quarter_year'], lga_df['total_accidents'], marker='o', label=lga_name, linewidth=2)
        ax2.set_title('Accident Trends: Core 8 LGAs', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Quarter')
        ax2.set_ylabel('Total Accidents')
        ax2.legend(ncol=2, fontsize=8)
        ax2.tick_params(axis='x', rotation=45)
        plt.tight_layout()
        st.pyplot(fig2)

    with tab2:
        st.markdown("### Fatality Rate by LGA")
        lga_fatal = df[df['kaduna_lga'].isin(CORE_LGAS)].groupby('kaduna_lga').agg({'total_accidents': 'sum', 'num_killed': 'sum'}).reset_index()
        lga_fatal['fatality_rate'] = lga_fatal['num_killed'] / lga_fatal['total_accidents'] * 100
        lga_fatal = lga_fatal.sort_values('fatality_rate', ascending=True)

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.RdYlGn_r(np.linspace(0.3, 0.9, len(lga_fatal)))
        ax.barh(lga_fatal['kaduna_lga'], lga_fatal['fatality_rate'], color=colors)
        ax.set_title('Fatality Rate by LGA (Killed per 100 Accidents)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Fatality Rate (%)')
        for i, v in enumerate(lga_fatal['fatality_rate']): 
            ax.text(v + 1, i, f'{v:.1f}%', va='center')
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("### LGA Summary Statistics")
        lga_summary = df[df['kaduna_lga'].isin(CORE_LGAS)].groupby('kaduna_lga').agg({'total_accidents': ['sum', 'mean', 'count'], 'num_killed': 'sum', 'num_injured': 'sum'}).round(1)
        lga_summary.columns = ['Total Accidents', 'Avg/Quarter', 'Quarters', 'Total Killed', 'Total Injured']
        lga_summary['Fatality Rate'] = (lga_summary['Total Killed'] / lga_summary['Total Accidents'] * 100).round(1)
        st.dataframe(lga_summary, use_container_width=True)

    with tab3:
        st.markdown("### Quarterly Patterns")
        col_q1, col_q2 = st.columns(2)
        with col_q1:
            st.markdown("#### Accident Distribution by Quarter")
            df_nonzero = df[df['total_accidents'] > 0].copy()
            df_nonzero['quarter'] = df_nonzero['quarter_year'].str[:2]
            quarter_data = [df_nonzero[df_nonzero['quarter'] == q]['total_accidents'].values for q in QUARTERS]
            fig, ax = plt.subplots(figsize=(8, 5))
            bp = ax.boxplot(quarter_data, patch_artist=True) 
            ax.set_xticklabels(QUARTERS)
            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
            for patch, color in zip(bp['boxes'], colors): 
                patch.set_facecolor(color)
            ax.set_title('Accident Distribution by Quarter')
            ax.set_ylabel('Total Accidents')
            plt.tight_layout()
            st.pyplot(fig)

        with col_q2:
            st.markdown("#### Fatalities per Accident by Quarter")
            quarterly = df.groupby(df['quarter_year'].str[:2]).agg({'total_accidents': 'sum', 'num_killed': 'sum', 'num_injured': 'sum'}).reset_index()
            quarterly['fatality_per_acc'] = quarterly['num_killed'] / quarterly['total_accidents']
            quarterly['injury_per_acc'] = quarterly['num_injured'] / quarterly['total_accidents']

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8))
            ax1.bar(quarterly['quarter_year'], quarterly['fatality_per_acc'], color='#E74C3C')
            ax1.set_title('Fatalities per Accident')
            ax1.set_ylabel('Killed / Accident')
            ax2.bar(quarterly['quarter_year'], quarterly['injury_per_acc'], color='#3498DB')
            ax2.set_title('Injuries per Accident')
            ax2.set_ylabel('Injured / Accident')
            plt.tight_layout()
            st.pyplot(fig)

        st.markdown("""
        <div class="info-box">
        <strong>Key Finding:</strong> Q1 (January-March) has the highest fatality rate per accident, 
        likely due to Harmattan season reducing visibility and road conditions.
        </div>
        """, unsafe_allow_html=True)

    with tab4:
        st.markdown("### Correlation Analysis")
        factor_cols = ['total_accidents', 'num_killed', 'num_injured', 'num_vehicles', 'speeding_spv', 'drunk_and_driving_dad', 'poor_weather', 'bad_road', 'faulty_vehicle', 'bad_driving']
        corr = df[factor_cols].corr()
        fig, ax = plt.subplots(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax, square=True, linewidths=0.5)
        ax.set_title('Correlation: Causal Factors vs Outcomes', fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown("""
        **Key Correlations:**
        - **Number of Vehicles** → Total Accidents (strongest predictor)
        - **Speeding** → Total Accidents & Killed (high risk factor)
        - **Bad Driving** → Total Accidents (behavioral factor)
        """)

    with tab5:
        st.markdown("### Causal Factor Contributions by Sector")
        sector_factors = df.groupby('sector')[['speeding_spv', 'drunk_and_driving_dad', 'poor_weather', 'bad_road', 'faulty_vehicle', 'bad_driving']].sum()
        fig, ax = plt.subplots(figsize=(12, 6))
        sector_factors.plot(kind='bar', stacked=True, ax=ax, colormap='Set2')
        ax.set_title('Causal Factor Contributions by Sector')
        ax.set_ylabel('Total Factor Count')
        ax.tick_params(axis='x', rotation=45)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown("### Sector Summary")
        sector_summary = df.groupby('sector').agg({'total_accidents': 'sum', 'num_killed': 'sum', 'num_injured': 'sum', 'kaduna_lga': 'nunique'}).rename(columns={'kaduna_lga': 'LGAs'})
        sector_summary['Fatality Rate'] = (sector_summary['num_killed'] / sector_summary['total_accidents'] * 100).round(1)
        st.dataframe(sector_summary, use_container_width=True)

    with tab6:
        st.markdown("### 🏘️ LGA-Level Accident Intensity Map")
        if not PLOTLY_AVAILABLE:
            st.markdown("""
            <div class="error-box">
            <h4>⚠️ Plotly Not Installed</h4>
            <p>Choropleth maps require Plotly. Please install it:</p>
            <code>pip install plotly</code>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="info-box">
            <h4>🗺️ About These Maps</h4>
            <p>Interactive choropleth maps using <strong>red color scaling</strong> — darker red indicates higher accident concentration.</p>
            </div>
            """, unsafe_allow_html=True)

            col_m1, col_m2 = st.columns(2)
            with col_m1:
                lga_metric = st.selectbox("Select Metric", ['total_accidents', 'num_killed', 'num_injured', 'num_vehicles'],
                                         format_func=lambda x: x.replace('_', ' ').title())
            with col_m2:
                lga_filter = st.multiselect("Filter LGAs (optional)", df['kaduna_lga'].unique(), default=[], help="Leave empty for all 23 LGAs")

            map_df = df.copy()
            if lga_filter:
                map_df = map_df[map_df['kaduna_lga'].isin(lga_filter)]

            lga_fig = create_lga_choropleth_plotly(map_df, metric=lga_metric, title=f"{lga_metric.replace('_', ' ').title()} by LGA")
            if lga_fig:
                st.plotly_chart(lga_fig, use_container_width=True)

            st.markdown("#### 📊 LGA Statistics Table")
            lga_table = map_df.groupby('kaduna_lga').agg({'total_accidents': 'sum', 'num_killed': 'sum', 'num_injured': 'sum', 'num_vehicles': 'sum'}).reset_index().sort_values('total_accidents', ascending=False)
            lga_table['fatality_rate'] = (lga_table['num_killed'] / lga_table['total_accidents'] * 100).round(1)
            st.dataframe(lga_table, use_container_width=True)

# ================================================================================
# MODEL INFO
# ================================================================================
elif page == "ℹ️ Model Info":
    st.markdown('<p class="main-header">Model Information</p>', unsafe_allow_html=True)

    st.markdown("""
    ### 🧠 Hybrid Architecture

    **Layer 1: Input Validation**
    - Hard limits on all inputs (derived from training data maximums)
    - Warnings when inputs exceed typical ranges

    **Layer 2: Baseline Estimator (Rule-Based)**
    - Uses LGA-specific historical averages
    - Applies quarter-based fatality modifiers
    - Factor severity scoring with domain-knowledge weights
    - Capped at 150 accidents (absolute maximum from training data + buffer)

    **Layer 3: Machine Learning (Random Forest)**
    - Severity Classification: 95.6% accuracy (5-fold CV)
    - Accident Count Regression: MAE 2.8, MAPE 9.2%
    - Killed/Injured Ratio Regression for casualty estimation

    **Layer 4: Decision Fusion**
    - If ML confidence < 61% → Rule-based override
    - If regression uncertainty > 0.5 → Rule-based override
    - If inputs have warnings → Rule-based override
    - If ML predicts >150 accidents → Capped and rule-based override

    **Layer 5: Agency Recommendation Engine**
    - Maps severity + casualty pattern + dominant factor + quarter → agency-specific actions
    - Calibrated to Nigerian operational realities (FRSC, SEMA, Ministry, LGA, Health)
    - Priority levels: CRITICAL → HIGH → MEDIUM → LOW
    """)

    st.markdown("### 📊 Model Performance Metrics")
    col1, col2, col3, col4 = st.columns(4)

    # Severity Accuracy
    col1.metric(
        "Severity Accuracy", 
        f"{ts.get('severity_cv_accuracy', 0):.1%}", 
        f"±{ts.get('severity_cv_std', 0):.1%} CV"
    )

    # Accident MAE (main value) with MAPE as context
    col2.metric(
        "Accident MAE", 
        f"{ts.get('accident_mae', 0):.1f}", 
        f"{ts.get('accident_mape', 0):.1f}% MAPE"
    )

    # NEW: R² Score
    col3.metric(
        "R² Score", 
        f"{ts.get('accident_r2', 0):.3f}", 
        f"±{ts.get('accident_r2_std', 0):.3f} CV"
    )

    # Dataset info
    col4.metric(
        "Dataset Size", 
        f"{ts.get('dataset_size', 0)} rows", 
        f"{len(CORE_LGAS)} LGAs × 25 quarters"
    )

    st.markdown("### 🔍 Feature Importance")
    fi = kb.get('feature_importance', {})
    if fi:
        fi_df = pd.DataFrame({'Feature': list(fi.keys()), 'Importance': list(fi.values())})
        fi_df = fi_df.sort_values('Importance', ascending=False)
        st.dataframe(fi_df, use_container_width=True)

    st.markdown("### 🛡️ Input Validation Limits")
    limits_df = pd.DataFrame([{'Input': v['label'], 'Min': v['min'], 'Max (Hard)': v['max'], 'Typical Max': v['max_realistic'], 'Source': 'Training Data'} for v in INPUT_LIMITS.values()])
    st.dataframe(limits_df, use_container_width=True)

    st.markdown("""
    ### ⚠️ Limitations & Assumptions

    1. **Data Scarcity:** 13 of 23 LGAs have zero recorded accidents
    2. **Temporal Resolution:** Quarterly aggregation masks within-quarter patterns
    3. **No External Data:** Weather, economic, or population data not integrated
    4. **Static Model:** Does not auto-update with new data
    5. **Correlation vs Causation:** Factor counts correlate with accidents but may not be causal
    6. **Map Boundaries:** Official LGA boundary data from open-source GeoJSON
    """)

st.sidebar.markdown("---")
st.sidebar.markdown("<small>Author: Mahmud Fareedah Lawal <br> Supervisor: Dr Ayodeji S. Makinde <br> Built as a Final Year Project | Kaduna State Traffic Crash DSS (Decision Support System)</small>", unsafe_allow_html=True)