# ================================================================================
# KADUNA STATE ROAD TRAFFIC CRASH DSS - WITH FILE-BASED CHOROPLETH MAPS
# ================================================================================
# Description: This script serves as the entire frontend and backend coordination
# layer for an interactive, hybrid machine learning Decision Support System (DSS).
# It uses Streamlit to serve a user interface analyzing road accidents in Kaduna State.
# ================================================================================

# Import the standard JSON library to handle parsing and manipulating GeoJSON spatial boundary records.
import json
# Import the OS module to execute file system operations and construct multi-platform paths safely.
import os
# Import warnings to cleanly filter out annoying, non-breaking package runtime deprecation alerts.
import warnings
# Import joblib to un-serialize and load the trained Random Forest and LabelEncoder binary models (.pkl).
import joblib
# Import matplotlib's pyplot framework for drawing local static data visualization figures.
import matplotlib.pyplot as plt
# Import numpy to perform mathematical computations and process multi-dimensional data arrays.
import numpy as np
# Import pandas to structure raw historical dataset rows inside powerful DataFrame table structures.
import pandas as pd
# Import seaborn as a wrapper over matplotlib to quickly draw clean statistical correlation heatmaps.
import seaborn as sns
# Import streamlit as the main framework for spinning up the browser-based interactive dashboard app.
import streamlit as st

# Invoke the filterwarnings command to explicitly ignore annoying warnings from underlying libraries.
warnings.filterwarnings('ignore')

# Define the base directory so all file paths work correctly on Streamlit Cloud and local machines.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Initiate a try-except defensive programming block to gracefully check for Plotly installation.
try:
    # Attempt to load Plotly Express for rapid, high-level interactive mapping features.
    import plotly.express as px
    # Attempt to load Plotly Graph Objects for advanced, atomic control over chart layer details.
    import plotly.graph_objects as go
    # If both imports pass perfectly, flip the global availability tracker boolean flag to True.
    PLOTLY_AVAILABLE = True
except ImportError:
    # If the environment lacks Plotly libraries, trap the error so the entire application doesn't crash.
    PLOTLY_AVAILABLE = False

# Establish global page-level configurations for the Streamlit web application layout.
st.set_page_config(
    page_title="Kaduna Traffic Crash DSS",  # Set the text that displays on the browser's tab title.
    page_icon="🚗",                         # Display an automobile emoji inside the browser tab layout.
    layout="wide",                         # Expand the UI container width to use all horizontal screen real estate.
    initial_sidebar_state="expanded"       # Keep the left navigation panel open when a user first lands on the app.
)

# Inject raw custom CSS styling rules into the application body to completely transform the app's look.
st.markdown("""
<style>
/* Import a premium, romantic calligraphic script cursive font family from Google's font repository API */
@import url('https://fonts.googleapis.com/css2?family=Great+Vibes&display=swap');

/* Apply a deep, dark purple, dramatic color gradient across the entire application viewport background */
.stApp {
    background: linear-gradient(to right, #1a0630, #2d0a31, #1a0630) !important;
    background-attachment: fixed !important;
}
/* Header bar kept visible so sidebar toggle arrow remains accessible */
/* Force the primary layout containers to be completely transparent to reveal the gradient underneath */
section.main > div {background: transparent !important;}

/* Style the sidebar container with a rich, dark obsidian-to-midnight-berry linear color drop */
section[data-testid="stSidebar"] {
    background: linear-gradient(to bottom, #0a0a0a, #1a0630, #2d0a31) !important;
}
/* Ensure the inner sidebar division blocks inherit transparency properly without clipping */
section[data-testid="stSidebar"] > div {background: transparent !important;}
/* Target text tags inside the sidebar to display high-contrast, off-white text with clean shadow depth */
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #e0e0e0 !important;
    text-shadow: 1px 1px 2px rgba(0,0,0,0.8) !important;
}
/* Give the radio button option layout an ultra-modern, semi-translucent backplate with rounded corners */
section[data-testid="stSidebar"] .stRadio > div {
    background: rgba(255,255,255,0.05) !important;
    border-radius: 8px !important;
    padding: 5px !important;
}

/* Enforce a classic, high-end editorial Serif typographic identity across all system font classes */
html, body, [class*="css"] {
    font-family: 'Cambria', 'Georgia', 'Times New Roman', serif !important;
}

/* Style the application's primary title with the cursive font, a soft pink hue, and elegant neon text glow */
.main-header {
    font-family: 'Great Vibes', cursive !important;
    font-size: 3.5rem !important;
    color: #d4a5a5 !important;
    text-align: center !important;
    margin-bottom: 0.5rem !important;
    text-shadow: 2px 2px 5px rgba(0,0,0,0.5), 0 0 15px rgba(212,165,165,0.4) !important;
    line-height: 1.2 !important;
}

/* Style the descriptive sub-headers with an muted lavender shade and clean contrast rules */
.sub-header {
    font-family: 'Cambria', 'Georgia', serif !important;
    font-size: 1.2rem !important;
    color: #c0b0c0 !important;
    text-align: center !important;
    margin-bottom: 1.5rem !important;
    text-shadow: 1px 1px 2px rgba(0,0,0,0.7) !important;
}

/* Design a gorgeous dashboard metric card tile with glassmorphism blending, borders, and shadowing */
.metric-card {
    background: rgba(20, 10, 30, 0.85) !important;
    border-radius: 15px !important;
    padding: 1.2rem !important;
    text-align: center !important;
    box-shadow: 0 4px 15px rgba(0,0,0,0.4) !important;
    border: 1px solid rgba(180, 140, 180, 0.2) !important;
    color: #e0e0e0 !important;
}
/* Ensure card titles adopt the signature soft pink brand color scheme nicely */
.metric-card h4 {
    color: #d4a5a5 !important;
    margin-bottom: 0.5rem !important;
}

/* Create a striking info card component styled with a solid deep-purple accent strip along its left border */
.info-box {
    background: rgba(20, 10, 40, 0.9) !important;
    border-radius: 12px !important;
    padding: 1.5rem !important;
    border-left: 5px solid #6b4c9a !important;
    color: #e0e0e0 !important;
    box-shadow: 0 4px 15px rgba(0,0,0,0.3) !important;
}
/* Format headers within the informational box component to look structured and balanced */
.info-box h4 {
    color: #d4a5a5 !important;
    margin-top: 0 !important;
}

/* Style a warning alert container with an amber/orange left accent border for caution states */
.warning-box {
    background: rgba(40, 30, 10, 0.9) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
    border-left: 5px solid #f39c12 !important;
    color: #f0e0c0 !important;
}

/* Style critical error response cards with a dark blood-red backplate and clear crimson border strip */
.error-box {
    background: rgba(40, 10, 10, 0.9) !important;
    border-radius: 12px !important;
    padding: 1rem !important;
    border-left: 5px solid #e74c3c !important;
    color: #f0d0d0 !important;
}

/* Render a soothing emerald-green backdrop for safe, low-level accident prediction scenarios */
.prediction-mild {
    background: linear-gradient(135deg, rgba(39, 174, 96, 0.8), rgba(46, 204, 113, 0.6)) !important;
    border-left: 5px solid #27ae60 !important;
    border-radius: 15px !important;
    padding: 1.5rem !important;
    color: white !important;
    box-shadow: 0 4px 20px rgba(39, 174, 96, 0.3) !important;
}

/* Render an amber orange gradient backdrop for moderate accident prediction output flags */
.prediction-moderate {
    background: linear-gradient(135deg, rgba(243, 156, 18, 0.8), rgba(230, 126, 34, 0.6)) !important;
    border-left: 5px solid #f39c12 !important;
    border-radius: 15px !important;
    padding: 1.5rem !important;
    color: white !important;
    box-shadow: 0 4px 20px rgba(243, 156, 18, 0.3) !important;
}

/* Render a crimson red gradient alert frame with active looping animation behaviors for dangerous predictions */
.prediction-severe {
    background: linear-gradient(135deg, rgba(231, 76, 60, 0.8), rgba(192, 57, 43, 0.6)) !important;
    border-left: 5px solid #e74c3c !important;
    border-radius: 15px !important;
    padding: 1.5rem !important;
    color: white !important;
    box-shadow: 0 4px 20px rgba(231, 76, 60, 0.3) !important;
    animation: pulse 2s infinite !important; /* Assign a continuous infinite pulsating loop effect */
}

/* Map out the keyframes for the pulsing animation to subtly scale the element and shift its shadow glow */
@keyframes pulse {
    0% {transform: scale(1); box-shadow: 0 4px 20px rgba(231, 76, 60, 0.3);}
    50% {transform: scale(1.01); box-shadow: 0 6px 25px rgba(231, 76, 60, 0.5);}
    100% {transform: scale(1); box-shadow: 0 4px 20px rgba(231, 76, 60, 0.3);}
}

/* Style the architectural engine warning banner that triggers during algorithmic fallback events */
.override-banner {
    background: rgba(50, 40, 10, 0.9) !important;
    border: 2px solid #ff9800 !important;
    border-radius: 10px !important;
    padding: 1rem !important;
    color: #ffe0b0 !important;
    margin: 0.5rem 0 !important;
}

/* Override the native design parameters of standard interaction buttons to follow our dark berry palette */
.stButton > button {
    background: linear-gradient(to right, #6b2d5c, #4a1a4a) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Cambria', serif !important;
    font-weight: bold !important;
    padding: 0.75rem 2rem !important;
    transition: all 0.3s ease !important; /* Smooth out hover animation speed */
}
/* Animate state shifts when a user places their mouse pointer cursor over action buttons */
.stButton > button:hover {
    background: linear-gradient(to right, #8b3d7c, #6b2d6b) !important;
    box-shadow: 0 0 20px rgba(180, 100, 180, 0.5) !important;
    transform: translateY(-2px) !important; /* Slightly raise button up */
}

/* Recolor the entry fields for numbers and selection pull-downs to maintain look consistency */
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] > div > div {
    background: rgba(30, 15, 45, 0.8) !important;
    color: #e0e0e0 !important;
    border: 1px solid rgba(180, 140, 180, 0.3) !important;
    border-radius: 8px !important;
}
/* Format operational input labels to appear clear, legible, and structurally bold */
[data-testid="stNumberInput"] label,
[data-testid="stSelectbox"] label {
    color: #d4a5a5 !important;
    font-weight: 600 !important;
}

/* Target native data tables to fit inside a matching container layout */
[data-testid="stDataFrame"] {
    background: rgba(20, 10, 30, 0.9) !important;
    border-radius: 10px !important;
}
/* Style column headers inside active data exploration tables with a royal purple tone */
[data-testid="stDataFrame"] th {
    background: rgba(60, 30, 80, 0.9) !important;
    color: #d4a5a5 !important;
}
/* Enforce light-colored value printing inside structural data rows */
[data-testid="stDataFrame"] td {
    color: #e0e0e0 !important;
}

/* Enforce the signature soft pink palette directly over core numeric KPI block text highlights */
[data-testid="stMetricValue"] {
    color: #d4a5a5 !important;
    font-weight: bold !important;
}
/* Re-style descriptive label flags positioning around major system metric displays */
[data-testid="stMetricLabel"] {
    color: #a090a0 !important;
}

/* Custom layout specifications for collapsible UI header sections */
.streamlit-expanderHeader {
    background: rgba(30, 15, 45, 0.8) !important;
    color: #d4a5a5 !important;
    border-radius: 8px !important;
    border: 1px solid rgba(180, 140, 180, 0.2) !important;
}
/* Handle inner background formatting for open expander frames safely */
.streamlit-expanderContent {
    background: rgba(20, 10, 30, 0.7) !important;
    color: #e0e0e0 !important;
    border-radius: 0 0 8px 8px !important;
}

/* Recolor the tab navigator bar component row background profile details */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(20, 10, 30, 0.5) !important;
    border-radius: 10px 10px 0 0 !important;
}
/* Apply an off-white lavender tone to non-selected individual research tabs */
.stTabs [data-baseweb="tab"] {
    color: #c0b0c0 !important;
}
/* Draw a sharp highlight line under the currently active research panel tab */
.stTabs [aria-selected="true"] {
    color: #d4a5a5 !important;
    border-bottom: 2px solid #d4a5a5 !important;
}

/* Apply professional design rules targeting native data export file download buttons */
.stDownloadButton > button {
    background: rgba(60, 30, 80, 0.8) !important;
    color: #d4a5a5 !important;
    border: 1px solid rgba(180, 140, 180, 0.3) !important;
    border-radius: 8px !important;
}
/* Add high-end interactive visual responses to download buttons on hover states */
.stDownloadButton > button:hover {
    background: rgba(80, 40, 100, 0.9) !important;
    box-shadow: 0 0 15px rgba(180, 100, 180, 0.3) !important;
}

/* Completely strip out default, generic native Streamlit navigation menu bars and footer watermarks */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
/* /* header kept visible so sidebar toggle arrow remains accessible */ -- REMOVED to keep sidebar toggle visible */
</style>
""", unsafe_allow_html=True) # Instruct Streamlit that this raw HTML string script injection is safe to execute.

# Declare a Python list tracking the core 8 Local Government Areas that possess enough model training records.
CORE_LGAS = ['Chikun', 'Igabi', 'Zaria', 'Kaduna North', 'Lere', 'Kagarko', 'Birnin Gwari', 'Makarfi']
# Declare a tracking array representing the sequential fiscal quarters in a calendar year.
QUARTERS = ['Q1', 'Q2', 'Q3', 'Q4']
# Build a lookup dictionary dividing the geographic region into administrative research sectors.
SECTORS = {
    'Kaduna North Sector': ['Zaria', 'Makarfi', 'Kudan', 'Ikara', 'Kubau', 'Soba', 'Sabon Gari'],
    'Kaduna Southern Sector': ['Zangon Kataf', "Jema'a", 'Kaura', 'Kauru', 'Jaba', 'Sanga', 'Kachia', 'Kagarko'],
    'Kaduna Western Sector': ['Birnin Gwari', 'Giwa', 'Igabi'],
    'Kaduna Eastern Sector': ['Kaduna North', 'Kaduna South', 'Chikun', 'Kajuru', 'Lere']
}

# Construct an operational boundaries mapping schema to dictate strict input validation constraints.
INPUT_LIMITS = {
    'vehicles': {'min': 0, 'max': 280, 'max_realistic': 120, 'label': 'Number of Vehicles'},
    'speeding': {'min': 0, 'max': 120, 'max_realistic': 60, 'label': 'Speeding Violations'},
    'drunk': {'min': 0, 'max': 5, 'max_realistic': 2, 'label': 'Drunk Driving Cases'},
    'weather': {'min': 0, 'max': 60, 'max_realistic': 20, 'label': 'Poor Weather Incidents'},
    'road': {'min': 0, 'max': 55, 'max_realistic': 20, 'label': 'Bad Road Conditions'},
    'faulty': {'min': 0, 'max': 120, 'max_realistic': 20, 'label': 'Faulty Vehicles'},
    'bad_driving': {'min': 0, 'max': 220, 'max_realistic': 40, 'label': 'Bad Driving Cases'}
}

# Define systemic maximum ceiling guards to protect programmatic mathematical operations from anomalies.
MAX_REALISTIC_ACCIDENTS = 120 # Upper outlier threshold for a typical heavy accident quarter count.
ABSOLUTE_MAX_ACCIDENTS = 150 # Absolute physical system constraint limit on accident values.
MAX_KILLED = 250             # The absolute maximum fatality calculation restriction value.
MAX_INJURED = 600            # The absolute maximum injury counting ceiling constraint value.

# Decorate the GeoJSON data load function to cache loaded data rows in RAM to minimize disk operations.
@st.cache_data
def load_nigeria_lga_geojson():
    """Load Nigeria LGA GeoJSON from local file paths."""
    # Build a fallback array list hosting every probable relative or absolute folder location path.
    possible_paths = [
        os.path.join(BASE_DIR, 'nigeria-lga.geojson'),
        os.path.join(BASE_DIR, 'nigeria-lga.geojson.txt'),
        os.path.join(BASE_DIR, 'data', 'nigeria-lga.geojson'),
        os.path.join(BASE_DIR, 'data', 'nigeria-lga.geojson.txt'),
        os.path.join(BASE_DIR, 'geojson', 'nigeria-lga.geojson'),
        os.path.join(BASE_DIR, 'geojson', 'nigeria-lga.geojson.txt'),
    ]

    # Iterate loop checks across each candidate file track path mapping entry.
    for path in possible_paths:
        # Evaluate if the specific location layout target file exists on the hardware platform storage.
        if os.path.exists(path):
            try:
                # Open up the discovered local file record under safe UTF-8 character text encoding rules.
                with open(path, 'r', encoding='utf-8') as f:
                    # Deserialize the text stream contents into structured Python dictionary data objects.
                    data = json.load(f)

                # Initialize an empty list block to store geographic coordinates specifically for Kaduna.
                kaduna_features = []
                # Loop through each individual regional area boundary feature array shape inside the map file.
                for feature in data.get('features', []):
                    # Extract the accompanying attribute descriptors mapping for this map outline shape.
                    props = feature.get('properties', {})
                    # Read out the target State level name value and sanitize it to a string type.
                    state_name = str(props.get('NAME_1', ''))
                    # Read out the target Local Government name value and sanitize it to a string type.
                    lga_name = str(props.get('NAME_2', ''))

                    # Verify if the substring token phrase 'Kaduna' exists within the regional parent state property.
                    if 'Kaduna' in state_name:
                        # Append a direct shortcut field key for mapping lookups directly inside Plotly.
                        feature['properties']['LGA'] = lga_name
                        # Append this valid spatial outline node profile entry into our clean tracking array.
                        kaduna_features.append(feature)

                # Confirm that we successfully filtered out valid geo-polygon maps for Kaduna State.
                if kaduna_features:
                    # Render a green notification bubble on screen confirming success to your dashboard viewers.
                    st.success(f"✅ Loaded {len(kaduna_features)} Kaduna LGAs from {path}")
                    # Return a proper structural GeoJSON FeatureCollection object back to the caller function.
                    return {
                        "type": "FeatureCollection",
                        "features": kaduna_features
                    }
                else:
                    # Throw a warning flag if the document parsed fine but failed property identification matches.
                    st.warning(f"⚠️ Found file at {path} but no Kaduna LGAs matched. Check property names.")
                    return None
            except Exception as e:
                # Catch syntax errors or corrupted formatting glitches, then continue tracking alternative path avenues.
                st.warning(f"⚠️ Error loading {path}: {e}")
                continue
    return None # Return None if no suitable geospatial vector boundary coordinate map file can be read.


def get_kaduna_lga_geojson():
    """Get Kaduna LGA GeoJSON or stop execution with clear instructions."""
    # Trigger the underlying search discovery and filtering loading process.
    file_geojson = load_nigeria_lga_geojson()
    # Confirm if a map feature dataset collection was extracted successfully.
    if file_geojson is not None and len(file_geojson.get('features', [])) > 0:
        return file_geojson # Return the filtered data.

    # If parsing completely falls apart, halt execution and guide the user on downloading the missing asset.
    st.error("""
    ❌ **GeoJSON file not found!**

    Please download the Nigeria LGA GeoJSON file and place it in the same folder as Dashboard.py:

    **Download:** https://raw.githubusercontent.com/qedsoftware/geojson_data/main/nigeria-lga.geojson

    **Steps:**
    1. Right-click the link → "Save link as..."
    2. Save as `nigeria-lga.geojson` (or `nigeria-lga.geojson.txt`) in the same folder as `Dashboard.py`
    3. Restart the Streamlit app
    """)
    # Enforce a hard application stop script processing freeze to eliminate unhandled downstream rendering faults.
    st.stop()


# Decorate to handle the persistence of complex heavy predictive AI model architecture binaries inside memory.
@st.cache_resource
def load_all_models():
    """Cache and load ML models safely."""
    # Initialize a clean dictionary schema block container to organize the individual component model links.
    models_dict = {}
    try:
        # Load the Random Forest classification model designed to calculate the severity index levels.
        models_dict['severity_model'] = joblib.load(os.path.join(BASE_DIR, 'models', 'severity_model.pkl'))
        # Load the Random Forest regression model trained to map historical trends and count totals.
        models_dict['accident_model'] = joblib.load(os.path.join(BASE_DIR, 'models', 'accident_model.pkl'))
        # Load the regression estimator tasked with parsing and predicting expected casualty numbers.
        models_dict['kill_model'] = joblib.load(os.path.join(BASE_DIR, 'models', 'kill_model.pkl'))
        # Load the regression engine configured to compute predictable injury total numbers.
        models_dict['inj_model'] = joblib.load(os.path.join(BASE_DIR, 'models', 'inj_model.pkl'))
        # Un-serialize the historical text label-encoder object that maps raw LGA text names to numbers.
        models_dict['le_lga'] = joblib.load(os.path.join(BASE_DIR, 'models', 'le_lga.pkl'))
        # Un-serialize the seasonal text label-encoder object converting text quarter codes to numeric keys.
        models_dict['le_quarter'] = joblib.load(os.path.join(BASE_DIR, 'models', 'le_quarter.pkl'))
        # Extract the structured domain logic system weights file containing historical statistical constants.
        models_dict['knowledge_base'] = joblib.load(os.path.join(BASE_DIR, 'models', 'knowledge_base.pkl'))
        # Fetch the model evaluation and training metrics report file.
        models_dict['training_summary'] = joblib.load(os.path.join(BASE_DIR, 'models', 'training_summary.pkl'))
        return models_dict # Pass back the fully structured operational models dictionary block.
    except FileNotFoundError as e:
        # Show a failure screen alert instructing the developer to execute model generation steps first.
        st.error(f"❌ Model file not found: {e}\n\nPlease run 'python train_models.py' first.")
        st.stop() # Freeze operational steps.


# Cache the analytical historical records table directly in RAM memory storage.
@st.cache_data
def load_data():
    """Load and process clean accident history data."""
    # Command Pandas to read the local cleansed source CSV records sheet into a working DataFrame matrix.
    dataframe = pd.read_csv(os.path.join(BASE_DIR, 'kaduna_accidents_cleaned.csv'))
    # Spin up an auxiliary lookup mapping container to connect separate LGAs to their broader research sectors.
    lga_to_sector = {}
    # Unpack the key structural pairs matching macro region names to arrays of matching inner towns.
    for sector, lgas in SECTORS.items():
        for lga in lgas:
            # Bind the macro category token term directly over individual unique local spatial labels.
            lga_to_sector[lga] = sector
    # Map out and construct a new analytical structural table column tracking sector zones directly.
    dataframe['sector'] = dataframe['kaduna_lga'].map(lga_to_sector)
    return dataframe # Return the fully updated historical records engine matrix back to the app.


def validate_inputs(vehicles, speeding, drunk, weather, road, faulty, bad_driving):
    """Validate numerical user input parameters against safe operational margins."""
    # Instantiate list blocks to record anomalies caught across our operational margins.
    validation_errors = []     # Catches hard physical errors that invalidate mathematical execution entirely.
    validation_warnings = []   # Captures statistically improbable numbers that differ from normal distributions.

    # Store incoming variable objects into an internal lookup schema block.
    inputs = {
        'vehicles': vehicles, 'speeding': speeding, 'drunk': drunk,
        'weather': weather, 'road': road, 'faulty': faulty, 'bad_driving': bad_driving
    }
    # Loop tracking evaluations step by step across every incoming configuration input factor variable.
    for key, value in inputs.items():
        # Retrieve the strict numerical ceiling threshold rules predefined for this specific input variable.
        limits = INPUT_LIMITS[key]
        # Evaluate if the user's manual number input violates physical data distribution thresholds.
        if value > limits['max']:
            validation_errors.append(f"{limits['label']}: {value} exceeds maximum ({limits['max']}).")
        # Evaluate if the configured parameter settings surpass normal distribution curves.
        elif value > limits['max_realistic']:
            validation_warnings.append(f"{limits['label']}: {value} is unusually high (typical: 0-{limits['max_realistic']}).")

    # Calculate an analytical composite safety danger metric score by applying domain-expert weights.
    factor_score = (speeding * 2.5 + drunk * 3.0 + weather * 1.0 + road * 1.5 + faulty * 1.0 + bad_driving * 2.0)
    # Check if the cumulative danger score crosses highly unstable math distribution margins.
    if factor_score > 500:
        validation_errors.append(f"Combined factor score ({factor_score:.0f}) is extremely high.")
    elif factor_score > 200:
        validation_warnings.append(f"Combined factor score ({factor_score:.0f}) is very high.")

    # Return a status boolean tracking if the inputs are safe, alongside historical warning and error logs.
    return len(validation_errors) == 0, validation_warnings, validation_errors


def rule_based_predict(models_loaded, lga, quarter, vehicles, speeding, drunk, weather, road, faulty, bad_driving):
    """Fallback programmatic system logic engine when ML accuracy is vulnerable."""
    # Pull out the pre-calculated historical metrics dictionary summary array file contents.
    kb_data = models_loaded['knowledge_base']

    # Retrieve specific historical behavior baseline constants for the selected local area.
    baseline = kb_data.get('lga_baselines', {}).get(lga, {
        # Provide fallback values if a targeted region does not map out perfectly.
        'avg_accidents': 15.0,
        'std_accidents': 10.0,
        'avg_killed': 10.0,
        'avg_injured': 50.0,
        'avg_vehicles': 30.0,
        'kill_ratio': 0.8,
        'inj_ratio': 4.0,
        'fatality_rate': 75.0
    })

    # Read out specific regional historical operational parameters.
    avg_vehicles = baseline.get('avg_vehicles', 30.0)
    avg_accidents = baseline.get('avg_accidents', 15.0)
    kill_ratio = baseline.get('kill_ratio', 0.8)
    inj_ratio = baseline.get('inj_ratio', 4.0)

    # Re-map incoming manual parameters into explicit feature token reference handles.
    factors = {
        'speeding_spv': speeding, 'drunk_and_driving_dad': drunk,
        'poor_weather': weather, 'bad_road': road,
        'faulty_vehicle': faulty, 'bad_driving': bad_driving
    }

    # Fetch expert domain weight adjustments to gauge factor significance mathematically.
    fw = kb_data.get('factor_weights', {
        'speeding_spv': 2.5, 'drunk_and_driving_dad': 3.0,
        'poor_weather': 1.0, 'bad_road': 1.5,
        'faulty_vehicle': 1.0, 'bad_driving': 2.0
    })

    # Compute a cumulative environmental hazard score by multiplying each factor by its expert weight.
    total_factor_score = sum(factors[k] * fw.get(k, 1.0) for k in factors)
    # Calculate a custom programmatic modifier multiplier scalar using the total hazard score.
    factor_modifier = 1 + (total_factor_score / 100)
    # Compute an exposure scaling adjustment value based on incoming vehicle volume.
    vehicle_mod = 1 + (vehicles / avg_vehicles) if avg_vehicles > 0 else 1
    # Extract seasonal quarter adjustments to integrate historical weather trends.
    q_mod = kb_data.get('quarter_mods', {}).get(quarter, {'acc_mod': 1.0, 'kill_mod': 1.0, 'inj_mod': 1.0})

    # Combine baseline rates, hazard multipliers, and seasonal trends to predict accident volume.
    predicted_acc = avg_accidents * factor_modifier * vehicle_mod * q_mod.get('acc_mod', 1.0)
    # Constrain the output within absolute historical minimums and maximum limits.
    predicted_acc = min(ABSOLUTE_MAX_ACCIDENTS, max(1, round(predicted_acc)))

    # Assign a localized severity category based on the final computed accident range.
    severity_label = 'Mild' if predicted_acc <= 10 else 'Moderate' if predicted_acc <= 25 else 'Severe'
    # Extrapolate expected fatalities using historical baseline death ratios and seasonal modifiers.
    predicted_killed = min(MAX_KILLED, max(0, round(predicted_acc * kill_ratio * q_mod.get('kill_mod', 1.0))))
    # Extrapolate expected injuries using historical baseline injury ratios and seasonal modifiers.
    predicted_injured = min(MAX_INJURED, max(0, round(predicted_acc * inj_ratio * q_mod.get('inj_mod', 1.0))))

    # Return a structured analysis schema tracking fallback mathematical results.
    return {
        'predicted_accidents': int(predicted_acc),
        'predicted_killed': int(predicted_killed),
        'predicted_injured': int(predicted_injured),
        'severity': severity_label,
        'method': 'rule_based',   # Explicitly log that the prediction source was the fallback system.
        'confidence': 0.55,       # Assign a standard conservative confidence rating for rule-based models.
        'ml_confidence': 0.0,     # Mark ML confidence as zero since the machine learning layer was bypassed.
        'factor_score': round(total_factor_score, 1)
    }


def hybrid_predict(models_loaded, lga, quarter, vehicles, speeding, drunk, weather, road, faulty, bad_driving, input_warnings=None):
    """Blends ML calculations with business logic safety railings."""
    # Unpack pre-trained analytical models, mapping transformers, and historical baseline rules.
    kb_data = models_loaded['knowledge_base']
    le_lga = models_loaded['le_lga']
    le_quarter = models_loaded['le_quarter']

    # Safeguard operational steps by verifying that the selected region exists within the training records scope.
    if lga not in CORE_LGAS:
        return {'error': f'LGA {lga} not in training data. Available: {CORE_LGAS}'}

    # Transform text-based regional values into model-ready numeric values using the LabelEncoder asset.
    lga_enc = le_lga.transform([lga])[0]
    # Transform text-based quarter timelines into model-ready numeric values using the LabelEncoder asset.
    q_enc = le_quarter.transform([quarter])[0]
    # Structure all formatted configuration metrics into a unified, two-dimensional Numpy input matrix.
    features = np.array([[lga_enc, q_enc, speeding, drunk, weather, road, faulty, bad_driving, vehicles]])

    # Pass the feature vector to the Random Forest Regressor to predict accident counts.
    ml_accidents = models_loaded['accident_model'].predict(features)[0]
    # Pass the feature vector to the Random Forest Classifier to predict the severity level.
    ml_severity = models_loaded['severity_model'].predict(features)[0]
    # Extract the full array of prediction probability distributions across all classification output labels.
    ml_severity_proba = models_loaded['severity_model'].predict_proba(features)[0]
    # Isolate the highest score from the probability array to measure prediction confidence.
    ml_confidence = float(np.max(ml_severity_proba))

    # Query every tree estimator inside the Random Forest model to check prediction variance.
    trees = np.array([tree.predict(features)[0] for tree in models_loaded['accident_model'].estimators_])
    # Compute the statistical standard deviation across all trees to measure model uncertainty.
    regression_uncertainty = float(np.std(trees)) / (ml_accidents + 1)

    # Pre-calculate deterministic fallback predictions in case the machine learning models hit uncertainty thresholds.
    rule_result = rule_based_predict(models_loaded, lga, quarter, vehicles, speeding, drunk, weather, road, faulty, bad_driving)

    # Initialize defensive tracking indicators to manage rule-based safety overrides.
    use_rule_based = False
    override_reason = ""

    # Override Rule 1: Trigger fallback if classification confidence falls below the 61% safety threshold.
    if ml_confidence < 0.61:
        use_rule_based = True
        override_reason = f"ML confidence too low ({ml_confidence:.2f} < 0.61)"
    # Override Rule 2: Trigger fallback if tree prediction variance indicates high model uncertainty.
    elif regression_uncertainty > 0.5:
        use_rule_based = True
        override_reason = f"High prediction uncertainty ({regression_uncertainty:.2f})"
    # Override Rule 3: Trigger fallback if the regressor generates values outside realistic historical limits.
    elif ml_accidents < 1 or ml_accidents > MAX_REALISTIC_ACCIDENTS * 1.5:
        use_rule_based = True
        override_reason = f"ML predicted unrealistic value ({ml_accidents:.1f})"
    # Override Rule 4: Trigger fallback if input variables suggest an out-of-distribution anomaly.
    elif input_warnings and len(input_warnings) > 0:
        use_rule_based = True
        override_reason = f"Input values outside training distribution ({len(input_warnings)} warnings)"

    # If an override rule triggers, bypass the ML results and serve the rule-based metrics instead.
    if use_rule_based:
        result = rule_result.copy() # Duplicate the computed fallback results matrix safely.
        result['override_reason'] = override_reason # Log the exact systemic reason for the override.
        result['ml_prediction'] = round(float(ml_accidents), 1) # Retain the original bypassed ML accident count.
        result['ml_severity'] = str(ml_severity) # Retain the original bypassed ML severity label classification.
        return result

    # If the ML outputs are valid, constrain values within historical training parameters.
    final_accidents = min(ABSOLUTE_MAX_ACCIDENTS, max(1, round(ml_accidents)))
    # Map the numerical accident range out to an explicit systemic severity descriptor class.
    severity_label = 'Mild' if final_accidents <= 10 else 'Moderate' if final_accidents <= 25 else 'Severe'

    # Compute casualty and injury ratio multiplier factors using the respective regression models.
    kill_ratio = models_loaded['kill_model'].predict(features)[0]
    inj_ratio = models_loaded['inj_model'].predict(features)[0]

    # Retrieve seasonal multipliers and regional parameters to balance raw ML predictions.
    q_mod = kb_data.get('quarter_mods', {}).get(quarter, {'kill_mod': 1.0, 'inj_mod': 1.0})
    baseline = kb_data.get('lga_baselines', {}).get(lga, {'kill_ratio': 0.8, 'inj_ratio': 4.0})

    # Blended Casualty Logic: Combine ML regression outputs equally with historical baseline constants.
    blended_kill = 0.5 * kill_ratio + 0.5 * baseline.get('kill_ratio', 0.8)
    blended_inj = 0.5 * inj_ratio + 0.5 * baseline.get('inj_ratio', 4.0)

    # Calculate final expected fatality counts by applying blended ratios and seasonal adjustments.
    predicted_killed = min(MAX_KILLED, max(0, round(final_accidents * blended_kill * q_mod.get('kill_mod', 1.0))))
    # Calculate final expected injury counts by applying blended ratios and seasonal adjustments.
    predicted_injured = min(MAX_INJURED, max(0, round(final_accidents * blended_inj * q_mod.get('inj_mod', 1.0))))

    # Return the balanced, hybrid machine learning prediction tracking output dictionary mapping.
    return {
        'predicted_accidents': int(final_accidents),
        'predicted_killed': int(predicted_killed),
        'predicted_injured': int(predicted_injured),
        'severity': severity_label,
        'method': 'ml_hybrid', # Explicitly confirm that the prediction passed all machine learning safety validations.
        'confidence': round(ml_confidence, 2),
        'ml_confidence': round(ml_confidence, 2),
        'regression_uncertainty': round(regression_uncertainty, 2),
        'override_reason': None, # Clear the override reason flag since ML processing completed successfully.
        'factor_score': rule_result['factor_score']
    }

# ============================================================
# CHOROPLETH MAP FUNCTIONS - PLOTLY VERSION
# ============================================================
def create_lga_choropleth_plotly(dataframe, metric='total_accidents', title='Accident Intensity by LGA'):
    """Create a Plotly choropleth map for LGA-level metrics."""
    # Verify if Plotly libraries are available in the active runtime environment.
    if not PLOTLY_AVAILABLE:
        st.error("📦 Plotly not installed. Run: `pip install plotly`")
        return None # Return None to prevent application crashes.

    # Group records by individual LGA and aggregate numeric values across all tracking column parameters.
    lga_data = dataframe.groupby('kaduna_lga').agg({
        'total_accidents': 'sum',
        'num_killed': 'sum',
        'num_injured': 'sum',
        'num_vehicles': 'sum'
    }).reset_index() # Flatten grouped indexes back into clean row items.

    # Declare an absolute mapping matrix array tracing all 23 local governments in Kaduna State.
    all_lgas = [
        'Birnin Gwari', 'Chikun', 'Giwa', 'Igabi', 'Ikara', 'Jaba', "Jema'a",
        'Kachia', 'Kaduna North', 'Kaduna South', 'Kagarko', 'Kajuru', 'Kaura',
        'Kauru', 'Kubau', 'Kudan', 'Lere', 'Makarfi', 'Sabon Gari', 'Sanga',
        'Soba', 'Zangon Kataf', 'Zaria'
    ]

    # Convert the aggregated metric column into a key-value lookup dictionary mapping for fast queries.
    lga_data_dict = dict(zip(lga_data['kaduna_lga'], lga_data[metric]))
    # Re-map values to ensure all 23 LGAs are accounted for, assigning 0 to regions with missing data.
    full_data = {lga: lga_data_dict.get(lga, 0) for lga in all_lgas}

    # Restructure the complete mapping metrics dictionary back into a standardized Pandas DataFrame table.
    plot_df = pd.DataFrame({'LGA': list(full_data.keys()), 'value': list(full_data.values())})
    # Fetch the spatial boundary GeoJSON outline dataset file coordinate mapping structure.
    geojson = get_kaduna_lga_geojson()

    # Determine the maximum value in the dataset to set an accurate upper limit for the color scale.
    max_val = max(plot_df['value']) if max(plot_df['value']) > 0 else 1

    # Initialize the interactive Plotly map configuration object.
    fig = px.choropleth_mapbox(
        plot_df,                                  # Source DataFrame table containing data to plot.
        geojson=geojson,                          # Map coordinate vector boundaries asset structure.
        locations='LGA',                          # DataFrame column matching the geographic keys in the GeoJSON.
        color='value',                            # Target data column determining color scale intensity.
        featureidkey='properties.LGA',            # Path tracking the target boundary key within the GeoJSON file.
        color_continuous_scale='Reds',            # Apply a red color scale to visualize incident density.
        range_color=(0, max_val),                 # Bind the map's minimum and maximum color ranges accurately.
        mapbox_style='white-bg',                  # Render a clean canvas style backdrop underneath the polygons.
        zoom=7.5,                                 # Set the default map magnification zoom factor.
        center={"lat": 10.5, "lon": 7.7},         # Center the map canvas display over Kaduna State coordinates.
        opacity=0.85,                             # Apply transparency to map polygon overlays.
        labels={'value': metric.replace('_', ' ').title()}, # Reformat variable technical tags for clear legends.
        title=title,                              # Pass the designated title string argument block.
        height=600                                # Constrain horizontal dimensions to 600 pixels.
    )

    # Apply styling modifications to update layout layers on the Plotly map canvas.
    fig.update_layout(
        paper_bgcolor='#1e1e2e', plot_bgcolor='#1e1e2e', # Match background tones to the application's dark berry palette.
        font=dict(family='Cambria, Georgia, serif', color='#e0e0e0'), # Enforce editorial typography.
        title_font=dict(size=18, color='#d4a5a5'), # Format chart titles to stand out with a soft pink tone.
        margin={"r": 0, "t": 50, "l": 0, "b": 0},  # Minimize structural margins to maximize map real estate.
        coloraxis_colorbar=dict(
            title=dict(text=metric.replace('_', ' ').title(), font=dict(color='#e0e0e0')),
            tickfont=dict(color='#e0e0e0'), bgcolor='rgba(26, 26, 46, 0.9)',
            bordercolor='rgba(180, 140, 180, 0.3)', borderwidth=1
        )
    )
    # Customize the hover popup layout behavior for map shape interactions.
    fig.update_traces(
        hovertemplate='<b>%{location}</b><br>' + metric.replace('_', ' ').title() + ': %{z:,.0f}<br><extra></extra>',
        marker_line_width=1.5, marker_line_color='rgba(200,200,200,0.6)' # Draw visible boundaries separating LGAs.
    )
    return fig # Return the fully constructed map canvas configuration object back to the layout layer.


def create_sector_choropleth_plotly(dataframe, title='Accident Intensity by Sector'):
    """Create a Plotly choropleth map for aggregated Sector-level metrics."""
    # Check for library dependencies in the environment.
    if not PLOTLY_AVAILABLE:
        st.error("📦 Plotly not installed. Run: `pip install plotly`")
        return None

    # Group records by administrative sector and aggregate historical accident totals.
    sector_data = dataframe.groupby('sector').agg({
        'total_accidents': 'sum', 'num_killed': 'sum', 'num_injured': 'sum', 'num_vehicles': 'sum'
    }).reset_index()
    # Map aggregated accident counts into a high-speed relational key-value dictionary lookup.
    sector_metric_map = dict(zip(sector_data['sector'], sector_data['total_accidents']))

    # Load the official base LGA geographic coordinate map features asset.
    all_geojson = get_kaduna_lga_geojson()
    # Initialize a new GeoJSON structure to build consolidated macro-sector polygon boundaries.
    sector_geojson = {"type": "FeatureCollection", "features": []}

    # Loop through sector dictionary listings to aggregate regional boundary tracking details.
    for sector_name, lgas in SECTORS.items():
        # Filter and group all matching LGA boundary map features belonging to the current sector.
        sector_features = [f for f in all_geojson['features'] if f['properties'].get('LGA') in lgas]
        if sector_features:
            all_coords = []
            # Extract and consolidate coordinate nodes across all matching local maps.
            for f in sector_features:
                coords = f['geometry']['coordinates'][0]
                all_coords.extend(coords)
            if all_coords:
                # Isolate longitude and latitude boundaries to map a bounding frame box.
                lons = [c[0] for c in all_coords]
                lats = [c[1] for c in all_coords]
                min_lon, max_lon = min(lons), max(lons)
                min_lat, max_lat = min(lats), max(lats)
                padding = 0.05 # Inject structural padding adjustments around map edge boundaries.
                # Generate a bounding tracking polygon coordinates outline grid representing the sector area.
                polygon = [
                    [min_lon - padding, min_lat - padding],
                    [max_lon + padding, min_lat - padding],
                    [max_lon + padding, max_lat + padding],
                    [min_lon - padding, max_lat + padding],
                    [min_lon - padding, min_lat - padding]
                ]
                # Retrieve the total aggregated accident metric for this sector.
                value = sector_metric_map.get(sector_name, 0)
                # Append the constructed macro sector features object directly into our custom boundary collection.
                sector_geojson["features"].append({
                    "type": "Feature",
                    "properties": {"Sector": sector_name, "LGAs": ", ".join(lgas), "value": int(value)},
                    "geometry": {"type": "Polygon", "coordinates": [polygon]}
                })

    # Consolidate sector names and matching aggregated metrics into a unified chart dataset.
    sector_names = list(SECTORS.keys())
    sector_values = [sector_metric_map.get(s, 0) for s in sector_names]
    plot_df = pd.DataFrame({'Sector': sector_names, 'value': sector_values})

    # Set an accurate dynamic maximum ceiling limit for map color rendering calculations.
    max_val = max(sector_values) if max(sector_values) > 0 else 1

    # Initialize the interactive macro sector boundary map visualization object.
    fig = px.choropleth_mapbox(
        plot_df, geojson=sector_geojson, locations='Sector', color='value',
        featureidkey='properties.Sector', color_continuous_scale='Reds',
        range_color=(0, max_val), mapbox_style='white-bg', zoom=7.5,
        center={"lat": 10.5, "lon": 7.7}, opacity=0.75,
        labels={'value': 'Total Accidents'}, title=title, height=600
    )

    # Style map background canvas colors to match the app's dark berry brand palette.
    fig.update_layout(
        paper_bgcolor='#1e1e2e', plot_bgcolor='#1e1e2e',
        font=dict(family='Cambria, Georgia, serif', color='#e0e0e0'),
        title_font=dict(size=18, color='#d4a5a5'), margin={"r": 0, "t": 50, "l": 0, "b": 0},
        coloraxis_colorbar=dict(
            title=dict(text='Total Accidents', font=dict(color='#e0e0e0')),
            tickfont=dict(color='#e0e0e0'), bgcolor='rgba(26, 26, 46, 0.9)',
            bordercolor='rgba(180, 140, 180, 0.3)', borderwidth=1
        )
    )
    # Configure interactive popup layout tooltips for mouse hover movements over sector shapes.
    fig.update_traces(
        hovertemplate='<b>%{location}</b><br>Total Accidents: %{z:,.0f}<br><extra></extra>',
        marker_line_width=2, marker_line_color='rgba(200,200,200,0.6)'
    )
    return fig # Return the completed macro region analysis map asset back to the dashboard layout.


# ============================================================
# MAIN APPLICATION MANAGEMENT ENTRYPOINT
# ============================================================
# Execute core background operations: load predictive models, unpack histories, and load the dataset.
models = load_all_models() # Initialize all un-serialized pkl files and tracking model elements into RAM.
df = load_data()           # Read and structure the raw historical accident log data rows sheet.
kb = models['knowledge_base'] # Extract programmatic logic baseline records and domain variables mapping.
ts = models['training_summary'] # Extract analytical performance evaluation metric tracking values.

# Render a sidebar layout section and write out a bold traffic safety system header icon block.
st.sidebar.title("🚦 Kaduna Crash DSS")
# Draw a clean horizontal separation dividing line down the left menu panel layer.
st.sidebar.markdown("---")
# Implement a selection interface featuring single-choice navigation option buttons.
page = st.sidebar.radio("Navigate", ["🏠 Home", "📊 Data Explorer", "🤖 Accident Predictor", "📈 Research Analytics", "ℹ️ Model Info"])

# ============================================================
# HOMEPAGE ROUTING INTERFACE VIEW
# ============================================================
if page == "🏠 Home":
    # Render the primary calligraphic system title using custom CSS branding classes.
    st.markdown('<p class="main-header">Kaduna State Road Traffic Crash DSS</p>', unsafe_allow_html=True)
    # Render descriptive subtitle metadata clarifying the software platform identity parameters.
    st.markdown('<p class="sub-header">Hybrid Machine Learning Decision Support System for Local Government Accident Prediction</p>', unsafe_allow_html=True)

    # Divide the user view horizontally into three equal column layout divisions.
    col1, col2, col3 = st.columns(3)
    # Render the macro geographic region coverage indicator inside column one.
    with col1: st.metric("Total LGAs Covered", "23", "8 Core for Prediction")
    # Render historical dataset length timelines information inside column two.
    with col2: st.metric("Quarters Analyzed", "25", "Q1 2020 - Q1 2026")
    # Render structural modeling architecture notes inside column three.
    with col3: st.metric("Prediction Method", "Hybrid", "ML + Rule-Based")
    # Draw a clean divider layout rule separating high-level data highlights from textual definitions.
    st.sidebar.markdown("---")

    # Inject an overview description framework using custom information window styling cards.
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
    </ul>
    </div>
    """, unsafe_allow_html=True)

    # Section Header detailing the primary local administrative operational boundaries supported by the system.
    st.markdown("### 📋 Core 8 LGAs with Prediction Support")
    # Set up a wide grid structure composed of four horizontal column spaces.
    cols = st.columns(4)
    # Iterate through the array listing our primary supported local government regions.
    for i, lga_name in enumerate(CORE_LGAS):
        # Evenly distribute the data blocks across the column grid layout.
        with cols[i % 4]:
            # Extract programmatic lookup baseline averages matching the current loop item area.
            baseline_data = kb.get('lga_baselines', {}).get(lga_name, {})
            avg_acc = baseline_data.get('avg_accidents', 0.0) # Extract historical accident averages.
            fatality_r = baseline_data.get('fatality_rate', 0.0) # Extract historical fatality percentage rates.
            # Inject a styled glassmorphic metric block detail sheet profiling localized average crash data.
            st.markdown(f"""
            <div class="metric-card">
                <h4>{lga_name}</h4>
                <p>Avg: <strong>{avg_acc:.1f}</strong> accidents/quarter</p>
                <p>Fatality: <strong>{fatality_r:.1f}%</strong></p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---") # Draw a layout separation divider line.
    st.markdown("### 🗺️ Sector Division (Research Analysis)")
    # Loop through the broader sector configuration limits to display expanded town associations.
    for sector_title, sector_lgas in SECTORS.items():
        # Spin up a clean collapsible drop-down container showing the matching inner regions group mapping.
        with st.expander(f"📍 {sector_title} ({len(sector_lgas)} LGAs)"):
            st.write(", ".join(sector_lgas)) # Join the listing array items into a clear comma-separated text line.

# ============================================================
# DATA EXPLORER VIEW ROUTING
# ============================================================
elif page == "📊 Data Explorer":
    # Render page header identifying raw database browsing operations.
    st.markdown('<p class="main-header">Data Explorer</p>', unsafe_allow_html=True)
    # Organize selection criteria controls across three columns.
    col1, col2, col3 = st.columns(3)
    # Populate the first column with a multi-choice filtration pull-down listing unique LGA tokens.
    with col1: selected_lga = st.multiselect("Filter by LGA", df['kaduna_lga'].unique(), default=[])
    # Populate the second column with a multi-choice pull-down targeting regional administrative sectors.
    with col2: selected_sector = st.multiselect("Filter by Sector", list(SECTORS.keys()), default=[])
    # Populate the third column with selection parameters filtering by historical fiscal year quarters.
    with col3: selected_quarter = st.multiselect("Filter by Quarter", df['quarter_year'].unique(), default=[])

    # Create a backup copy of the primary dataset to safely perform data filtering operations.
    filtered = df.copy()
    # Filter the dataset if specific Local Government choices are selected.
    if selected_lga: 
        filtered = filtered[filtered['kaduna_lga'].isin(selected_lga)]
    # Filter the dataset if specific regional research sector profiles are selected.
    if selected_sector:
        # Build an internal lookup list mapping all inner towns connected to selected macro sectors.
        sector_lgas = [lga for s in selected_sector for lga in SECTORS[s]]
        filtered = filtered[filtered['kaduna_lga'].isin(sector_lgas)]
    # Filter the dataset if specific timeline year quarter rows are selected.
    if selected_quarter: 
        filtered = filtered[filtered['quarter_year'].isin(selected_quarter)]

    # Print out a status update detailing the number of active matching rows filtered.
    st.markdown(f"**Showing {len(filtered)} records**")
    # Render the structured data inside an interactive, sortable Excel-style data grid sheet component.
    st.dataframe(filtered, use_container_width=True)

    # Compute and display summary row sums across the active dataset columns.
    if len(filtered) > 0:
        # Divide the dashboard dynamically into a 4-column metrics overview block.
        c1, c2, c3, c4 = st.columns(4)
        # Compute and display cumulative accident volume sums.
        c1.metric("Total Accidents", int(filtered['total_accidents'].sum()))
        # Compute and display cumulative fatality casualty numbers.
        c2.metric("Total Killed", int(filtered['num_killed'].sum()))
        # Compute and display cumulative injury victim counts.
        c3.metric("Total Injured", int(filtered['num_injured'].sum()))
        # Compute and display cumulative volumes of involved transportation vehicles.
        c4.metric("Total Vehicles", int(filtered['num_vehicles'].sum()))

    st.markdown("### 📥 Download Data")
    # Convert the active on-screen filtered dataset table into a downloadable raw CSV string block.
    csv_data = filtered.to_csv(index=False).encode('utf-8')
    # Render a native file export button download trigger targeting the compiled raw data stream.
    st.download_button("Download Filtered CSV", csv_data, "kaduna_filtered.csv", "text/csv")

# ============================================================
# ACCIDENT PREDICTOR INTERACTION MODULE VIEW
# ============================================================
elif page == "🤖 Accident Predictor":
    # Render main title and description for the scenario input modeling view interface.
    st.markdown('<p class="main-header">🤖 Accident Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Input scenario parameters to predict crash outcomes</p>', unsafe_allow_html=True)
    # Split the workspace into an input form panel on the left and a results visualization block on the right.
    col_input, col_output = st.columns([1, 1.2])

    # Populate the left column container with scenario configuration controls.
    with col_input:
        st.markdown("### 📍 Scenario Inputs")
        # Dropdown selection to target a specific operational Local Government Area.
        lga = st.selectbox("Local Government Area", CORE_LGAS)
        # Dropdown selection to define a specific seasonal calendar timeline phase.
        quarter = st.selectbox("Quarter", QUARTERS, help="Q1 = Jan-Mar (most fatal), Q4 = Oct-Dec (highest volume)")
        st.markdown("#### 🚗 Vehicle & Factor Inputs")
        # Numeric input box allowing configuration of traffic flow volume constraints.
        vehicles = st.number_input("Number of Vehicles Involved (0-280)", min_value=0, max_value=INPUT_LIMITS['vehicles']['max'], value=50,
                                    help=f"Max in training data: {INPUT_LIMITS['vehicles']['max']}")
        # Split input parameters into two equal columns to create a clean layout.
        col_a, col_b = st.columns(2)
        # Configure input sliders for moving vehicle incident triggers on the left side.
        with col_a:
            speeding = st.number_input("Speeding Violations (0-120)", min_value=0, max_value=INPUT_LIMITS['speeding']['max'], value=20)
            drunk = st.number_input("Drunk Driving Cases (0-5)", min_value=0, max_value=INPUT_LIMITS['drunk']['max'], value=0)
            weather = st.number_input("Poor Weather Incidents (0-60)", min_value=0, max_value=INPUT_LIMITS['weather']['max'], value=5)
        # Configure input fields for structural and behavioral hazard indicators on the right side.
        with col_b:
            road = st.number_input("Bad Road Conditions (0-55)", min_value=0, max_value=INPUT_LIMITS['road']['max'], value=8)
            faulty = st.number_input("Faulty Vehicles (0-120)", min_value=0, max_value=INPUT_LIMITS['faulty']['max'], value=3)
            bad_driving = st.number_input("Bad Driving Cases (0-220)", min_value=0, max_value=INPUT_LIMITS['bad_driving']['max'], value=15)
        # Render a large call-to-action button to trigger model calculations.
        predict_btn = st.button("🔮 PREDICT ACCIDENT OUTCOME", type="primary")

    # Populate the right column container to process and render prediction outputs.
    with col_output:
        st.markdown("### 📊 Prediction Results")
        # Check if the primary prediction calculation button has been clicked.
        if predict_btn:
            # Validate input parameters against distribution limits before passing them to the models.
            is_valid, out_warnings, out_errors = validate_inputs(vehicles, speeding, drunk, weather, road, faulty, bad_driving)
            # If the configuration inputs cross safe physical boundaries, stop execution and log errors.
            if not is_valid:
                st.markdown('<div class="error-box">', unsafe_allow_html=True)
                st.error("❌ **Input Validation Failed**")
                # Loop and print out every caught out-of-bounds parameter entry item description error.
                for err in out_errors: 
                    st.write(f"• {err}")
                st.markdown('</div>', unsafe_allow_html=True)
                st.info("Please adjust your inputs to realistic values.")
            else:
                # Pass inputs to the hybrid predictive processing architecture engine.
                result = hybrid_predict(models, lga, quarter, vehicles, speeding, drunk, weather, road, faulty, bad_driving, out_warnings)
                # Read the returned categorical severity prediction label indicator.
                severity = result['severity']
                # Determine the custom CSS class to load based on the severity level.
                css_class = f"prediction-{severity.lower()}"
                # Set a descriptive dashboard badge text based on the active engine pipeline.
                method_badge = "🤖 ML Hybrid" if result['method'] == 'ml_hybrid' else "📋 Rule-Based"
                # Select an appropriate status indicator color emoji based on prediction confidence scores.
                confidence_color = "🟢" if result['confidence'] >= 0.8 else "🟡" if result['confidence'] >= 0.6 else "🔴"

                # Render a styled prediction alert banner indicating the projected accident risk.
                st.markdown(f"""
                <div class="{css_class}">
                    <h3>{severity.upper()} SEVERITY PREDICTED</h3>
                    <p><strong>Method:</strong> {method_badge} | <strong>Confidence:</strong> {confidence_color} {result['confidence']:.0%}</p>
                </div>
                """, unsafe_allow_html=True)

                # If non-critical out-of-distribution indicators are caught, render a warning list.
                if out_warnings:
                    st.markdown('<div class="warning-box">', unsafe_allow_html=True)
                    st.warning("⚠️ **Input Warnings**")
                    for w in out_warnings: 
                        st.write(f"• {w}")
                    st.markdown('</div>', unsafe_allow_html=True)

                # If an algorithmic override occurs, display the underlying tracking details and bypassed ML metrics.
                if result.get('override_reason'):
                    st.markdown(f"""
                    <div class="override-banner">
                        <strong>⚠️ Rule-Based Override Activated</strong><br>
                        {result['override_reason']}<br>
                        <small>ML would have predicted: {result['ml_prediction']} accidents ({result['ml_severity']})</small>
                    </div>
                    """, unsafe_allow_html=True)

                # Organize calculation outputs into a three-column performance metrics row.
                col_r1, col_r2, col_r3 = st.columns(3)
                # Compute expected fatality percentage ratios relative to total estimated incidents.
                fatality_rate = result['predicted_killed'] / max(result['predicted_accidents'], 1) * 100
                # Compute expected injury percentage ratios relative to total estimated incidents.
                injury_rate = result['predicted_injured'] / max(result['predicted_accidents'], 1) * 100

                # Display final computed values across the respective dashboard tracking columns.
                col_r1.metric("Predicted Accidents", result['predicted_accidents'])
                col_r2.metric("Estimated Killed", result['predicted_killed'], delta=f"{fatality_rate:.0f}% rate")
                col_r3.metric("Estimated Injured", result['predicted_injured'], delta=f"{injury_rate:.0f}% rate")

                # If calculated accident totals hit extreme caps, notify the user about absolute limits.
                if result['predicted_accidents'] >= ABSOLUTE_MAX_ACCIDENTS:
                    st.info(f"📌 Prediction capped at {ABSOLUTE_MAX_ACCIDENTS} accidents (training data limit).")

                st.markdown("---")
                st.markdown("#### 🧠 How This Prediction Was Made")
                # Add a collapsible section exposing the step-by-step computational logic parameters.
                with st.expander("View Prediction Logic"):
                    # Unpack baseline tracking metrics and quarter constants used during calculations.
                    baseline_data = kb.get('lga_baselines', {}).get(lga, {})
                    q_mod = kb.get('quarter_mods', {}).get(quarter, {})
                    st.markdown(f"""
                    - **LGA Baseline:** {lga} averages {baseline_data.get('avg_accidents', 0.0):.1f} accidents/quarter
                    - **Quarter Modifier:** {quarter} has a {q_mod.get('acc_mod', 0.0):.2f}x accident multiplier
                    - **Factor Severity Score:** {result['factor_score']:.1f}
                    - **ML Confidence:** {result['ml_confidence']:.2f}
                    - **Regression Uncertainty:** {result.get('regression_uncertainty', 'N/A')}
                    - **Final Method:** {result['method']}
                    """)

                    st.markdown("#### 📊 Feature Importance")
                    # Retrieve the relative weight influence score values computed by the Random Forest model.
                    fi = kb.get('feature_importance', {})
                    if fi:
                        # Structure feature weights into a sorted DataFrame to generate a clear bar chart.
                        fi_df = pd.DataFrame({'Feature': list(fi.keys()), 'Importance': list(fi.values())})
                        fi_df = fi_df.sort_values('Importance', ascending=True)
                        # Render a native chart visualization tracking feature contributions.
                        st.bar_chart(fi_df.set_index('Feature'))
        else:
            # Display a friendly introductory notification balloon if the prediction button has not been clicked yet.
            st.info("👈 Fill in the scenario parameters and click **PREDICT** to see results.")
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

# ============================================================
# RESEARCH ANALYTICS VIEW ROUTING
# ============================================================
elif page == "📈 Research Analytics":
    # Render section page titles targeting academic data aggregation features.
    st.markdown('<p class="main-header">Research Analytics</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Comprehensive analysis of Kaduna State road traffic crash data (All 23 LGAs)</p>', unsafe_allow_html=True)

    # Initialize an advanced sub-tab navigation menu frame to partition different data visualization views.
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["📈 Trends", "🎯 LGA Analysis", "📅 Quarterly Patterns", "🔗 Correlations", "📍 Sectors", "🗺️ Choropleth Maps"])

    # --- SUB-TAB 1: CRASH TREND TIMELINES ---
    with tab1:
        st.markdown("### Sector Accident Trends Over Time")
        # Initialize an empty canvas layout structure from Matplotlib to construct custom trend lines.
        fig, ax = plt.subplots(figsize=(14, 6))
        # Iterate and plot line segments tracking total accidents across different administrative sectors.
        for sector in SECTORS.keys():
            # Filter rows by sector and sum total accident counts grouped by calendar quarter.
            sector_df = df[df['sector'] == sector].groupby('quarter_year')['total_accidents'].sum().reset_index()
            if len(sector_df) > 0:
                # Add a statistical trend plot curve line mapping data coordinates for the current sector loop item.
                ax.plot(sector_df['quarter_year'], sector_df['total_accidents'], marker='o', label=sector, linewidth=2)
        # Apply labels, titles, legends, and layout formatting constraints to the timeline chart.
        ax.set_title('Total Accidents by Sector (Q1 2020 - Q1 2026)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Quarter')
        ax.set_ylabel('Total Accidents')
        ax.legend() # Render a color-coded chart legend box tracking the sector lines.
        ax.tick_params(axis='x', rotation=45) # Rotate long timeline dates text flags 45 degrees for better legibility.
        plt.tight_layout() # Compress chart margins cleanly.
        st.pyplot(fig) # Render the compiled Matplotlib figure directly into the Streamlit dashboard app viewport.

        st.markdown("### Core 8 LGA Trends")
        # Initialize a second Matplotlib figure layout canvas to profile the core 8 target prediction cities.
        fig2, ax2 = plt.subplots(figsize=(14, 6))
        for lga_name in CORE_LGAS:
            # Isolate rows where the accident count exceeds zero for the current target city loop item.
            lga_df = df[(df['kaduna_lga'] == lga_name) & (df['total_accidents'] > 0)]
            if len(lga_df) > 0:
                # Add a coordinate trend line plot linking data points for the specific city.
                ax2.plot(lga_df['quarter_year'], lga_df['total_accidents'], marker='o', label=lga_name, linewidth=2)
        # Apply layout styling properties to the target city trend chart.
        ax2.set_title('Accident Trends: Core 8 LGAs', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Quarter')
        ax2.set_ylabel('Total Accidents')
        ax2.legend(ncol=2, fontsize=8) # Render legend labels structured into two compact text columns.
        ax2.tick_params(axis='x', rotation=45)
        plt.tight_layout()
        st.pyplot(fig2) # Render the completed city trends line figure.

    # --- SUB-TAB 2: REGIONAL FATALITY STATISTICS ANALYSIS ---
    with tab2:
        st.markdown("### Fatality Rate by LGA")
        # Filter rows for supported cities and calculate structural sums mapping accident counts against death tolls.
        lga_fatal = df[df['kaduna_lga'].isin(CORE_LGAS)].groupby('kaduna_lga').agg({'total_accidents': 'sum', 'num_killed': 'sum'}).reset_index()
        # Compute the definitive fatality percentage metric equation (Deaths per 100 calculated crash events).
        lga_fatal['fatality_rate'] = lga_fatal['num_killed'] / lga_fatal['total_accidents'] * 100
        # Sort the output tracking records in ascending order to create an organized bar visualization chart.
        lga_fatal = lga_fatal.sort_values('fatality_rate', ascending=True)

        # Initialize a dedicated plot figure canvas to draw a horizontal bar visualization.
        fig, ax = plt.subplots(figsize=(10, 6))
        # Generate a dynamic color spectrum grading transition using the specialized Red-to-Green colormap palette.
        colors = plt.cm.RdYlGn_r(np.linspace(0.3, 0.9, len(lga_fatal)))
        # Draw horizontal bars mapping the computed fatality percentages for each local region.
        ax.barh(lga_fatal['kaduna_lga'], lga_fatal['fatality_rate'], color=colors)
        ax.set_title('Fatality Rate by LGA (Killed per 100 Accidents)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Fatality Rate (%)')
        # Loop to annotate explicit percentage string value tags next to each bar element on the chart canvas.
        for i, v in enumerate(lga_fatal['fatality_rate']): 
            ax.text(v + 1, i, f'{v:.1f}%', va='center')
        plt.tight_layout()
        st.pyplot(fig) # Render the completed horizontal statistical summary chart canvas block.

        st.markdown("### LGA Summary Statistics")
        # Construct an exhaustive quantitative analysis table aggregating multi-level statistical summary metrics.
        lga_summary = df[df['kaduna_lga'].isin(CORE_LGAS)].groupby('kaduna_lga').agg({'total_accidents': ['sum', 'mean', 'count'], 'num_killed': 'sum', 'num_injured': 'sum'}).round(1)
        # Rename multi-index columns to clean headers for presentation.
        lga_summary.columns = ['Total Accidents', 'Avg/Quarter', 'Quarters', 'Total Killed', 'Total Injured']
        # Compute and append a final structural data summary tracking localized fatality metrics.
        lga_summary['Fatality Rate'] = (lga_summary['Total Killed'] / lga_summary['Total Accidents'] * 100).round(1)
        # Display the compiled summary matrix within an explicit interactive structured spreadsheet display data container.
        st.dataframe(lga_summary, use_container_width=True)

    # --- SUB-TAB 3: SEASONAL PATTERNS ANALYSIS ---
    with tab3:
        st.markdown("### Quarterly Patterns")
        # Split screen space into two columns to contrast volume parameters against severity indicators.
        col_q1, col_q2 = st.columns(2)
        # Column 1: Boxplot tracking accident value spreads across different calendar quarters.
        with col_q1:
            st.markdown("#### Accident Distribution by Quarter")
            df_nonzero = df[df['total_accidents'] > 0].copy() # Filter out non-incident zero entries to clean the variance model.
            df_nonzero['quarter'] = df_nonzero['quarter_year'].str[:2] # Isolate the first two characters to parse seasonal codes (e.g., Q1).
            # Build an array containing nested incident arrays separated by quarter code categories.
            quarter_data = [df_nonzero[df_nonzero['quarter'] == q]['total_accidents'].values for q in QUARTERS]
            fig, ax = plt.subplots(figsize=(8, 5))
            # Generate statistical boxplots tracking seasonal data trends and outliers.
            bp = ax.boxplot(quarter_data, labels=QUARTERS, patch_artist=True)
            # Define an explicit color palette to style the individual seasonal box structures.
            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
            for patch, color in zip(bp['boxes'], colors): 
                patch.set_facecolor(color) # Apply colors across box components.
            ax.set_title('Accident Distribution by Quarter')
            ax.set_ylabel('Total Accidents')
            plt.tight_layout()
            st.pyplot(fig) # Render seasonal boxplot.
        # Column 2: Bar charts tracking casualty rates per accident across separate quarters.
        with col_q2:
            st.markdown("#### Fatalities per Accident by Quarter")
            # Group records by quarter code and sum accident volumes alongside casualty and injury totals.
            quarterly = df.groupby(df['quarter_year'].str[:2]).agg({'total_accidents': 'sum', 'num_killed': 'sum', 'num_injured': 'sum'}).reset_index()
            # Compute average casualty weights per accident across different seasons.
            quarterly['fatality_per_acc'] = quarterly['num_killed'] / quarterly['total_accidents']
            # Compute average injury weights per accident across different seasons.
            quarterly['injury_per_acc'] = quarterly['num_injured'] / quarterly['total_accidents']

            # Spin up a stacked layout canvas holding two separate subplot charts vertically.
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8))
            # Draw the upper sub-chart bar mapping fatality weights per crash season using a red palette.
            ax1.bar(quarterly['quarter_year'], quarterly['fatality_per_acc'], color='#E74C3C')
            ax1.set_title('Fatalities per Accident')
            ax1.set_ylabel('Killed / Accident')
            # Draw the lower sub-chart bar mapping injury weights per crash season using a blue palette.
            ax2.bar(quarterly['quarter_year'], quarterly['injury_per_acc'], color='#3498DB')
            ax2.set_title('Injuries per Accident')
            ax2.set_ylabel('Injured / Accident')
            plt.tight_layout()
            st.pyplot(fig) # Render the stacked subplots.

        # Highlight crucial empirical conclusions within a stylized information callout card component.
        st.markdown("""
        <div class="info-box">
        <strong>Key Finding:</strong> Q1 (January-March) has the highest fatality rate per accident, 
        likely due to Harmattan season reducing visibility and road conditions.
        </div>
        """, unsafe_allow_html=True)

    # --- SUB-TAB 4: CAUSAL FACTORS CORRELATION MATRIX ---
    with tab4:
        st.markdown("### Correlation Analysis")
        # Define the subset of tracking columns to target for statistical correlation profiling.
        factor_cols = ['total_accidents', 'num_killed', 'num_injured', 'num_vehicles', 'speeding_spv', 'drunk_and_driving_dad', 'poor_weather', 'bad_road', 'faulty_vehicle', 'bad_driving']
        # Compute the Pearson correlation matrix coefficients between causal indicators and accident outcomes.
        corr = df[factor_cols].corr()
        fig, ax = plt.subplots(figsize=(12, 10))
        # Generate an upper triangular boolean matrix mask to hide redundant matching values across the diagonal.
        mask = np.triu(np.ones_like(corr, dtype=bool))
        # Draw a clear correlation heatmap with numerical values using Seaborn.
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax, square=True, linewidths=0.5)
        ax.set_title('Correlation: Causal Factors vs Outcomes', fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig) # Render the completed correlation heatmap visualization.
        # Markdown summary detailing key correlation patterns discovered in the matrix data.
        st.markdown("""
        **Key Correlations:**
        - **Number of Vehicles** → Total Accidents (strongest predictor)
        - **Speeding** → Total Accidents & Killed (high risk factor)
        - **Bad Driving** → Total Accidents (behavioral factor)
        """)

    # --- SUB-TAB 5: SECTORAL CONTRIB FACTORS PROFILE ---
    with tab5:
        st.markdown("### Causal Factor Contributions by Sector")
        # Aggregate structural sum counts across primary accident triggers grouped by administrative sectors.
        sector_factors = df.groupby('sector')[['speeding_spv', 'drunk_and_driving_dad', 'poor_weather', 'bad_road', 'faulty_vehicle', 'bad_driving']].sum()
        fig, ax = plt.subplots(figsize=(12, 6))
        # Generate a stacked bar chart mapping contributing factor breakdowns for each sector zone.
        sector_factors.plot(kind='bar', stacked=True, ax=ax, colormap='Set2')
        ax.set_title('Causal Factor Contributions by Sector')
        ax.set_ylabel('Total Factor Count')
        ax.tick_params(axis='x', rotation=45)
        # Reposition the chart color legend window frame outside the plot boundaries.
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        st.pyplot(fig) # Render the completed stacked sectoral bar chart.

        st.markdown("### Sector Summary")
        # Aggregate high-level summary metrics tracking crash volumes, casualties, and covered town counts by sector.
        sector_summary = df.groupby('sector').agg({'total_accidents': 'sum', 'num_killed': 'sum', 'num_injured': 'sum', 'kaduna_lga': 'nunique'}).rename(columns={'kaduna_lga': 'LGAs'})
        # Compute and append the final descriptive fatality rate percentage column.
        sector_summary['Fatality Rate'] = (sector_summary['num_killed'] / sector_summary['total_accidents'] * 100).round(1)
        # Display the aggregated sector summary statistics table.
        st.dataframe(sector_summary, use_container_width=True)

    # --- SUB-TAB 6: GEOSPATIAL MAP VISUALIZATIONS ---
    with tab6:
        st.markdown("### 🏘️ LGA-Level Accident Intensity Map")
        # Check if the required Plotly libraries are available before attempting geospatial rendering.
        if not PLOTLY_AVAILABLE:
            st.markdown("""
            <div class="error-box">
            <h4>⚠️ Plotly Not Installed</h4>
            <p>Choropleth maps require Plotly. Please install it:</p>
            <code>pip install plotly</code>
            </div>
            """, unsafe_allow_html=True)
        else:
            # Display descriptive text detailing mapping sources and polygon data management.
            st.markdown("""
            <div class="info-box">
            <h4>🗺️ About These Maps</h4>
            <p>These interactive choropleth maps visualize accident intensity using <strong>red color scaling</strong> 
            — darker red indicates higher accident concentration. The maps use <strong>official LGA boundary data</strong> 
            loaded from a local GeoJSON file for accurate polygon rendering.</p>
            </div>
            """, unsafe_allow_html=True)

            # Split screen controls across two columns to filter spatial map visualizations.
            col_m1, col_m2 = st.columns(2)
            # Column 1: Dropdown selection to target specific analytical columns for map rendering.
            with col_m1:
                lga_metric = st.selectbox(
                    "Select Metric to Visualize",
                    ['total_accidents', 'num_killed', 'num_injured', 'num_vehicles'],
                    format_func=lambda x: x.replace('_', ' ').title() # Format internal snake_case strings for display titles.
                )
            # Column 2: Multi-choice selection selector to filter specific regional boundaries on the map canvas.
            with col_m2:
                lga_filter = st.multiselect(
                    "Filter LGAs (optional)",
                    df['kaduna_lga'].unique(),
                    default=[],
                    help="Leave empty to show all 23 LGAs"
                )

            # Create an operational copy of the dataset to safely apply map filters.
            map_df = df.copy()
            # Apply regional filters if specific choices are selected in the multi-choice picker.
            if lga_filter:
                map_df = map_df[map_df['kaduna_lga'].isin(lga_filter)]

            # Generate the interactive Plotly choropleth map using the targeted data parameters.
            lga_fig = create_lga_choropleth_plotly(map_df, metric=lga_metric, title=f"{lga_metric.replace('_', ' ').title()} by LGA")
            # If the map asset compiles successfully, render it inside the active app container view frame.
            if lga_fig:
                st.plotly_chart(lga_fig, use_container_width=True)

            st.markdown("#### 📊 LGA Statistics Table")
            # Compile an interactive data spreadsheet summary profiling metrics down to individual cities.
            lga_table = map_df.groupby('kaduna_lga').agg({
                'total_accidents': 'sum',
                'num_killed': 'sum',
                'num_injured': 'sum',
                'num_vehicles': 'sum'
            }).reset_index().sort_values('total_accidents', ascending=False) # Sort from highest to lowest crash counts.
            # Append regional fatality percentages to round out the comprehensive spatial analysis table views.
            lga_table['fatality_rate'] = (lga_table['num_killed'] / lga_table['total_accidents'] * 100).round(1)
            # Render the final interactive regional breakdown grid.
            st.dataframe(lga_table, use_container_width=True)

# ============================================================
# ARCHITECTURAL MODEL INFORMATION VIEW ROUTING
# ============================================================
elif page == "ℹ️ Model Info":
    # Render page title detailing mathematical design specifications of the core AI architecture.
    st.markdown('<p class="main-header">Model Information</p>', unsafe_allow_html=True)
    # Print out exhaustive structural breakdown details explaining the core four processing execution layers.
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
    """)

    st.markdown("### 📊 Model Performance Metrics")
    # Divide the layout frame horizontally into three columns to show performance validation highlights.
    col1, col2, col3 = st.columns(3)
    # Isolate and display classification accuracy cross-validation metrics in column one.
    col1.metric("Severity Accuracy", f"{ts.get('severity_cv_accuracy', 0):.1%}", f"±{ts.get('severity_cv_std', 0):.1%} CV")
    # Isolate and display Mean Absolute Error regression metrics in column two.
    col2.metric("Accident MAE", f"{ts.get('accident_mae', 0):.1f}", f"±{ts.get('accident_mape', 0):.1f}% MAPE")
    # Isolate and display training dataset array length properties inside column three.
    col3.metric("Dataset Size", f"{ts.get('dataset_size', 0)} rows", f"{len(CORE_LGAS)} LGAs × 25 quarters")

    st.markdown("### 🔍 Feature Importance")
    # Extract calculated feature weight contribution scores computed during the model training phase.
    fi = kb.get('feature_importance', {})
    if fi:
        # Structure computed feature contributions into a data grid ordered by descending significance.
        fi_df = pd.DataFrame({'Feature': list(fi.keys()), 'Importance': list(fi.values())})
        fi_df = fi_df.sort_values('Importance', ascending=False)
        # Display structural feature ranking matrix data rows clearly.
        st.dataframe(fi_df, use_container_width=True)

    st.markdown("### 🛡️ Input Validation Limits")
    # Generate an explicit validation reference map guide using configuration parameters defined in INPUT_LIMITS.
    limits_df = pd.DataFrame([{'Input': v['label'], 'Min': v['min'], 'Max (Hard)': v['max'], 'Typical Max': v['max_realistic'], 'Source': 'Training Data'} for v in INPUT_LIMITS.values()])
    # Display the final input limits reference schema guide table structure.
    st.dataframe(limits_df, use_container_width=True)

    # Document known model constraints, data scarcity assumptions, and system boundaries cleanly for your thesis requirements.
    st.markdown("""
    ### ⚠️ Limitations & Assumptions

    1. **Data Scarcity:** 13 of 23 LGAs have zero recorded accidents
    2. **Temporal Resolution:** Quarterly aggregation masks within-quarter patterns
    3. **No External Data:** Weather, economic, or population data not integrated
    4. **Static Model:** Does not auto-update with new data
    5. **Correlation vs Causation:** Factor counts correlate with accidents but may not be causal
    6. **Map Boundaries:** Official LGA boundary data from open-source GeoJSON
    """)

# Draw a separation line down the bottom of the left selection menu container layer.
st.sidebar.markdown("---")
# Inject mandatory metadata details profiling academic author tracks, supervisor references, and project scope tags.
st.sidebar.markdown("<small>Author: Mahmud Fareedah Lawal <br> Supervisor: Dr Ayodeji S. Makinde <br> Built as a Final Year Project | Kaduna State Traffic Crash DSS (Decision Support System)</small>", 
                    unsafe_allow_html=True)