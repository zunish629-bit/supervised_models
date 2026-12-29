from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st


# ---------------------------------------------------------
# 1. PATHS AND MODEL FEATURES
# ---------------------------------------------------------
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "house_model.pkl"
DATA_PATH = ROOT / "housing.csv"

OCEAN_CATEGORIES = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]


# ---------------------------------------------------------
# 2. STREAMLIT PAGE SETTINGS
# ---------------------------------------------------------
st.set_page_config(
    page_title="HomeScope | California Housing",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# 3. PREMIUM CUSTOM CSS
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --navy: #101735;
        --navy-soft: #1a2450;
        --purple: #6847f5;
        --blue: #268cff;
        --ink: #172044;
        --muted: #77809d;
        --line: #e8ebf5;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 88% 2%, rgba(104,71,245,.10), transparent 25%),
            radial-gradient(circle at 5% 55%, rgba(38,140,255,.07), transparent 24%),
            #f5f7fc;
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(245,247,252,.82);
    }

    .block-container {
        max-width: 1480px;
        padding-top: 1.6rem;
        padding-bottom: 3rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(165deg, #101735 0%, #20265c 58%, #392b83 100%);
        border-right: 1px solid rgba(255,255,255,.08);
    }

    [data-testid="stSidebar"] * {
        color: #f7f8ff;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] .stCaption {
        color: #c3c9e8;
    }

    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,.18);
        margin: 1.2rem 0;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: .55rem .7rem;
        border-radius: 12px;
        font-weight: 600;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255,255,255,.10);
    }

    .brand {
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -.04em;
        margin: .2rem 0 0;
    }

    .brand-sub {
        color: #aeb8e8;
        font-size: .68rem;
        font-weight: 700;
        letter-spacing: .13em;
        margin-top: .25rem;
    }

    .sidebar-note {
        background: rgba(255,255,255,.08);
        border: 1px solid rgba(255,255,255,.12);
        border-radius: 15px;
        padding: .9rem;
        color: #e7eaff;
        font-size: .86rem;
        line-height: 1.55;
    }

    /* Hero */
    .hero {
        position: relative;
        overflow: hidden;
        padding: 2rem 2.1rem;
        margin-bottom: 1.45rem;
        border: 1px solid rgba(255,255,255,.85);
        border-radius: 25px;
        background:
            radial-gradient(circle at 88% 15%, rgba(104,71,245,.18), transparent 30%),
            linear-gradient(115deg, #ffffff 0%, #f1f2ff 58%, #eaf4ff 100%);
        box-shadow: 0 16px 45px rgba(31,43,96,.08);
    }

    .hero-kicker {
        color: #6847f5;
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin-bottom: .55rem;
    }

    .hero h1 {
        color: #151d49;
        font-size: clamp(2rem, 4vw, 3.1rem);
        line-height: 1.08;
        letter-spacing: -.055em;
        font-weight: 800;
        margin: 0;
    }

    .hero p {
        color: #697391;
        font-size: 1rem;
        margin: .75rem 0 0;
        max-width: 720px;
    }

    .hero-pill {
        display: inline-block;
        margin-top: 1rem;
        padding: .42rem .8rem;
        border-radius: 999px;
        background: rgba(104,71,245,.09);
        color: #6042df;
        font-size: .75rem;
        font-weight: 700;
        border: 1px solid rgba(104,71,245,.13);
    }

    /* Section headers and cards */
    .section-heading {
        color: #18224b !important;
        font-size: 1.42rem;
        font-weight: 800;
        letter-spacing: -.035em;
        margin: .35rem 0 .2rem;
    }

    .section-subtitle {
        color: #596581 !important;
        font-size: .9rem;
        margin-bottom: 1rem;
    }

    section[data-testid="stMain"] [data-testid="stMarkdownContainer"] h1,
    section[data-testid="stMain"] [data-testid="stMarkdownContainer"] h2,
    section[data-testid="stMain"] [data-testid="stMarkdownContainer"] h3,
    section[data-testid="stMain"] [data-testid="stMarkdownContainer"] h4,
    section[data-testid="stMain"] [data-testid="stMarkdownContainer"] h5,
    section[data-testid="stMain"] [data-testid="stMarkdownContainer"] h6 {
        color: #20294d !important;
    }

    section[data-testid="stMain"] [data-testid="stMarkdownContainer"] p {
        color: #53617b;
    }

    section[data-testid="stMain"] [data-testid="stCaptionContainer"],
    section[data-testid="stMain"] [data-testid="stCaptionContainer"] * {
        color: #596581 !important;
    }

    section[data-testid="stMain"] [data-testid="stMetricLabel"],
    section[data-testid="stMain"] [data-testid="stMetricLabel"] *,
    section[data-testid="stMain"] [data-testid="stMetricValue"],
    section[data-testid="stMain"] [data-testid="stMetricValue"] * {
        color: #26345c !important;
    }

    section[data-testid="stMain"] [data-testid="stWidgetLabel"],
    section[data-testid="stMain"] [data-testid="stWidgetLabel"] * {
        color: #354065 !important;
    }

    .section-bar {
        display: flex;
        align-items: center;
        gap: .65rem;
        color: white;
        font-size: 1.16rem;
        font-weight: 800;
        padding: .9rem 1.15rem;
        margin: .2rem 0 0;
        border-radius: 17px 17px 0 0;
        background: linear-gradient(100deg, #242b70 0%, #5138bd 55%, #277ee8 100%);
    }

    div[data-testid="stForm"] {
        padding: 1.35rem 1.45rem 1.2rem;
        border: 1px solid #e5e9f5;
        border-radius: 0 0 20px 20px;
        background: rgba(255,255,255,.97);
        box-shadow: 0 14px 34px rgba(31,43,96,.07);
    }

    div[data-testid="stMetric"] {
        min-height: 118px;
        padding: 1.05rem 1.1rem;
        border: 1px solid #e8ebf5;
        border-radius: 17px;
        background: linear-gradient(145deg, #ffffff, #f8f9ff);
        box-shadow: 0 8px 23px rgba(31,43,96,.055);
    }

    div[data-testid="stMetricLabel"] {
        color: #737d9b;
        font-weight: 600;
    }

    div[data-testid="stMetricValue"] {
        color: #1b2454;
        font-weight: 800;
        letter-spacing: -.04em;
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #edf1ff, #dce8ff) !important;
        border: 1px solid #cbd7f5;
        border-radius: 17px;
        box-shadow: 0 8px 23px rgba(48,67,130,.11);
    }

    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] p {
        color: #3d4c70 !important;
        font-size: .88rem !important;
        font-weight: 700 !important;
    }

    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] > div {
        color: #15234c !important;
        font-size: 1.8rem !important;
        font-weight: 800 !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricLabel"],
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] *,
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
        color: #15234c !important;
        -webkit-text-fill-color: #15234c !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 18px;
    }

    .result-card {
        padding: 1.55rem 1.7rem;
        margin: .9rem 0 1rem;
        border: 1px solid rgba(104,71,245,.20);
        border-radius: 21px;
        background:
            radial-gradient(circle at 92% 10%, rgba(255,255,255,.24), transparent 25%),
            linear-gradient(115deg, #252c79 0%, #6243df 56%, #2589ed 100%);
        box-shadow: 0 15px 34px rgba(79,66,190,.22);
        color: white;
    }

    .result-label {
        color: #e1e5ff;
        font-size: .78rem;
        font-weight: 800;
        letter-spacing: .13em;
    }

    .result-value {
        color: white;
        font-size: clamp(2.3rem, 5vw, 3.5rem);
        line-height: 1.15;
        font-weight: 800;
        letter-spacing: -.055em;
        margin: .35rem 0;
    }

    .result-note {
        color: #e3e8ff;
        font-size: .88rem;
    }

    .insight-card {
        padding: 1.1rem 1.2rem;
        border-radius: 17px;
        border: 1px solid #e7eaf5;
        background: white;
        box-shadow: 0 8px 22px rgba(31,43,96,.05);
        min-height: 125px;
    }

    .insight-title {
        color: #26305f;
        font-weight: 800;
        margin-bottom: .35rem;
    }

    .insight-text {
        color: #78819b;
        font-size: .87rem;
        line-height: 1.5;
    }

    /* Inputs and buttons */
    .stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] {
        border-radius: 11px;
    }

    .stNumberInput label, .stSelectbox label {
        color: #303a66;
        font-weight: 650;
    }

    div.stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        border: 0;
        border-radius: 12px;
        color: white;
        font-weight: 800;
        padding: .72rem 1rem;
        background: linear-gradient(100deg, #6545ed 0%, #287fe9 100%);
        box-shadow: 0 8px 18px rgba(75,83,210,.22);
        transition: all .2s ease;
    }

    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 23px rgba(75,83,210,.30);
        color: white;
    }

    [data-testid="stAlert"] {
        border-radius: 13px;
    }

    @media (max-width: 800px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }
        .hero {
            padding: 1.4rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 4. LOAD DATA AND MODEL
# ---------------------------------------------------------
@st.cache_data
def load_housing_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def load_model(path: str) -> dict:
    bundle = joblib.load(path)
    if not isinstance(bundle, dict):
        raise TypeError("The saved model bundle must be a dictionary.")

    missing_keys = {"model", "columns"}.difference(bundle)
    if missing_keys:
        raise KeyError(
            f"The saved model bundle is missing: {', '.join(sorted(missing_keys))}"
        )
    return bundle


if not DATA_PATH.is_file():
    st.error(f"Could not find the housing dataset: {DATA_PATH.name}")
    st.stop()

housing = load_housing_data(str(DATA_PATH))

required_columns = {
    "median_house_value",
    "ocean_proximity",
    "longitude",
    "latitude",
    "median_income",
}
if not required_columns.issubset(housing.columns):
    st.error("The housing.csv file does not have the expected California housing columns.")
    st.stop()


# ---------------------------------------------------------
# 5. SIDEBAR NAVIGATION
#    Price Prediction is intentionally FIRST.
# ---------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand">🏡 HomeScope</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="brand-sub">CALIFORNIA HOUSING INTELLIGENCE</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    st.write("")

    page = st.radio(
        "NAVIGATION",
        ["Price Prediction", "Overview"],
        label_visibility="visible",
    )

    st.divider()
    st.markdown("**ABOUT HOMESCOPE**")
    st.markdown(
        "Explore California housing patterns and estimate a neighborhood's "
        "median home value with a saved machine-learning model."
    )
    st.write("")
    st.markdown(
        """
        <div class="sidebar-note">
            <b>✦ MODEL STATUS</b><br>
            Gradient Boosting<br>
            <span style="color:#bfc8f3;">Saved model connected when the model file is available.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# 6. HERO HEADER
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">HOMESCOPE • PROPERTY INTELLIGENCE</div>
        <h1>California Housing<br>Predictor</h1>
        <p>
            Discover neighborhood insights, explore California housing trends,
            and estimate median home values with machine learning.
        </p>
        <span class="hero-pill">✦ SMART PROPERTY ANALYTICS</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 7. PRICE PREDICTION PAGE (FIRST IN NAVIGATION)
# ---------------------------------------------------------
if page == "Price Prediction":
    st.markdown(
        '<div class="section-heading">Estimate a neighborhood</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">Enter census-area details to generate a home-value estimate.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-bar">✦ &nbsp; PRICE PREDICTION</div>',
        unsafe_allow_html=True,
    )

    with st.form("prediction_form"):
        st.markdown("#### 📍 Location")
        location_cols = st.columns(2)

        with location_cols[0]:
            longitude = st.number_input(
                "Longitude",
                min_value=-180.0,
                max_value=180.0,
                value=-122.23,
                step=0.01,
                format="%.2f",
            )

        with location_cols[1]:
            latitude = st.number_input(
                "Latitude",
                min_value=-90.0,
                max_value=90.0,
                value=37.88,
                step=0.01,
                format="%.2f",
            )

        st.divider()
        st.markdown("#### 🏠 Property details")
        home_cols = st.columns(4)

        with home_cols[0]:
            housing_median_age = st.number_input(
                "Housing median age",
                min_value=0.0,
                value=20.0,
                step=1.0,
            )

        with home_cols[1]:
            total_rooms = st.number_input(
                "Total rooms",
                min_value=0.0,
                value=2000.0,
                step=100.0,
            )

        with home_cols[2]:
            total_bedrooms = st.number_input(
                "Total bedrooms",
                min_value=0.0,
                value=400.0,
                step=25.0,
            )

        with home_cols[3]:
            median_income = st.number_input(
                "Median income (in $10,000s)",
                min_value=0.0,
                value=4.0,
                step=0.1,
            )

        st.divider()
        st.markdown("#### 👥 Neighborhood")
        neighborhood_cols = st.columns(3)

        with neighborhood_cols[0]:
            population = st.number_input(
                "Population",
                min_value=0.0,
                value=1000.0,
                step=100.0,
            )

        with neighborhood_cols[1]:
            households = st.number_input(
                "Households",
                min_value=0.0,
                value=350.0,
                step=25.0,
            )

        with neighborhood_cols[2]:
            ocean_proximity = st.selectbox(
                "Ocean proximity",
                OCEAN_CATEGORIES,
            )

        st.write("")
        submitted = st.form_submit_button(
            "✦  PREDICT HOME VALUE",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if total_rooms <= 0:
            st.error("Total rooms must be greater than zero.")
        elif households <= 0:
            st.error("Households must be greater than zero.")
        elif not MODEL_PATH.is_file():
            st.error(f"Could not find the trained model: {MODEL_PATH.name}")
        else:
            rooms_per_household = total_rooms / households
            bedrooms_per_room = total_bedrooms / total_rooms
            population_per_household = population / households

            raw_features = {
                "longitude": longitude,
                "latitude": latitude,
                "housing_median_age": housing_median_age,
                "total_rooms": total_rooms,
                "total_bedrooms": total_bedrooms,
                "population": population,
                "households": households,
                "median_income": median_income,
                "ocean_proximity": ocean_proximity,
            }
            raw_input = pd.DataFrame([raw_features])

            try:
                bundle = load_model(str(MODEL_PATH))
                model_input = pd.get_dummies(
                    raw_input,
                    columns=["ocean_proximity"],
                    dtype=int,
                ).reindex(columns=bundle["columns"], fill_value=0)
                predicted_value = float(bundle["model"].predict(model_input)[0])

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-label">YOUR ESTIMATED MEDIAN HOME VALUE</div>
                        <div class="result-value">${predicted_value:,.0f}</div>
                        <div class="result-note">
                            Generated by your saved Gradient Boosting model.
                            This is a model estimate, not a guaranteed market price.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("#### Neighborhood profile")
                ratio_cols = st.columns(3)
                ratio_cols[0].metric(
                    "Rooms per household",
                    f"{rooms_per_household:.2f}",
                )
                ratio_cols[1].metric(
                    "Bedrooms per room",
                    f"{bedrooms_per_room:.2%}",
                )
                ratio_cols[2].metric(
                    "People per household",
                    f"{population_per_household:.2f}",
                )

                st.caption(
                    "Inputs are one-hot encoded and aligned to the saved model's "
                    "training columns. No scaling is applied."
                )

            except Exception as error:
                st.error(f"Prediction could not be completed: {error}")


# ---------------------------------------------------------
# 8. OVERVIEW PAGE (SECOND IN NAVIGATION)
# ---------------------------------------------------------
else:
    st.markdown(
        '<div class="section-heading">California market overview</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">Explore real census-area data with interactive market charts.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-bar">MARKET OVERVIEW</div>',
        unsafe_allow_html=True,
    )

    zone_options = sorted(housing["ocean_proximity"].dropna().unique().tolist())
    filter_col, info_col = st.columns([1, 2])
    with filter_col:
        selected_zones = st.multiselect(
            "Ocean proximity",
            options=zone_options,
            default=zone_options,
            help="Choose one or more areas to filter the dashboard.",
        )

    overview = housing[housing["ocean_proximity"].isin(selected_zones)].copy()
    if overview.empty:
        st.info("Choose at least one ocean-proximity area to view the dashboard.")
        st.stop()

    with info_col:
        st.caption(
            f"Showing {len(overview):,} of {len(housing):,} census-area records."
        )

    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Census areas", f"{len(overview):,}")
    kpi_cols[1].metric(
        "Median home value",
        f"${overview['median_house_value'].median():,.0f}",
    )
    kpi_cols[2].metric(
        "Median income",
        f"${overview['median_income'].median() * 10_000:,.0f}",
    )
    kpi_cols[3].metric(
        "Median housing age",
        f"{overview['housing_median_age'].median():.0f} years",
    )

    chart_config = {"displayModeBar": False, "scrollZoom": False}
    chart_left, chart_right = st.columns(2, gap="large")
    with chart_left:
        st.markdown("#### Home value distribution")
        distribution = px.histogram(
            overview,
            x="median_house_value",
            nbins=36,
            color_discrete_sequence=["#6847f5"],
            labels={
                "median_house_value": "Median home value (USD)",
                "count": "Census areas",
            },
            template="plotly_white",
        )
        distribution.update_traces(
            marker_line_color="white",
            marker_line_width=1,
            hovertemplate="Home value: $%{x:,.0f}<br>Areas: %{y:,}<extra></extra>",
        )
        distribution.update_layout(
            height=360,
            margin=dict(l=12, r=12, t=18, b=12),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,.55)",
            xaxis=dict(
                title_text="Median home value (USD)",
                tickprefix="$",
                separatethousands=True,
                title_font=dict(color="#354065", size=13),
                tickfont=dict(color="#56617e"),
            ),
            yaxis=dict(
                title_text="Number of census areas",
                title_font=dict(color="#354065", size=13),
                tickfont=dict(color="#56617e"),
            ),
        )
        st.plotly_chart(distribution, use_container_width=True, config=chart_config)

    with chart_right:
        st.markdown("#### Median value by ocean proximity")
        zone_medians = (
            overview.groupby("ocean_proximity", observed=True)["median_house_value"]
            .median()
            .sort_values()
            .rename("Median home value")
            .reset_index()
        )
        zone_chart = px.bar(
            zone_medians,
            x="Median home value",
            y="ocean_proximity",
            orientation="h",
            text="Median home value",
            color="Median home value",
            color_continuous_scale=["#8e7bfa", "#287fe9"],
            labels={
                "ocean_proximity": "Ocean proximity",
                "Median home value": "Median home value (USD)",
            },
            template="plotly_white",
        )
        zone_chart.update_traces(
            texttemplate="$%{text:,.0f}",
            textposition="outside",
            hovertemplate="%{y}<br>Median: $%{x:,.0f}<extra></extra>",
        )
        zone_chart.update_layout(
            height=360,
            margin=dict(l=12, r=35, t=18, b=12),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,.55)",
            showlegend=False,
            coloraxis_showscale=False,
            xaxis=dict(
                title_text="Median home value (USD)",
                tickprefix="$",
                separatethousands=True,
                title_font=dict(color="#354065", size=13),
                tickfont=dict(color="#56617e"),
            ),
            yaxis=dict(
                title_text="Ocean proximity",
                title_font=dict(color="#354065", size=13),
                tickfont=dict(color="#56617e"),
            ),
        )
        st.plotly_chart(zone_chart, use_container_width=True, config=chart_config)

    chart_left, chart_right = st.columns(2, gap="large")
    with chart_left:
        st.markdown("#### Income and home value")
        scatter_data = overview.dropna(
            subset=["median_income", "median_house_value", "ocean_proximity"]
        ).sample(min(2500, len(overview)), random_state=42)
        income_chart = px.scatter(
            scatter_data,
            x="median_income",
            y="median_house_value",
            color="ocean_proximity",
            opacity=0.65,
            color_discrete_sequence=["#6847f5", "#268cff", "#20a890", "#f0a34a", "#d66aa8"],
            labels={
                "median_income": "Median income (in $10,000s)",
                "median_house_value": "Median home value (USD)",
                "ocean_proximity": "Ocean proximity",
            },
            template="plotly_white",
        )
        income_chart.update_traces(
            marker=dict(size=7),
            hovertemplate="Income: %{x:.1f}<br>Home value: $%{y:,.0f}<extra></extra>",
        )
        income_chart.update_layout(
            height=390,
            margin=dict(l=12, r=12, t=18, b=12),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,.55)",
            legend_title_text="Ocean proximity",
            xaxis=dict(
                title_text="Median income (in $10,000s)",
                title_font=dict(color="#354065", size=13),
                tickfont=dict(color="#56617e"),
            ),
            yaxis=dict(
                title_text="Median home value (USD)",
                tickprefix="$",
                separatethousands=True,
                title_font=dict(color="#354065", size=13),
                tickfont=dict(color="#56617e"),
            ),
        )
        st.plotly_chart(income_chart, use_container_width=True, config=chart_config)

    with chart_right:
        st.markdown("#### California neighborhood map")
        map_data = overview.dropna(
            subset=["longitude", "latitude", "median_house_value", "population"]
        ).sample(min(2500, len(overview)), random_state=17)
        map_chart = px.scatter(
            map_data,
            x="longitude",
            y="latitude",
            color="median_house_value",
            size="population",
            size_max=16,
            opacity=0.68,
            color_continuous_scale=["#63c7e8", "#4265da", "#7d43bd", "#ed9e55"],
            labels={
                "longitude": "Longitude",
                "latitude": "Latitude",
                "median_house_value": "Median home value (USD)",
                "population": "Population",
            },
            hover_data={"population": ":,", "longitude": ":.2f", "latitude": ":.2f"},
            template="plotly_white",
        )
        map_chart.update_layout(
            height=390,
            margin=dict(l=12, r=12, t=18, b=12),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,.55)",
            coloraxis_colorbar=dict(title="Home value", tickprefix="$"),
            xaxis=dict(
                title_text="Longitude",
                showgrid=False,
                title_font=dict(color="#354065", size=13),
                tickfont=dict(color="#56617e"),
            ),
            yaxis=dict(
                title_text="Latitude",
                showgrid=False,
                scaleanchor="x",
                scaleratio=1,
                title_font=dict(color="#354065", size=13),
                tickfont=dict(color="#56617e"),
            ),
        )
        st.plotly_chart(map_chart, use_container_width=True, config=chart_config)

    st.caption(
        "Charts use the selected census-area records. Map points are sampled "
        "for faster rendering; estimates are dataset insights, not live listings."
    )
