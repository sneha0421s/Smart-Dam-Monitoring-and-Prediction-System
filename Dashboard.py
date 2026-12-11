import streamlit as st
import firebase_admin
from firebase_admin import credentials, db
from pathlib import Path
import pandas as pd
import math
from datetime import datetime, timedelta


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="DAMGUARD | Smart Dam Monitoring",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# FIREBASE CONNECTION
# =========================================================

@st.cache_resource
def initialize_firebase():

    service_account_path = (
        Path(__file__).parent / "firebase_service_account.json"
    )

    if not service_account_path.exists():
        raise FileNotFoundError(
            "firebase_service_account.json was not found."
        )

    if not firebase_admin._apps:

        cred = credentials.Certificate(
            str(service_account_path)
        )

        firebase_admin.initialize_app(
            cred,
            {
                "databaseURL": (
                    "https://damguard-9ce2d-default-rtdb."
                    "asia-southeast1.firebasedatabase.app"
                )
            }
        )

    return db.reference("/smart_dam")


def get_firebase_data():

    try:
        reference = initialize_firebase()
        data = reference.get()

        if isinstance(data, dict):
            return data

        return {}

    except Exception as e:
        st.error(f"Firebase connection error: {e}")
        return None


# =========================================================
# SEND COMMANDS TO FIREBASE
# =========================================================

def set_firebase_command(command, value):

    try:

        reference = initialize_firebase()

        reference.child("commands").child(command).set(value)

        return True

    except Exception as e:

        st.error(f"Could not send Firebase command: {e}")

        return False


# =========================================================
# SAFE VALUE CONVERSION
# =========================================================

def safe_float(value):

    try:

        if value is None or isinstance(value, bool):
            return None

        number = float(value)

        if number < 0:
            return None

        return number

    except (ValueError, TypeError):
        return None


def safe_bool(value):

    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)):
        return value != 0

    if isinstance(value, str):

        normalized = value.strip().lower()

        if normalized in ("true", "1", "on", "yes"):
            return True

        if normalized in ("false", "0", "off", "no"):
            return False

    return None


def safe_gate_state(value):

    if not isinstance(value, str):
        return "unknown"

    normalized = value.strip().lower()

    if normalized == "open":
        return "open"

    if normalized == "closed":
        return "closed"

    return "unknown"


# =========================================================
# TINYML HISTORY AND EVALUATION HELPERS
# =========================================================

def parse_timestamp(value):

    if value is None:
        return None

    try:

        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(value)

        timestamp_text = str(value).strip()

        if not timestamp_text:
            return None

        try:
            return datetime.fromisoformat(
                timestamp_text.replace("Z", "+00:00")
            )

        except ValueError:
            pass

        try:
            return datetime.strptime(
                timestamp_text,
                "%Y-%m-%d %H:%M:%S"
            )

        except ValueError:
            pass

        try:
            return datetime.fromtimestamp(
                float(timestamp_text)
            )

        except ValueError:
            return None

    except (ValueError, TypeError, OverflowError, OSError):
        return None


def prepare_history(history_data):

    records = []

    if isinstance(history_data, dict):

        history_items = history_data.items()

    elif isinstance(history_data, list):

        history_items = enumerate(history_data)

    else:

        history_items = []

    for record_id, record in history_items:

        if not isinstance(record, dict):
            continue

        timestamp = parse_timestamp(
            record.get("timestamp")
        )

        actual_level = safe_float(
            record.get("actual_level_cm")
        )

        inflow = safe_float(
            record.get("inflow_lpm")
        )

        predicted_level = safe_float(
            record.get("predicted_level_cm")
        )

        horizon = safe_float(
            record.get("prediction_horizon_seconds")
        )

        records.append({
            "record_id": str(record_id),
            "timestamp": timestamp,
            "actual_level_cm": actual_level,
            "inflow_lpm": inflow,
            "predicted_level_cm": predicted_level,
            "prediction_horizon_seconds": (
                horizon if horizon is not None else 30.0
            ),
        })

    df = pd.DataFrame(records)

    if df.empty:
        return df

    df = df.dropna(subset=["timestamp"])

    if df.empty:
        return df

    df = df.sort_values("timestamp").reset_index(drop=True)

    return df


def evaluate_predictions(history_df):

    if history_df.empty:
        return pd.DataFrame()

    actual_records = history_df.dropna(
        subset=["timestamp", "actual_level_cm"]
    )

    prediction_records = history_df.dropna(
        subset=[
            "timestamp",
            "predicted_level_cm",
            "prediction_horizon_seconds",
        ]
    )

    matched_records = []

    for _, prediction in prediction_records.iterrows():

        prediction_time = prediction["timestamp"]

        horizon = prediction["prediction_horizon_seconds"]

        target_time = prediction_time + timedelta(
            seconds=float(horizon)
        )

        possible_actuals = actual_records.copy()

        if possible_actuals.empty:
            continue

        possible_actuals["time_difference"] = (
            possible_actuals["timestamp"] - target_time
        ).abs().dt.total_seconds()

        closest_index = possible_actuals[
            "time_difference"
        ].idxmin()

        closest_actual = possible_actuals.loc[
            closest_index
        ]

        # History is uploaded every 10 seconds.
        # Accept an actual reading within 7 seconds
        # of the prediction's target time.

        if closest_actual["time_difference"] <= 7:

            matched_records.append({
                "prediction_time": prediction_time,
                "target_time": target_time,
                "actual_time": closest_actual["timestamp"],
                "predicted_level_cm": prediction[
                    "predicted_level_cm"
                ],
                "actual_level_cm": closest_actual[
                    "actual_level_cm"
                ],
                "prediction_error_cm": (
                    closest_actual["actual_level_cm"]
                    - prediction["predicted_level_cm"]
                ),
                "absolute_error_cm": abs(
                    closest_actual["actual_level_cm"]
                    - prediction["predicted_level_cm"]
                ),
            })

    return pd.DataFrame(matched_records)


def calculate_mae(evaluation_df):

    if evaluation_df.empty:
        return None

    return evaluation_df["absolute_error_cm"].mean()


def calculate_rmse(evaluation_df):

    if evaluation_df.empty:
        return None

    squared_errors = (
        evaluation_df["prediction_error_cm"] ** 2
    )

    return math.sqrt(squared_errors.mean())


# =========================================================
# SESSION STATE
# =========================================================

defaults = {
    "page": "Dashboard",
    "warning_threshold": 10.0,
    "critical_threshold": 11.0,
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    .stApp {
        background-color: #F5F7FB;
        color: #172B4D;
    }

    .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E5EAF1;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.25rem;
    }

    [data-testid="stSidebar"] .stButton > button {
        width: 100%;
        min-height: 46px;
        border-radius: 8px;
        border: 1px solid transparent;
        text-align: left;
        padding: 0.65rem 1rem;
        font-weight: 500;
        font-size: 14px;
        transition: 0.2s ease;
    }

    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background-color: #EAF2FF;
        color: #1D4ED8;
        border: 1px solid #D5E4FF;
    }

    [data-testid="stSidebar"] .stButton > button[kind="secondary"] {
        background-color: transparent;
        color: #475569;
    }

    [data-testid="stSidebar"] .stButton > button:hover {
        background-color: #F0F5FC;
        border-color: #D5E4FF;
        color: #1D4ED8;
    }

    .sidebar-brand-icon {
        width: 48px;
        height: 48px;
        min-width: 48px;
        background: #EAF2FF;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 27px;
    }

    .sidebar-brand-name {
        color: #173B70;
        font-size: 21px;
        font-weight: 800;
        letter-spacing: 0.8px;
        line-height: 1.2;
        white-space: nowrap;
    }

    .sidebar-brand-subtitle {
        color: #8492A6;
        font-size: 9px;
        font-weight: 600;
        letter-spacing: 0.8px;
        margin-top: 5px;
        white-space: nowrap;
    }

    .nav-heading {
        font-size: 11px;
        color: #94A3B8;
        font-weight: 700;
        letter-spacing: 1.2px;
        margin: 8px 0 12px 4px;
    }

    .page-title {
        font-size: 29px;
        font-weight: 750;
        color: #173B70;
        margin-bottom: 3px;
    }

    .page-subtitle {
        font-size: 14px;
        color: #8290A5;
        margin-bottom: 22px;
    }

    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E5EAF1;
        border-radius: 12px;
        padding: 19px 20px;
        min-height: 125px;
        box-shadow: 0 2px 7px rgba(15, 23, 42, 0.025);
    }

    .metric-label {
        color: #718096;
        font-size: 13px;
        font-weight: 600;
        margin-bottom: 13px;
    }

    .metric-value {
        color: #173B70;
        font-size: 27px;
        font-weight: 750;
    }

    .metric-unit {
        color: #8794A8;
        font-size: 13px;
        font-weight: 500;
    }

    .section-title {
        color: #173B70;
        font-size: 17px;
        font-weight: 700;
        margin-top: 10px;
        margin-bottom: 12px;
    }

    .muted {
        color: #8794A8;
        font-size: 12px;
    }

    .sidebar-footer {
        border-top: 1px solid #E8EDF3;
        padding-top: 15px;
        color: #94A3B8;
        font-size: 11px;
    }

    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def navigate(page):
    st.session_state.page = page


def page_header(title, subtitle):

    st.markdown(
        f'<div class="page-title">{title}</div>'
        f'<div class="page-subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def section(title):

    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True,
    )


def metric_card(label, value, unit=""):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">
                {value}
                <span class="metric-unit">{unit}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def water_condition(current, predicted):

    available_values = [
        value for value in (current, predicted)
        if value is not None
    ]

    if not available_values:
        return "AWAITING DATA"

    highest_level = max(available_values)

    if highest_level >= st.session_state.critical_threshold:
        return "CRITICAL"

    if highest_level >= st.session_state.warning_threshold:
        return "WARNING"

    return "NORMAL"


def status_display(status):

    if status == "CRITICAL":
        st.error("CRITICAL")

    elif status == "WARNING":
        st.warning("WARNING")

    elif status == "NORMAL":
        st.success("NORMAL")

    else:
        st.info("AWAITING DATA")


# =========================================================
# HARDWARE CONTROL FUNCTION
# =========================================================

def equipment_control(
    title,
    description,
    command_key,
    actual_state,
    commands,
):

    with st.container(border=True):

        col1, col2 = st.columns([2, 1])

        with col1:

            st.markdown(f"**{title}**")
            st.caption(description)

        with col2:

            # Desired state requested through Firebase

            desired_state = safe_bool(
                commands.get(command_key)
            )

            if desired_state is True:
                button_label = "Turn OFF"

            else:
                button_label = "Turn ON"

            if st.button(
                button_label,
                key=f"control_{command_key}",
                use_container_width=True,
            ):

                new_state = (
                    desired_state is not True
                )

                if set_firebase_command(
                    command_key,
                    new_state
                ):

                    st.success("Command sent to Firebase.")

                    st.rerun()

            # Actual state reported by ESP8266

            if actual_state is True:

                st.success("Device reports: ON")

            elif actual_state is False:

                st.info("Device reports: OFF")

            else:

                st.warning("Device status unavailable")


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    # LOGO - HTML RENDERING CORRECTION

    st.html("""
    <div style="
        display:flex;
        align-items:center;
        gap:13px;
        padding:8px 4px 18px 4px;
        width:100%;
    ">
        <div class="sidebar-brand-icon">
            🛡️
        </div>

        <div>
            <div class="sidebar-brand-name">
                DAMGUARD
            </div>

            <div class="sidebar-brand-subtitle">
                SMART DAM MONITORING
            </div>
        </div>
    </div>
    """)

    st.divider()

    st.markdown(
        '<div class="nav-heading">NAVIGATION</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div style="height:5vh;"></div>',
        unsafe_allow_html=True,
    )

    pages = [
        ("Dashboard", "▦   Dashboard"),
        ("Analytics", "▥   Analytics"),
        ("Alerts & Control", "◉   Alerts & Control"),
        ("Settings", "⚙   Settings"),
    ]

    for page_name, label in pages:

        st.button(
            label,
            key=f"navigation_{page_name}",
            type=(
                "primary"
                if st.session_state.page == page_name
                else "secondary"
            ),
            use_container_width=True,
            on_click=navigate,
            args=(page_name,),
        )

    st.markdown(
        '<div style="height:5vh;"></div>',
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown(
        """
        <div class="nav-heading">DEVICE</div>

        <div style="font-weight:650; color:#334155;">
            NodeMCU ESP8266
        </div>

        <div class="muted">
            Smart Dam Controller
        </div>

        <div class="sidebar-footer">
            DAMGUARD Monitoring System<br>
            IoT-Based Smart Dam Project
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# MAIN CONTENT WITH AUTOMATIC REFRESH
# =========================================================

@st.fragment(run_every="1s")
def main_content():

    # -----------------------------------------------------
    # GET LATEST FIREBASE DATA
    # This runs again every 1 second.
    # -----------------------------------------------------

    firebase_data = get_firebase_data()

    if firebase_data is None:

        st.error(
            "Unable to retrieve the latest Firebase data. "
            "Check your internet connection and Firebase connection."
        )

        return

    sensors = firebase_data.get("sensors") or {}
    device = firebase_data.get("device") or {}
    commands = firebase_data.get("commands") or {}

    if not isinstance(sensors, dict):
        sensors = {}

    if not isinstance(device, dict):
        device = {}

    if not isinstance(commands, dict):
        commands = {}

    # -----------------------------------------------------
    # SENSOR VALUES
    # -----------------------------------------------------

    current_level = safe_float(
        sensors.get("upstream_level_cm")
    )

    current_inflow = safe_float(
        sensors.get("current_inflow_lpm")
    )

    # -----------------------------------------------------
    # TINYML PREDICTION
    # -----------------------------------------------------

    prediction_data = firebase_data.get("prediction") or {}

    if not isinstance(prediction_data, dict):
        prediction_data = {}

    predicted_level = safe_float(
        prediction_data.get("predicted_level_cm")
    )

    prediction_horizon = safe_float(
        prediction_data.get("prediction_horizon_seconds")
    )

    prediction_time = prediction_data.get(
        "prediction_time"
    )

    # -----------------------------------------------------
    # HISTORY DATA
    # -----------------------------------------------------

    history_data = firebase_data.get("history") or {}

    history_df = prepare_history(history_data)

    evaluation_df = evaluate_predictions(history_df)

    # -----------------------------------------------------
    # DEVICE CONNECTION STATUS
    # -----------------------------------------------------

    device_status = str(
        device.get("status", "unknown")
    ).strip().lower()

    # -----------------------------------------------------
    # ACTUAL HARDWARE STATES REPORTED BY ESP8266
    # -----------------------------------------------------

    gate_status = safe_gate_state(
        device.get("gate_state")
    )

    buzzer_status = safe_bool(
        device.get("buzzer_state")
    )

    green_led_status = safe_bool(
        device.get("green_led_state")
    )

    red_led_status = safe_bool(
        device.get("red_led_state")
    )

    # -----------------------------------------------------
    # WATER CONDITION
    # -----------------------------------------------------

    condition = water_condition(
        current_level,
        predicted_level,
    )

    # =====================================================
    # DASHBOARD PAGE
    # =====================================================

    if st.session_state.page == "Dashboard":

        page_header(
            "Dashboard",
            "Real-time overview of dam water level and system condition.",
        )

        if device_status == "online":

            st.success("ESP8266 Device: ONLINE")

        else:

            st.warning(
                "ESP8266 Device: OFFLINE or STATUS UNKNOWN"
            )

        col1, col2, col3 = st.columns(3)

        with col1:

            metric_card(
                "Upstream Water Level",
                (
                    f"{current_level:.2f}"
                    if current_level is not None
                    else "--"
                ),
                "cm",
            )

        with col2:

            metric_card(
                "Predicted Level (30 sec)",
                (
                    f"{predicted_level:.2f}"
                    if predicted_level is not None
                    else "--"
                ),
                "cm",
            )

        with col3:

            metric_card(
                "Current Inflow",
                (
                    f"{current_inflow:.2f}"
                    if current_inflow is not None
                    else "--"
                ),
                "L/min",
            )

        st.write("")

        col1, col2 = st.columns([1.2, 1])

        with col1:

            with st.container(border=True):

                section("Current Condition")

                st.caption(
                    "Based on current and predicted water level"
                )

                status_display(condition)

        with col2:

            with st.container(border=True):

                section("Water Level Thresholds")

                st.markdown(
                    f"**Warning Level:** "
                    f"{st.session_state.warning_threshold:.1f} cm"
                )

                st.markdown(
                    f"**Critical Level:** "
                    f"{st.session_state.critical_threshold:.1f} cm"
                )

        st.write("")

        with st.container(border=True):

            section("Water Level Trend")

            if not history_df.empty:

                chart_data = history_df[
                    ["timestamp", "actual_level_cm"]
                ].dropna()

                if not chart_data.empty:

                    chart_data = chart_data.set_index(
                        "timestamp"
                    )

                    st.line_chart(
                        chart_data,
                        y="actual_level_cm",
                        x_label="Time",
                        y_label="Water Level (cm)",
                        use_container_width=True,
                    )

                else:

                    st.info(
                        "No valid historical water-level readings are available yet."
                    )

            else:

                st.info(
                    "Historical water-level readings will appear "
                    "after the ESP8266 uploads records to Firebase."
                )

        with st.container(border=True):

            section("TinyML Prediction Information")

            if predicted_level is not None:

                st.success(
                    f"Latest predicted upstream level: "
                    f"{predicted_level:.2f} cm"
                )

                st.caption(
                    f"Prediction horizon: "
                    f"{prediction_horizon if prediction_horizon is not None else 30:.0f} seconds"
                )

                if prediction_time:

                    st.caption(
                        f"Prediction timestamp: {prediction_time}"
                    )

            else:

                st.warning(
                    "Waiting for a valid TinyML prediction from the ESP8266."
                )

    # =====================================================
    # ANALYTICS PAGE
    # =====================================================

    elif st.session_state.page == "Analytics":

        page_header(
            "Analytics",
            "Historical measurements and water-level prediction analysis.",
        )

        total_records = len(history_df)

        matched_predictions = len(evaluation_df)

        mae = calculate_mae(evaluation_df)

        rmse = calculate_rmse(evaluation_df)

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            metric_card(
                "Historical Records",
                str(total_records),
                "records",
            )

        with col2:

            metric_card(
                "Matched Predictions",
                str(matched_predictions),
                "records",
            )

        with col3:

            metric_card(
                "Mean Absolute Error",
                (
                    f"{mae:.2f}"
                    if mae is not None
                    else "--"
                ),
                "cm",
            )

        with col4:

            metric_card(
                "Root Mean Squared Error",
                (
                    f"{rmse:.2f}"
                    if rmse is not None
                    else "--"
                ),
                "cm",
            )

        st.write("")

        with st.container(border=True):

            section("Water Level History")

            if not history_df.empty:

                water_chart = history_df[
                    ["timestamp", "actual_level_cm"]
                ].dropna()

                if not water_chart.empty:

                    water_chart = water_chart.set_index(
                        "timestamp"
                    )

                    st.line_chart(
                        water_chart,
                        y="actual_level_cm",
                        x_label="Time",
                        y_label="Water Level (cm)",
                        use_container_width=True,
                    )

                else:

                    st.info(
                        "No valid water-level records are available."
                    )

            else:

                st.info(
                    "Historical water-level data will appear "
                    "after Firebase history integration."
                )

        with st.container(border=True):

            section("Inflow History")

            if not history_df.empty:

                inflow_chart = history_df[
                    ["timestamp", "inflow_lpm"]
                ].dropna()

                if not inflow_chart.empty:

                    inflow_chart = inflow_chart.set_index(
                        "timestamp"
                    )

                    st.line_chart(
                        inflow_chart,
                        y="inflow_lpm",
                        x_label="Time",
                        y_label="Inflow (L/min)",
                        use_container_width=True,
                    )

                else:

                    st.info(
                        "No valid inflow records are available."
                    )

            else:

                st.info(
                    "Historical inflow data will appear "
                    "after Firebase history integration."
                )

        with st.container(border=True):

            section("Actual vs Predicted Water Level")

            if not evaluation_df.empty:

                comparison_chart = evaluation_df[
                    [
                        "actual_time",
                        "actual_level_cm",
                        "target_time",
                        "predicted_level_cm",
                    ]
                ].copy()

                actual_chart = comparison_chart[
                    ["actual_time", "actual_level_cm"]
                ].rename(
                    columns={
                        "actual_time": "timestamp",
                        "actual_level_cm": "Actual Water Level",
                    }
                ).set_index("timestamp")

                predicted_chart = comparison_chart[
                    ["target_time", "predicted_level_cm"]
                ].rename(
                    columns={
                        "target_time": "timestamp",
                        "predicted_level_cm": "Predicted Water Level",
                    }
                ).set_index("timestamp")

                combined_chart = actual_chart.join(
                    predicted_chart,
                    how="outer",
                ).sort_index()

                st.line_chart(
                    combined_chart,
                    x_label="Time",
                    y_label="Water Level (cm)",
                    use_container_width=True,
                )

                st.caption(
                    "Predicted values are plotted at their target time "
                    "(prediction time + 30 seconds), not at the time "
                    "the prediction was generated."
                )

            else:

                st.info(
                    "Prediction comparison will appear after Firebase "
                    "contains predictions with matching actual readings "
                    "approximately 30 seconds later."
                )

        with st.container(border=True):

            section("Prediction Evaluation")

            if not evaluation_df.empty:

                st.markdown(
                    f"**Matched prediction records:** "
                    f"{len(evaluation_df)}"
                )

                st.markdown(
                    f"**Mean Absolute Error (MAE):** "
                    f"{mae:.3f} cm"
                )

                st.markdown(
                    f"**Root Mean Squared Error (RMSE):** "
                    f"{rmse:.3f} cm"
                )

                st.caption(
                    "MAE and RMSE are calculated by comparing each "
                    "prediction with an actual water-level reading "
                    "near its future target time."
                )

                st.dataframe(
                    evaluation_df[
                        [
                            "prediction_time",
                            "target_time",
                            "actual_time",
                            "predicted_level_cm",
                            "actual_level_cm",
                            "absolute_error_cm",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

            else:

                st.info(
                    "Not enough matching prediction and actual readings "
                    "are available to calculate MAE and RMSE yet."
                )

    # =====================================================
    # ALERTS AND CONTROL PAGE
    # =====================================================

    elif st.session_state.page == "Alerts & Control":

        page_header(
            "Alerts & Control",
            "Monitor warning conditions and manually operate system equipment.",
        )

        # -------------------------------------------------
        # REFRESH BUTTON
        # -------------------------------------------------

        if st.button(
            "Refresh Device Status",
            key="refresh_device_status",
        ):

            st.rerun()

        # -------------------------------------------------
        # ALERT STATUS
        # -------------------------------------------------

        with st.container(border=True):

            section("Alert Status")

            st.caption(
                "Based on current and predicted water level"
            )

            status_display(condition)

            st.write("")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Current Water Level",
                    (
                        f"{current_level:.2f} cm"
                        if current_level is not None
                        else "--"
                    ),
                )

            with col2:

                st.metric(
                    "Predicted Water Level",
                    (
                        f"{predicted_level:.2f} cm"
                        if predicted_level is not None
                        else "--"
                    ),
                )

            st.caption(
                "A warning or critical condition is displayed if either "
                "the current or predicted level reaches its threshold. "
                "This status does not automatically operate the gate, "
                "buzzer, or LEDs."
            )

        st.write("")

        # =================================================
        # DAM GATE CONTROL
        # =================================================

        section("Dam Gate Control")

        with st.container(border=True):

            col1, col2 = st.columns([2, 1])

            with col1:

                st.markdown("**Gate Operation**")

                st.caption(
                    "Manual operation of the physical dam gate"
                )

            with col2:

                # Requested gate state from Firebase

                gate_command = safe_bool(
                    commands.get("gate_open")
                )

                if gate_command is True:
                    gate_label = "CLOSE GATE"

                else:
                    gate_label = "OPEN GATE"

                if st.button(
                    gate_label,
                    key="gate_control",
                    use_container_width=True,
                ):

                    new_gate_state = (
                        gate_command is not True
                    )

                    if set_firebase_command(
                        "gate_open",
                        new_gate_state
                    ):

                        st.success(
                            "Gate command sent to Firebase."
                        )

                        st.rerun()

                # Actual gate state reported by ESP8266

                if gate_status == "open":

                    st.success(
                        "Device reports: GATE OPEN"
                    )

                elif gate_status == "closed":

                    st.info(
                        "Device reports: GATE CLOSED"
                    )

                else:

                    st.warning(
                        "Gate status unavailable"
                    )

        st.write("")

        # =================================================
        # WARNING EQUIPMENT
        # =================================================

        section("Warning Equipment")

        col1, col2 = st.columns(2)

        with col1:

            equipment_control(
                "Buzzer",
                "Audible warning indicator",
                "buzzer_on",
                buzzer_status,
                commands,
            )

            equipment_control(
                "Green LED",
                "Normal condition indicator",
                "green_led_on",
                green_led_status,
                commands,
            )

        with col2:

            equipment_control(
                "Red LED",
                "Warning indicator",
                "red_led_on",
                red_led_status,
                commands,
            )

        st.caption(
            "Commands are sent through Firebase to the ESP8266. "
            "Displayed equipment states are reported by the device. "
            "The dashboard automatically refreshes every 1 second."
        )

        st.write("")

        with st.container(border=True):

            section("Alert History")

            if not history_df.empty:

                alert_records = []

                for _, record in history_df.iterrows():

                    record_condition = water_condition(
                        record["actual_level_cm"],
                        record["predicted_level_cm"],
                    )

                    if record_condition != "NORMAL":

                        alert_records.append({
                            "Time": record["timestamp"],
                            "Actual Level (cm)": record[
                                "actual_level_cm"
                            ],
                            "Predicted Level (cm)": record[
                                "predicted_level_cm"
                            ],
                            "Condition": record_condition,
                        })

                if alert_records:

                    st.dataframe(
                        pd.DataFrame(alert_records).sort_values(
                            "Time",
                            ascending=False,
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

                else:

                    st.success(
                        "No warning or critical conditions found "
                        "in the available historical records."
                    )

            else:

                st.info(
                    "Alert history will appear after Firebase "
                    "history records are available."
                )

    # =====================================================
    # SETTINGS PAGE
    # =====================================================

    elif st.session_state.page == "Settings":

        page_header(
            "Settings",
            "Configure the water-level thresholds used for condition monitoring.",
        )

        with st.container(border=True):

            section("Water Level Thresholds")

            st.caption(
                "These values are provisional and should be verified "
                "after sensor calibration."
            )

            warning = st.number_input(
                "Warning Threshold (cm)",
                min_value=0.0,
                max_value=13.0,
                value=float(
                    st.session_state.warning_threshold
                ),
                step=0.5,
                key="warning_threshold_input",
            )

            critical = st.number_input(
                "Critical Threshold (cm)",
                min_value=0.0,
                max_value=13.0,
                value=float(
                    st.session_state.critical_threshold
                ),
                step=0.5,
                key="critical_threshold_input",
            )

            if st.button(
                "Save Thresholds",
                type="primary",
                key="save_thresholds",
            ):

                if warning >= critical:

                    st.error(
                        "Critical threshold must be higher "
                        "than the warning threshold."
                    )

                else:

                    st.session_state.warning_threshold = warning

                    st.session_state.critical_threshold = critical

                    st.success(
                        "Thresholds updated successfully."
                    )

                    st.rerun()

        st.write("")

        with st.container(border=True):

            section("System Information")

            st.markdown("**System Name:** DAMGUARD")

            st.markdown("**Controller:** NodeMCU ESP8266")

            st.markdown("**Monitoring:** Upstream Water Level")

            st.markdown(
                "**Prediction:** 30-second Water-Level Forecast"
            )

            st.markdown("**Gate Operation:** Manual Control")


# =========================================================
# RUN MAIN CONTENT
# =========================================================

main_content()
