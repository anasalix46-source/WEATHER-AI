
import streamlit as st
import pandas as pd
import pickle
import json
import urllib.request
from datetime import date, timedelta
import sklearn

st.set_page_config(
    page_title="WeatherCast AI",
    page_icon="🌤️",
    layout="wide"
)

st.title("🌤️ WeatherCast AI")
st.subheader("AI-Based Weather Prediction System")

st.write(
    "Select a city to estimate its next-day average temperature "
    "using a Machine Learning model."
)

# LOAD TRAINED MODEL

@st.cache_resource
def load_model():

    with open("model.pkl", "rb") as file:
        data = pickle.load(file)

    return data

try:

    model_data = load_model()
    st.write("Installed Scikit-learn Version:", sklearn.__version__)
    model = model_data["model"]
    scaler = model_data["scaler"]
    features = model_data["features"]
    model_name = model_data["model_name"]

    if sklearn.__version__ != model_data["sklearn_version"]:
        st.error(
            "Scikit-learn version does not match the trained model."
        )
        st.stop()

except Exception as e:

    st.error("Model could not be loaded.")
    st.write(str(e))
    st.stop()


# CITY INFORMATION

cities = {
    "Rawalpindi": {
        "id": 0,
        "latitude": 33.56766,
        "longitude": 73.048325
    },

    "Islamabad": {
        "id": 1,
        "latitude": 33.63796,
        "longitude": 73.0273
    },

    "Lahore": {
        "id": 2,
        "latitude": 31.528997,
        "longitude": 74.38995
    }
}

selected_city = st.selectbox(
    "Select City",
    list(cities.keys())
)

# FETCH LATEST AVAILABLE HISTORICAL WEATHER DATA

if st.button("Predict Weather"):

    try:

        city_info = cities[selected_city]

        latitude = city_info["latitude"]
        longitude = city_info["longitude"]
        city_id = city_info["id"]

        # Historical archive data can have a publication delay.
        end_date = date.today() - timedelta(days=6)

        start_date = date(2017, 1, 1)

        daily_variables = (
            "temperature_2m_mean,"
            "temperature_2m_max,"
            "temperature_2m_min,"
            "relative_humidity_2m_mean,"
            "precipitation_sum,"
            "wind_speed_10m_max,"
            "cloud_cover_mean,"
            "pressure_msl_mean"
        )

        url = (
            "https://archive-api.open-meteo.com/v1/archive?"
            f"latitude={latitude}"
            f"&longitude={longitude}"
            f"&start_date={start_date}"
            f"&end_date={end_date}"
            f"&daily={daily_variables}"
            "&timezone=Asia%2FKarachi"
        )

        with st.spinner("Fetching weather data..."):

            request = urllib.request.Request(
                url,
                headers={"User-Agent": "WeatherCastAI"}
            )

            with urllib.request.urlopen(
                request,
                timeout=30
            ) as response:

                api_data = json.loads(
                    response.read().decode("utf-8")
                )

        if "daily" not in api_data:

            st.error("Weather data is not available.")
            st.stop()

        weather_df = pd.DataFrame(api_data["daily"])

        weather_df = weather_df.rename(columns={
            "temperature_2m_mean":
                "temperature_2m_mean (°C)",

            "temperature_2m_max":
                "temperature_2m_max (°C)",

            "temperature_2m_min":
                "temperature_2m_min (°C)",

            "relative_humidity_2m_mean":
                "relative_humidity_2m_mean (%)",

            "precipitation_sum":
                "precipitation_sum (mm)",

            "wind_speed_10m_max":
                "wind_speed_10m_max (km/h)",

            "cloud_cover_mean":
                "cloud_cover_mean (%)",

            "pressure_msl_mean":
                "pressure_msl_mean (hPa)"
        })

        weather_df["time"] = pd.to_datetime(
            weather_df["time"]
        )

        weather_df = weather_df.dropna(
            subset=[
                "temperature_2m_mean (°C)",
                "temperature_2m_max (°C)",
                "temperature_2m_min (°C)",
                "relative_humidity_2m_mean (%)",
                "precipitation_sum (mm)",
                "wind_speed_10m_max (km/h)",
                "cloud_cover_mean (%)",
                "pressure_msl_mean (hPa)"
            ]
        )

        if weather_df.empty:

            st.error("No complete weather records were found.")
            st.stop()

        latest = weather_df.iloc[-1]

        # PREPARE MODEL INPUT

        input_data = pd.DataFrame(
            [[
                city_id,
                latest["temperature_2m_mean (°C)"],
                latest["temperature_2m_max (°C)"],
                latest["temperature_2m_min (°C)"],
                latest["relative_humidity_2m_mean (%)"],
                latest["precipitation_sum (mm)"],
                latest["wind_speed_10m_max (km/h)"],
                latest["cloud_cover_mean (%)"],
                latest["pressure_msl_mean (hPa)"]
            ]],
            columns=features
        )

        scaled_input = scaler.transform(input_data)

        prediction = model.predict(scaled_input)[0]

        prediction_date = (
            latest["time"] + pd.Timedelta(days=1)
        )

        # DISPLAY RESULTS

        st.success("Prediction Generated Successfully!")

        st.write("### 📍", selected_city)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Estimated Average Temperature",
            f"{prediction:.2f} °C"
        )

        col2.metric(
            "Latest Recorded Temperature",
            f"{latest['temperature_2m_mean (°C)']:.2f} °C"
        )

        col3.metric(
            "Prediction Date",
            prediction_date.strftime("%d %b %Y")
        )

        st.write("### Latest Available Weather Data")

        st.write(
            "Data recorded on:",
            latest["time"].strftime("%d %b %Y")
        )

        st.dataframe(
            weather_df.tail(7).set_index("time"),
            use_container_width=True
        )

        st.write("### Recent Temperature Trend")

        chart_data = weather_df[
            ["time", "temperature_2m_mean (°C)"]
        ].tail(7).set_index("time")

        st.line_chart(chart_data)

        st.info(
            "This is a Machine Learning estimate based on "
            "the latest available historical weather record. "
            "It is not an official weather forecast. "
            "Historical archive data may be delayed."
        )

        st.caption(
            f"Model Used: {model_name}"
        )

    except Exception as e:

        st.error("Unable to generate prediction.")
        st.write(str(e))

st.divider()

st.caption("WeatherCast AI | Machine Learning Project")
