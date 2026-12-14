
import streamlit as st
import pandas as pd
import pickle
import json
import urllib.request
import urllib.parse
from datetime import datetime
from zoneinfo import ZoneInfo
import sklearn

st.set_page_config(
    page_title="WeatherCast AI",
    page_icon="🌤️",
    layout="wide"
)

st.title("🌤️ WeatherCast AI")
st.subheader("AI-Based Weather Prediction System")

st.write(
    "Get updated weather conditions and estimate "
    "the next-day average temperature using Machine Learning."
)

# LOAD TRAINED MODEL

@st.cache_resource
def load_model():

    with open("model.pkl", "rb") as file:
        data = pickle.load(file)

    return data


try:

    model_data = load_model()

    st.write(
        "Installed Scikit-learn Version:",
        sklearn.__version__
    )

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


# FETCH UPDATED WEATHER DATA

@st.cache_data(ttl=900)
def fetch_weather(url):

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "WeatherCastAI"}
    )

    with urllib.request.urlopen(
        request,
        timeout=30
    ) as response:

        return json.loads(
            response.read().decode("utf-8")
        )


# WEATHER CODE DESCRIPTION

def weather_description(code):

    descriptions = {
        0: "Clear Sky",
        1: "Mainly Clear",
        2: "Partly Cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Depositing Rime Fog",
        51: "Light Drizzle",
        53: "Moderate Drizzle",
        55: "Dense Drizzle",
        61: "Light Rain",
        63: "Moderate Rain",
        65: "Heavy Rain",
        71: "Light Snow",
        73: "Moderate Snow",
        75: "Heavy Snow",
        80: "Rain Showers",
        81: "Moderate Rain Showers",
        82: "Heavy Rain Showers",
        95: "Thunderstorm",
        96: "Thunderstorm with Hail",
        99: "Heavy Thunderstorm"
    }

    return descriptions.get(code, "Unknown Conditions")


# PREDICTION

if st.button("Predict Weather"):

    try:

        city_info = cities[selected_city]

        latitude = city_info["latitude"]
        longitude = city_info["longitude"]
        city_id = city_info["id"]

        today = datetime.now(
            ZoneInfo("Asia/Karachi")
        ).date()

        tomorrow = today + pd.Timedelta(days=1)

        daily_variables = (
            "temperature_2m_mean,"
            "temperature_2m_max,"
            "temperature_2m_min,"
            "relative_humidity_2m_mean,"
            "precipitation_sum,"
            "wind_speed_10m_max,"
            "cloud_cover_mean,"
            "pressure_msl_mean,"
            "weather_code"
        )

        parameters = {
            "latitude": latitude,
            "longitude": longitude,
            "daily": daily_variables,
            "current": (
                "temperature_2m,"
                "relative_humidity_2m,"
                "apparent_temperature,"
                "precipitation,"
                "wind_speed_10m,"
                "cloud_cover,"
                "pressure_msl,"
                "weather_code"
            ),
            "forecast_days": 2,
            "timezone": "Asia/Karachi"
        }

        url = (
            "https://api.open-meteo.com/v1/forecast?"
            + urllib.parse.urlencode(parameters)
        )

        with st.spinner(
            "Fetching latest weather information..."
        ):

            api_data = fetch_weather(url)

        if "daily" not in api_data or "current" not in api_data:

            st.error("Weather data is not available.")
            st.stop()

        # CURRENT WEATHER

        current = api_data["current"]

        # DAILY FORECAST DATA

        weather_df = pd.DataFrame(
            api_data["daily"]
        )

        weather_df["time"] = pd.to_datetime(
            weather_df["time"]
        )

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

        required_columns = [
            "temperature_2m_mean (°C)",
            "temperature_2m_max (°C)",
            "temperature_2m_min (°C)",
            "relative_humidity_2m_mean (%)",
            "precipitation_sum (mm)",
            "wind_speed_10m_max (km/h)",
            "cloud_cover_mean (%)",
            "pressure_msl_mean (hPa)"
        ]

        weather_df = weather_df.dropna(
            subset=required_columns
        )

        # GET TODAY'S WEATHER RECORD

        today_data = weather_df[
            weather_df["time"].dt.date == today
        ]

        if today_data.empty:

            st.error(
                "Today's complete weather data is not available."
            )
            st.stop()

        latest = today_data.iloc[0]

        # PREPARE ML INPUT

        input_values = [[

            city_id,

            latest["temperature_2m_mean (°C)"],

            latest["temperature_2m_max (°C)"],

            latest["temperature_2m_min (°C)"],

            latest["relative_humidity_2m_mean (%)"],

            latest["precipitation_sum (mm)"],

            latest["wind_speed_10m_max (km/h)"],

            latest["cloud_cover_mean (%)"],

            latest["pressure_msl_mean (hPa)"]

        ]]

        if len(features) != len(input_values[0]):

            st.error(
                "Model feature count does not match the input data."
            )
            st.stop()

        input_data = pd.DataFrame(
            input_values,
            columns=features
        )

        scaled_input = scaler.transform(
            input_data
        )

        prediction = model.predict(
            scaled_input
        )[0]

        # GET OFFICIAL API FORECAST

        tomorrow_data = weather_df[
            weather_df["time"].dt.date == tomorrow
        ]

        if tomorrow_data.empty:

            st.error(
                "Tomorrow's official forecast is unavailable."
            )
            st.stop()

        official_forecast = tomorrow_data.iloc[0]

        # DISPLAY RESULTS

        st.success(
            "Latest Weather Data Retrieved Successfully!"
        )

        st.write("## 📍", selected_city)

        st.caption(
            "Live conditions and updated weather forecast"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Current Temperature",
            f"{current['temperature_2m']} °C"
        )

        col2.metric(
            "Humidity",
            f"{current['relative_humidity_2m']}%"
        )

        col3.metric(
            "Current Conditions",
            weather_description(
                current["weather_code"]
            )
        )

        st.divider()

        st.write("## 🤖 Machine Learning Prediction")

        col1, col2 = st.columns(2)

        col1.metric(
            "ML Predicted Temperature",
            f"{prediction:.2f} °C"
        )

        col2.metric(
            "Prediction Date",
            tomorrow.strftime("%d %b %Y")
        )

        st.write("## 🌤️ Official Weather Forecast")

        st.metric(
            "Official Forecast Average Temperature",
            f"{official_forecast['temperature_2m_mean (°C)']:.2f} °C"
        )

        st.write("### Tomorrow's Weather Details")

        st.write(
            "Maximum Temperature:",
            f"{official_forecast['temperature_2m_max (°C)']} °C"
        )

        st.write(
            "Minimum Temperature:",
            f"{official_forecast['temperature_2m_min (°C)']} °C"
        )

        st.write(
            "Weather Condition:",
            weather_description(
                int(official_forecast["weather_code"])
            )
        )

        st.write(
            "Expected Precipitation:",
            f"{official_forecast['precipitation_sum (mm)']} mm"
        )

        st.divider()

        st.write("## 📊 Recent Weather Information")

        st.dataframe(
            weather_df,
            use_container_width=True
        )

        chart_data = weather_df[
            [
                "time",
                "temperature_2m_mean (°C)"
            ]
        ].set_index("time")

        st.write("### Temperature Trend")

        st.line_chart(chart_data)

        st.info(
            "The ML result is an estimate generated by your "
            "trained model using today's weather data. "
            "The official forecast is provided separately "
            "by Open-Meteo. These two values may differ."
        )

        st.caption(
            f"Model Used: {model_name}"
        )

        st.caption(
            f"Data Updated: {current['time']} (Pakistan Time)"
        )

        st.caption(
            "Weather Data Source: Open-Meteo Forecast API"
        )

    except Exception as e:

        st.error("Unable to generate prediction.")
        st.write(str(e))


st.divider()

st.caption(
    "WeatherCast AI | Machine Learning Project"
)


    
       
