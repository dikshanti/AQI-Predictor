# app.py
import os, time, requests, joblib, pandas as pd, streamlit as st

# ==============================
# CONFIG
# ==============================
st.set_page_config(page_title="Air Quality (Live)", page_icon="🌍", layout="wide")
API_KEY = os.getenv("OPENWEATHER_API_KEY", "cee394c8dcbaf8ef526f274fa7200d7e")  # <-- set this!

# Your trained pipeline (preprocessor + RandomForest) saved under sklearn 1.7.0
MODEL_PATH = "aqi_model_pipeline.joblib"  # make sure this exists (saved with 1.7.0)
model = joblib.load(MODEL_PATH)

# Cities to show as default cards
MAJOR_CITIES = ["Delhi", "Mumbai", "Bengaluru", "Kolkata", "Chennai", "Hyderabad", "Pune", "Ahmedabad"]

GEO_URL = "https://api.openweathermap.org/geo/1.0/direct"
AIR_URL = "https://api.openweathermap.org/data/2.5/air_pollution"

# ==============================
# UTILITIES
# ==============================
@st.cache_data(show_spinner=False, ttl=300)
def geocode_city(city: str):
    r = requests.get(GEO_URL, params={"q": city, "limit": 1, "appid": API_KEY}, timeout=15)
    r.raise_for_status()
    data = r.json()
    if not data:
        return None
    return {"lat": data[0]["lat"], "lon": data[0]["lon"], "name": data[0].get("name", city), "country": data[0].get("country", "")}

@st.cache_data(show_spinner=False, ttl=180)
def fetch_air(lat: float, lon: float):
    r = requests.get(AIR_URL, params={"lat": lat, "lon": lon, "appid": API_KEY}, timeout=15)
    r.raise_for_status()
    data = r.json()
    if "list" not in data or not data["list"]:
        return None
    comp = data["list"][0]["components"]
    # OpenWeather components typical keys:
    # co, no, no2, o3, so2, pm2_5, pm10, nh3 (μg/m3)
    return comp

def make_model_row(lat, lon, components: dict):
    # Derive the features your pipeline expects:
    # ['Latitude','Longitude','Pollutant','Min','Max','Predominant Parameter']
    # We'll define Pollutant as PM2.5 (common reference) and Predominant as the max component key.
    values = list(components.values())
    feature_row = {
        "Latitude": float(lat),
        "Longitude": float(lon),
        "Pollutant": "PM2.5",  # categorical placeholder
        "Min": float(min(values)),
        "Max": float(max(values)),
        "Predominant Parameter": max(components, key=components.get)  # categorical
    }
    return pd.DataFrame([feature_row])

def predict_aqi(lat, lon, components):
    df = make_model_row(lat, lon, components)
    return float(model.predict(df)[0])

def aqi_bucket(aqi):
    # For UI coloring (US AQI scale)
    if aqi <= 50:   return ("Good", "#22c55e")
    if aqi <= 100:  return ("Moderate", "#eab308")
    if aqi <= 150:  return ("Unhealthy for Sensitive", "#f97316")
    if aqi <= 200:  return ("Unhealthy", "#ef4444")
    if aqi <= 300:  return ("Very Unhealthy", "#8b5cf6")
    return ("Hazardous", "#7f1d1d")

# ==============================
# STYLES
# ==============================
st.markdown("""
<style>
:root { --card-bg:#111827; --card-border:#1f2937; --muted:#9ca3af; }
div[data-testid="stMetricValue"] { font-size: 28px; }
.card {
  padding:16px;border-radius:18px;background:var(--card-bg);
  border:1px solid var(--card-border); box-shadow: 0 10px 18px rgba(0,0,0,.25);
}
.badge { padding:4px 10px;border-radius:999px;font-size:12px;color:white; }
.poll { display:flex;align-items:center;justify-content:space-between;margin:6px 0;padding:10px;border-radius:12px;background:#0b1220;border:1px solid #1f2937;}
.small { color:var(--muted); font-size:12px; }
.header {
  display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;
}
</style>
""", unsafe_allow_html=True)

# ==============================
# HEADER
# ==============================
st.title("Real-Time Air Quality (Live)")
st.caption("Enter any city")

# ==============================
# SEARCH BAR
# ==============================
with st.container():
    c1, c2 = st.columns([4,1])
    with c1:
        city_query = st.text_input("Search city", value="", placeholder="e.g., Mumbai, Delhi, Bengaluru…")
    with c2:
        go = st.button("Get AQI")

# ==============================
# SEARCH RESULT (if any)
# ==============================
def city_card(city_name):
    info = geocode_city(city_name)
    if not info:
        st.error(f"City not found: {city_name}")
        return
    comp = fetch_air(info["lat"], info["lon"])
    if not comp:
        st.error(f"No air data for {city_name}")
        return
    pred = predict_aqi(info["lat"], info["lon"], comp)
    tag, color = aqi_bucket(pred)

    # main card
    st.markdown(f"""
    <div class="card">
      <div class="header">
        <div>
          <div style="font-size:20px;font-weight:700;">{info['name']}, {info['country']}</div>
          <div class="small">lat {info['lat']:.2f}, lon {info['lon']:.2f}</div>
        </div>
        <div class="badge" style="background:{color}">{tag}</div>
      </div>
      <div style="display:flex;gap:20px;align-items:center;flex-wrap:wrap;">
        <div style="font-size:56px;font-weight:800;line-height:1"> {pred:.0f} </div>
        <div class="small">Predicted AQI<br>(model)</div>
      </div>
    """, unsafe_allow_html=True)

    # pollutants grid
    grid_cols = st.columns(3)
    keys = ["pm2_5","pm10","o3","no2","so2","co","nh3","no"]
    labels = {
        "pm2_5":"PM2.5 (μg/m³)","pm10":"PM10 (μg/m³)","o3":"O₃ (μg/m³)","no2":"NO₂ (μg/m³)",
        "so2":"SO₂ (μg/m³)","co":"CO (μg/m³)","nh3":"NH₃ (μg/m³)","no":"NO (μg/m³)"
    }
    for i,k in enumerate(keys):
        with grid_cols[i%3]:
            st.markdown(f"""
            <div class="poll">
              <div>{labels[k]}</div>
              <div style="font-weight:700">{comp.get(k, 0):.2f}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)  # close main .card

if go and city_query.strip():
    city_card(city_query.strip())

# ==============================
# MAJOR CITIES STRIP
# ==============================
st.subheader("Major Cities (Live)")

if "selected_city" not in st.session_state:
    st.session_state.selected_city = None

for row in range(0, len(MAJOR_CITIES), 4):
    cols = st.columns(4)
    for i, city in enumerate(MAJOR_CITIES[row:row+4]):
        with cols[i]:
            try:
                info = geocode_city(city)
                if not info:
                    st.info(f"{city}: not found")
                    continue
                comp = fetch_air(info["lat"], info["lon"])
                if not comp:
                    st.info(f"{city}: no data")
                    continue
                pred = predict_aqi(info["lat"], info["lon"], comp)
                tag, color = aqi_bucket(pred)

                # clickable button (sets selected_city)
                if st.button(city, key=f"btn_{city}"):
                    st.session_state.selected_city = city

                # simple mini card
                st.markdown(f"""
                <div class="card" style="cursor:pointer;">
                  <div style="display:flex;justify-content:space-between;align-items:center;">
                    <div style="font-weight:700">{info['name']}</div>
                    <div class="badge" style="background:{color}">{tag}</div>
                  </div>
                  <div style="font-size:34px;font-weight:800;margin-top:4px;">{pred:.0f}</div>
                </div>
                """, unsafe_allow_html=True)

            except Exception as e:
                st.warning(f"{city}: {e}")
            time.sleep(0.15)

# show clicked city's full card (like search)
if st.session_state.selected_city:
    st.markdown("---")
    city_card(st.session_state.selected_city)

