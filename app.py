import math
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import streamlit as st

st.set_page_config(
    page_title="FoodBridge AI — Smart Donor Matching & Pickup Logistics",
    page_icon="🥗",
    layout="wide",
)

base_dir = os.path.dirname(os.path.abspath(__file__))
match_model_path = os.path.join(base_dir, "models", "best_foodbridge_model.pkl")
pickup_model_path = os.path.join(base_dir, "models", "best_pickup_model.pkl")
featured_path = os.path.join(
    base_dir, "data", "processed", "featured_matching.csv"
)

pickup_candidates = [
    os.path.join(base_dir, "data", "processed", "cleaned_ngo_pickups.csv"),
    r"C:\Users\iswar\data\processed\cleaned_ngo_pickups.csv",
]
pickup_data_path = next((p for p in pickup_candidates if os.path.exists(p)), None)


@st.cache_resource
def load_model(path):
  if not os.path.exists(path):
    return None
  return joblib.load(path)


@st.cache_resource
def get_shelf_life_rf_model():
  """
    Random Forest Regressor to predict remaining safe food shelf life (in hours).
    Features: [food_code, cooked_hours_ago, shelf_life_hours, storage_code]
    storage_code: 0 = Standard/Unchilled, 1 = Insulated/Controlled
    """
  X_train = np.array(
      [
          # Cooked Meals (0)
          [0, 0.5, 6.0, 0],
          [0, 1.5, 6.0, 0],
          [0, 3.0, 6.0, 0],
          [0, 4.5, 6.0, 0],
          [0, 1.5, 6.0, 1],
          [0, 3.0, 8.0, 1],
          [0, 5.0, 8.0, 1],
          # Bakery & Snacks (1)
          [1, 1.0, 14.0, 0],
          [1, 4.0, 14.0, 0],
          [1, 8.0, 14.0, 0],
          [1, 11.0, 14.0, 0],
          [1, 4.0, 18.0, 1],
          [1, 10.0, 18.0, 1],
          # Raw Produce (2)
          [2, 1.0, 16.0, 0],
          [2, 5.0, 16.0, 0],
          [2, 10.0, 16.0, 0],
          [2, 4.0, 22.0, 1],
          [2, 12.0, 22.0, 1],
          # Packaged Food (3)
          [3, 1.0, 20.0, 0],
          [3, 6.0, 20.0, 0],
          [3, 12.0, 20.0, 0],
          [3, 4.0, 24.0, 1],
          [3, 10.0, 24.0, 1],
      ],
      dtype=float,
  )

  y_train = np.array(
      [
          5.4,
          4.4,
          2.9,
          1.5,
          5.2,
          4.8,
          2.8,
          12.8,
          9.8,
          5.8,
          3.0,
          13.5,
          7.8,
          14.8,
          10.8,
          5.8,
          17.5,
          9.8,
          18.8,
          13.8,
          7.8,
          19.5,
          13.5,
      ],
      dtype=float,
  )

  rf = RandomForestRegressor(
      n_estimators=150,
      max_depth=8,
      random_state=42,
  )
  rf.fit(X_train, y_train)
  return rf


def predict_remaining_shelf_life_rf(
    food_type: str, cooked_hours: float, shelf_life_hours: float, veh_flag: int
) -> float:
  food_lower = str(food_type).lower()
  if "bakery" in food_lower or "snack" in food_lower:
    food_code = 1.0
  elif "raw" in food_lower or "produce" in food_lower:
    food_code = 2.0
  elif "pack" in food_lower:
    food_code = 3.0
  else:
    food_code = 0.0

  storage_code = 1.0 if int(veh_flag) == 1 else 0.0
  model = get_shelf_life_rf_model()
  x_input = np.array(
      [[food_code, float(cooked_hours), float(shelf_life_hours), storage_code]],
      dtype=float,
  )
  raw_pred = float(model.predict(x_input)[0])
  capped = max(0.2, min(18.0, min(raw_pred, float(shelf_life_hours))))
  return round(capped, 1)


@st.cache_data
def load_csv(path):
  if path is None or not os.path.exists(path):
    return None
  return pd.read_csv(path)


@st.cache_data
def compute_area_match_rate(df):
  if (
      df is None
      or "area" not in df.columns
      or "matched_success" not in df.columns
  ):
    return None
  grouped = (
      df.groupby("area", as_index=True)["matched_success"]
      .mean()
      .mul(100)
      .round(2)
      .sort_values(ascending=False)
  )
  return grouped.rename("Match Success Rate (%)")


TOWN_SUBAREAS = {
    "Bhimavaram": {
        "1st Town": (0.0, 0.0),
        "2nd Town": (2.2, 1.4),
        "Balusumudi": (-2.0, 1.8),
        "Collectorate Area": (1.5, -2.1),
        "Rayalam / Bypass": (3.8, -1.2),
    },
    "Eluru": {
        "1st Town / Powerpet": (0.0, 0.0),
        "2nd Town / NR Pet": (2.0, 1.5),
        "Sanivarapupeta": (-2.4, 1.2),
        "Ashok Nagar": (1.8, -2.0),
        "Tangellamudi": (-1.6, -2.2),
    },
    "Rajahmundry": {
        "Main Road / 1st Town": (0.0, 0.0),
        "Danavaipeta": (2.3, 1.6),
        "Kambala Cheruvu": (-1.9, 2.0),
        "Morampudi": (3.5, -1.8),
        "Gokavaram Bus Stand": (-2.2, -1.5),
    },
    "Narasapuram": {
        "1st Town": (0.0, 0.0),
        "2nd Town": (1.8, 1.3),
        "Rustumbada": (-2.1, 1.5),
        "Palakol Road": (2.6, -1.7),
    },
    "Kakinada": {
        "Bhanugudi Junction": (0.0, 0.0),
        "Sarpavaram": (3.2, 2.0),
        "Jagannaickpur": (-2.0, 1.4),
        "Vakalapudi": (4.0, -2.2),
    },
    "Tadepalligudem": {
        "1st Town / Market": (0.0, 0.0),
        "2nd Town": (1.9, 1.4),
        "Prathipadu Road": (-2.2, 1.6),
        "Bypass Junction": (2.8, -1.5),
    },
    "Tanuku": {
        "1st Town": (0.0, 0.0),
        "2nd Town": (1.7, 1.2),
        "Sajjapuram": (-2.0, 1.5),
        "Velpur Road": (2.4, -1.4),
    },
    "Palakollu": {
        "1st Town": (0.0, 0.0),
        "2nd Town": (1.8, 1.1),
        "Poolapalli": (-2.1, 1.6),
        "Veeravasaram Road": (2.5, -1.6),
    },
}


def get_subareas_for_town(town_name):
  if town_name in TOWN_SUBAREAS:
    return TOWN_SUBAREAS[town_name]
  return {
      "Central / 1st Zone": (0.0, 0.0),
      "North / 2nd Zone": (2.0, 1.5),
      "South / Outer Zone": (-2.0, -1.8),
  }


def calc_distance_km(pt1, pt2, road_factor=1.25):
  dx = pt1[0] - pt2[0]
  dy = pt1[1] - pt2[1]
  straight_km = math.hypot(dx, dy)
  return round(max(0.8, straight_km * road_factor), 1)


def render_no_transport_action(
    town,
    subarea,
    best_ngo_name,
    best_dist_km,
    best_travel_min,
    buffer_hr,
    leftover_meals,
    backup_ngo_name=None,
):
  if buffer_hr <= 1.0:
    action = (
        f"Urgent Dispatch Required — only {buffer_hr:.2f} hr buffer left"
        f" for {best_dist_km} km (~{best_travel_min} min) from {subarea},"
        f" {town}."
    )
  elif best_dist_km <= 4.0:
    action = (
        f"Local Short-Range Drop — {best_dist_km} km (~{best_travel_min} min)"
        f" from {subarea} to {best_ngo_name} with {buffer_hr:.2f} hr buffer."
    )
  else:
    action = (
        f"Pickup Request Flagged — {best_dist_km} km (~{best_travel_min} min)"
        f" from {subarea} to {best_ngo_name} ({buffer_hr:.2f} hr buffer"
        " available)."
    )

  if leftover_meals > 0 and backup_ngo_name:
    action += f" Route remaining {leftover_meals} meals to {backup_ngo_name}."

  st.warning(f"**No Transport Action:** {action}")


@st.cache_data
def build_ngo_locations(df):
  base_ngos = [
      {
          "ngo_name": "Annapurna Seva Samithi",
          "pos": (1.1, 0.8),
          "capacity": 240,
          "pickup_rate": 0.86,
      },
      {
          "ngo_name": "Ananda Old Age Home",
          "pos": (-1.4, 1.2),
          "capacity": 180,
          "pickup_rate": 0.82,
      },
      {
          "ngo_name": "Akshaya Food Trust",
          "pos": (2.6, -1.3),
          "capacity": 450,
          "pickup_rate": 0.79,
      },
      {
          "ngo_name": "Helping Hands Foundation",
          "pos": (-2.5, -1.6),
          "capacity": 200,
          "pickup_rate": 0.75,
      },
  ]
  if df is None or "ngo_name" not in df.columns:
    return base_ngos

  ngo_names = sorted(df["ngo_name"].dropna().unique().tolist())
  result = []
  for idx, ngo in enumerate(ngo_names[:6]):
    grp = df[df["ngo_name"] == ngo]
    avg_cap = (
        float(grp["ngo_capacity_meals"].mean())
        if "ngo_capacity_meals" in grp.columns
        else 240.0
    )
    avg_rate = (
        float(grp["past_pickup_rate"].mean())
        if "past_pickup_rate" in grp.columns
        else 0.78
    )
    angle = (2 * math.pi * idx) / max(len(ngo_names[:6]), 1)
    radius = 1.8 + (idx % 3) * 1.4
    pos = (round(radius * math.cos(angle), 2), round(radius * math.sin(angle), 2))
    result.append({
        "ngo_name": str(ngo),
        "pos": pos,
        "capacity": max(50, int(round(avg_cap / 10.0) * 10)),
        "pickup_rate": round(float(np.clip(avg_rate, 0.1, 0.99)), 2),
    })
  return result if result else base_ngos


match_model = load_model(match_model_path)
pickup_model = load_model(pickup_model_path)
df_match = load_csv(featured_path)
df_pickup = load_csv(pickup_data_path)
area_match_chart = compute_area_match_rate(df_match)
ngo_locations = build_ngo_locations(df_match)

st.title("🥗 FoodBridge AI — Smart Donor Matching & Pickup Logistics")
st.caption(
    "NGOs post daily meal needs in advance — select your town, sub-area, food"
    " items, and donor transport availability to find the nearest best NGO."
)

default_towns = (
    sorted(df_match["area"].dropna().unique().tolist())
    if df_match is not None and "area" in df_match.columns
    else list(TOWN_SUBAREAS.keys())
)

default_foods = (
    sorted(df_match["food_type"].dropna().unique().tolist())
    if df_match is not None and "food_type" in df_match.columns
    else ["Cooked Meals", "Bakery & Snacks", "Raw Produce", "Packaged Food"]
)


def sync_tab1_to_tab2():
  st.session_state["p_town"] = st.session_state["m_town"]
  valid_subareas = list(
      get_subareas_for_town(st.session_state["m_town"]).keys()
  )
  st.session_state["p_subarea"] = (
      st.session_state["m_subarea"]
      if st.session_state["m_subarea"] in valid_subareas
      else valid_subareas[0]
  )
  st.session_state["p_food"] = st.session_state["m_food"]
  st.session_state["p_meals"] = st.session_state["m_meals"]
  st.session_state["p_rem_post"] = float(
      np.clip(st.session_state["m_rem"], 0.3, 18.0)
  )
  st.session_state["p_veh"] = st.session_state["m_veh"]


def apply_rf_shelf_life_to_state():
  food_val = st.session_state.get("m_food", default_foods[0])
  cooked_val = float(st.session_state.get("m_cooked", 1.5))
  shelf_val = float(st.session_state.get("m_shelf", 6.0))
  veh_val = int(st.session_state.get("m_veh", 1))

  rf_hrs = predict_remaining_shelf_life_rf(
      food_val, cooked_val, shelf_val, veh_val
  )
  st.session_state["rf_latest_hrs"] = rf_hrs

  if st.session_state.get("use_rf_shelf_life", True):
    st.session_state["m_rem"] = float(np.clip(rf_hrs, 0.2, 18.0))
    st.session_state["p_rem_post"] = float(np.clip(rf_hrs, 0.3, 18.0))


def on_tab1_change():
  apply_rf_shelf_life_to_state()
  sync_tab1_to_tab2()


if "p_town" not in st.session_state:
  st.session_state["p_town"] = default_towns[0]
if "p_subarea" not in st.session_state:
  st.session_state["p_subarea"] = list(
      get_subareas_for_town(st.session_state["p_town"]).keys()
  )[0]
if "p_food" not in st.session_state:
  st.session_state["p_food"] = default_foods[0]
if "p_meals" not in st.session_state:
  st.session_state["p_meals"] = 320
if "p_rem_post" not in st.session_state:
  st.session_state["p_rem_post"] = 4.5
if "p_veh" not in st.session_state:
  st.session_state["p_veh"] = 1
if "use_rf_shelf_life" not in st.session_state:
  st.session_state["use_rf_shelf_life"] = True
if "rf_latest_hrs" not in st.session_state:
  st.session_state["rf_latest_hrs"] = predict_remaining_shelf_life_rf(
      default_foods[0], 1.5, 6.0, 1
  )
if "m_rem" not in st.session_state:
  st.session_state["m_rem"] = float(
      np.clip(st.session_state["rf_latest_hrs"], 0.2, 18.0)
  )

tab1, tab2 = st.tabs([
    "🎯 Tab 1: Sub-Area NGO Matcher",
    "🚚 Tab 2: Delivery & Timing Predictor",
])

AVG_SPEED_KMPH = 25.0

# =========================================================
# TAB 1: SUB-AREA AWARE NGO MATCHER & CAPACITY ALLOCATION
# =========================================================
with tab1:
  if match_model is None:
    st.error(
        f"Matching model not found at `{match_model_path}`. Run `train_models.py`"
        " first."
    )
  else:
    left_in, right_out = st.columns([1, 1.45])

    with left_in:
      st.subheader("📍 Donor Location, Food & Transport")
      m_town = st.selectbox(
          "Town / City", default_towns, key="m_town", on_change=on_tab1_change
      )
      subarea_map = get_subareas_for_town(m_town)
      m_subarea = st.selectbox(
          "Sub-Area / Locality",
          list(subarea_map.keys()),
          key="m_subarea",
          on_change=on_tab1_change,
      )
      m_food = st.selectbox(
          "Food Items / Type",
          default_foods,
          key="m_food",
          on_change=on_tab1_change,
      )
      m_meals = st.slider(
          "Available Meals at Donor",
          10,
          1000,
          320,
          10,
          key="m_meals",
          on_change=on_tab1_change,
      )
      m_cooked = st.slider(
          "Cooked Hours Ago",
          0.0,
          12.0,
          1.5,
          0.5,
          key="m_cooked",
          on_change=on_tab1_change,
      )
      m_shelf = st.slider(
          "Shelf Life (Hours)",
          1.0,
          24.0,
          6.0,
          0.5,
          key="m_shelf",
          on_change=on_tab1_change,
      )
      m_veh = st.selectbox(
          "Donor Transport / Vehicle Available?",
          options=[1, 0],
          format_func=lambda x: (
              "Yes — Donor Can Transport"
              if x == 1
              else "No — Transport Needed"
          ),
          key="m_veh",
          on_change=on_tab1_change,
      )

      st.checkbox(
          "🌲 Auto-update Remaining Safe Hours via Random Forest",
          key="use_rf_shelf_life",
          on_change=on_tab1_change,
      )

      m_rem = st.slider(
          "Remaining Safe Hours",
          0.2,
          18.0,
          step=0.2,
          key="m_rem",
          on_change=sync_tab1_to_tab2,
      )
      st.caption(
          f"🌲 Random Forest predicted remaining shelf life:"
          f" **{st.session_state['rf_latest_hrs']:.1f} hrs**"
      )

    valid_p_subareas = list(
        get_subareas_for_town(st.session_state["p_town"]).keys()
    )
    if st.session_state["p_subarea"] not in valid_p_subareas:
      st.session_state["p_subarea"] = valid_p_subareas[0]

    origin_pt = subarea_map[m_subarea]

    ngo_calc_rows = []
    for ngo in ngo_locations:
      dist_km = calc_distance_km(origin_pt, ngo["pos"])
      travel_hr = dist_km / AVG_SPEED_KMPH
      travel_min = int(round(travel_hr * 60))
      time_after_travel_hr = round(m_rem - travel_hr, 2)

      cap_meals = max(int(ngo["capacity"]), 50)
      assigned_meals = min(m_meals, cap_meals)
      unallocated_meals = max(0, m_meals - assigned_meals)

      p_rate = ngo["pickup_rate"]
      cap_ratio = round(cap_meals / max(m_meals, 1), 4)
      urg_score = round(assigned_meals / max(m_rem, 0.2), 2)
      is_near = int(dist_km <= 6.0)
      is_safe = int(m_rem >= 2.0)
      log_ready = int((m_veh == 1) and (cap_ratio >= 0.8))

      ngo_calc_rows.append({
          "ngo_name": ngo["ngo_name"],
          "distance_km": dist_km,
          "travel_min": travel_min,
          "travel_hr": round(travel_hr, 2),
          "time_after_travel_hr": time_after_travel_hr,
          "ngo_capacity_meals": cap_meals,
          "assigned_meals": assigned_meals,
          "unallocated_meals": unallocated_meals,
          "past_pickup_rate": p_rate,
          "capacity_ratio": cap_ratio,
          "urgency_score": urg_score,
          "is_nearby": is_near,
          "is_safe_freshness": is_safe,
          "logistics_readiness": log_ready,
      })

    model_X = pd.DataFrame([
        {
            "area": m_town,
            "food_type": m_food,
            "quantity_meals": m_meals,
            "cooked_hours_ago": m_cooked,
            "shelf_life_hours": m_shelf,
            "remaining_hours": m_rem,
            "ngo_name": r["ngo_name"],
            "distance_km": r["distance_km"],
            "ngo_capacity_meals": r["ngo_capacity_meals"],
            "capacity_ratio": r["capacity_ratio"],
            "vehicle_available": m_veh,
            "past_pickup_rate": r["past_pickup_rate"],
            "urgency_score": r["urgency_score"],
            "is_nearby": r["is_nearby"],
            "is_safe_freshness": r["is_safe_freshness"],
            "logistics_readiness": r["logistics_readiness"],
        }
        for r in ngo_calc_rows
    ])

    probs = match_model.predict_proba(model_X)[:, 1]
    preds = match_model.predict(model_X)

    options_df = pd.DataFrame([
        {
            "NGO Name": r["ngo_name"],
            "Distance (km)": r["distance_km"],
            "Est. Travel": f"{r['travel_min']} min",
            "Capacity (Meals)": r["ngo_capacity_meals"],
            "Assigned (Meals)": r["assigned_meals"],
            "Leftover (Meals)": r["unallocated_meals"],
            "Match Prob (%)": round(float(probs[i]) * 100, 1),
            "_prob": float(probs[i]),
            "_pred": int(preds[i]),
            "_travel_min": r["travel_min"],
            "_buffer_hr": r["time_after_travel_hr"],
            "_assigned": r["assigned_meals"],
            "_leftover": r["unallocated_meals"],
            "_cap": r["ngo_capacity_meals"],
            "_composite": float(probs[i])
            + (0.08 if r["time_after_travel_hr"] > 0.5 else -0.15)
            - (0.01 * r["distance_km"]),
        }
        for i, r in enumerate(ngo_calc_rows)
    ])

    options_df = options_df.sort_values(
        by=["_composite", "_prob", "Distance (km)"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    options_df["Option Status"] = [
        "★ Best Option Suggested"
        if i == 0
        else ("Feasible Backup" if row["_buffer_hr"] > 0 else "Tight Time")
        for i, row in options_df.iterrows()
    ]

    best_opt = options_df.iloc[0]
    backup_ngo_name = (
        options_df.iloc[1]["NGO Name"] if len(options_df) > 1 else None
    )

    with right_out:
      st.subheader(f"🤖 Best Option from {m_town} — {m_subarea}")
      if best_opt["_leftover"] > 0:
        st.info(
            f"**Best Option Suggested:** `{best_opt['NGO Name']}`"
            f" (`{best_opt['Distance (km)']} km`, ~`{best_opt['Est. Travel']}`"
            f" from **{m_subarea}**) has need/capacity for"
            f" **`{best_opt['_assigned']}` meals** (out of `{m_meals}` total)."
            f" Remaining **`{best_opt['_leftover']}` meals** can go to"
            f" `{backup_ngo_name or 'a secondary NGO'}`."
        )
      else:
        st.success(
            f"**Best Option Suggested:** `{best_opt['NGO Name']}`"
            f" (`{best_opt['Distance (km)']} km`, ~`{best_opt['Est. Travel']}`"
            f" from **{m_subarea}**) can accept all **`{best_opt['_assigned']}`"
            f" meals** of `{m_food}`."
        )

      if m_veh == 0:
        render_no_transport_action(
            town=m_town,
            subarea=m_subarea,
            best_ngo_name=best_opt["NGO Name"],
            best_dist_km=best_opt["Distance (km)"],
            best_travel_min=best_opt["_travel_min"],
            buffer_hr=best_opt["_buffer_hr"],
            leftover_meals=best_opt["_leftover"],
            backup_ngo_name=backup_ngo_name,
        )

      st.metric(
          "Suggested NGO Match Probability",
          f"{best_opt['Match Prob (%)']:.1f}%",
          delta=(
              "High Match Likelihood"
              if best_opt["_pred"] == 1
              else "Low Match Likelihood"
          ),
      )
      st.progress(min(max(float(best_opt["_prob"]), 0.0), 1.0))

      st.markdown("---")
      s1, s2, s3, s4 = st.columns(4)
      s1.metric("NGO Capacity", f"{best_opt['_cap']} meals")
      s2.metric("Assigned Meals", f"{best_opt['_assigned']} meals")
      s3.metric("Leftover Meals", f"{best_opt['_leftover']} meals")
      s4.metric("Donor Transport", "Ready" if m_veh == 1 else "Needed")

    st.markdown(
        f"### 📋 NGO Options & Meal Allocation from **{m_subarea} ({m_town})**"
    )
    show_cols = [
        "NGO Name",
        "Distance (km)",
        "Est. Travel",
        "Capacity (Meals)",
        "Assigned (Meals)",
        "Leftover (Meals)",
        "Match Prob (%)",
        "Option Status",
    ]
    st.dataframe(options_df[show_cols], width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("📈 Matching & Distance Analytics")
    c_left, c_right = st.columns(2)

    with c_left:
      st.markdown(f"**NGO Match Probability from {m_subarea} (%)**")
      st.bar_chart(
          options_df.set_index("NGO Name")[["Match Prob (%)"]], width="stretch"
      )

    with c_right:
      st.markdown("**Historical Area-wise Match Success Rate (%)**")
      if area_match_chart is not None:
        st.bar_chart(area_match_chart, width="stretch")
      else:
        st.info("`featured_matching.csv` match rates unavailable.")

    if df_match is not None:
      with st.expander("📊 View `featured_matching.csv` Sample"):
        st.dataframe(df_match.head(10), width="stretch")

# =========================================================
# TAB 2: DELIVERY & TIMING PREDICTOR (SYNCED WITH TAB 1)
# =========================================================
with tab2:
  if pickup_model is None:
    st.error(
        f"Pickup model not found at `{pickup_model_path}`. Run"
        " `train_pickup_model.py` first."
    )
  else:
    p_left, p_right = st.columns([1, 1.45])

    with p_left:
      st.subheader("📍 Donor Dispatch Point & Food Details")
      p_town = st.selectbox("Town / City", default_towns, key="p_town")
      p_subarea_map = get_subareas_for_town(p_town)
      if st.session_state["p_subarea"] not in p_subarea_map:
        st.session_state["p_subarea"] = list(p_subarea_map.keys())[0]
      p_subarea = st.selectbox(
          "Sub-Area / Locality", list(p_subarea_map.keys()), key="p_subarea"
      )
      p_food = st.selectbox("Food Items / Type", default_foods, key="p_food")
      p_meals = st.slider(
          "Meals Available at Donor", 10, 1000, 320, 10, key="p_meals"
      )
      p_rem_post = st.slider(
          "Remaining Safe Hours at Post", 0.3, 18.0, 4.5, 0.2, key="p_rem_post"
      )
      p_veh = st.selectbox(
          "Donor Transport Available?",
          options=[1, 0],
          format_func=lambda x: (
              "Yes — Donor Can Transport"
              if x == 1
              else "No — Transport Needed"
          ),
          key="p_veh",
      )

    p_origin = p_subarea_map[p_subarea]

    p_candidates = []
    for ngo in ngo_locations:
      d_km = calc_distance_km(p_origin, ngo["pos"])
      tr_hr = round(d_km / AVG_SPEED_KMPH, 3)
      buf_hr = round(p_rem_post - tr_hr, 3)

      cap_meals = max(int(ngo["capacity"]), 50)
      assigned_m = min(p_meals, cap_meals)
      leftover_m = max(0, p_meals - assigned_m)

      u_idx = round(assigned_m / max(p_rem_post, 0.2), 2)
      tight_w = int(p_rem_post <= 2.0)
      lg_batch = int(assigned_m >= 200)

      row_df = pd.DataFrame([{
          "area": p_town,
          "food_type": p_food,
          "ngo_name": ngo["ngo_name"],
          "meals_donated": assigned_m,
          "distance_km": d_km,
          "remaining_hours_at_post": p_rem_post,
          "estimated_travel_hours": tr_hr,
          "estimated_buffer_hours": buf_hr,
          "urgency_index": u_idx,
          "is_tight_window": tight_w,
          "large_batch_flag": lg_batch,
      }])
      ontime_prob = float(pickup_model.predict_proba(row_df)[0][1])
      ontime_pred = int(pickup_model.predict(row_df)[0])

      p_candidates.append({
          "ngo_name": ngo["ngo_name"],
          "distance_km": d_km,
          "travel_min": int(round(tr_hr * 60)),
          "travel_hr": tr_hr,
          "buffer_hr": buf_hr,
          "capacity_meals": cap_meals,
          "assigned_meals": assigned_m,
          "leftover_meals": leftover_m,
          "urgency_index": u_idx,
          "is_tight": tight_w,
          "large_batch": lg_batch,
          "ontime_prob": ontime_prob,
          "ontime_pred": ontime_pred,
          "score": ontime_prob + (0.05 if buf_hr > 0.5 else -0.2),
      })

    p_candidates.sort(
        key=lambda x: (x["score"], x["ontime_prob"], -x["distance_km"]),
        reverse=True,
    )
    best_p = p_candidates[0]
    p_backup_name = (
        p_candidates[1]["ngo_name"] if len(p_candidates) > 1 else None
    )

    with p_right:
      st.subheader(f"🚚 Best Delivery Option from {p_town} — {p_subarea}")
      st.metric(
          f"On-Time Delivery Probability ({best_p['ngo_name']})",
          f"{best_p['ontime_prob'] * 100:.1f}%",
          delta=(
              "On-Time Likely" if best_p["ontime_pred"] == 1 else "Delay Risk"
          ),
      )
      st.progress(min(max(best_p["ontime_prob"], 0.0), 1.0))

      if p_veh == 0:
        render_no_transport_action(
            town=p_town,
            subarea=p_subarea,
            best_ngo_name=best_p["ngo_name"],
            best_dist_km=best_p["distance_km"],
            best_travel_min=best_p["travel_min"],
            buffer_hr=best_p["buffer_hr"],
            leftover_meals=best_p["leftover_meals"],
            backup_ngo_name=p_backup_name,
        )
      elif best_p["leftover_meals"] > 0:
        st.info(
            f"**Best Option Suggested:** Donor can transport"
            f" **`{best_p['assigned_meals']}` meals** (out of `{p_meals}`)"
            f" to `{best_p['ngo_name']}` (`{best_p['distance_km']} km`,"
            f" ~`{best_p['travel_min']} min` from **{p_subarea}**). Remaining"
            f" **`{best_p['leftover_meals']}` meals** can go to"
            f" `{p_backup_name or 'another NGO'}`."
        )
      elif best_p["ontime_pred"] == 1:
        st.success(
            f"**Best Option Suggested:** Donor can transport all"
            f" **`{best_p['assigned_meals']}` meals** of `{p_food}` to"
            f" `{best_p['ngo_name']}` (`{best_p['distance_km']} km`,"
            f" ~`{best_p['travel_min']} min` from **{p_subarea}**) before"
            " expiry."
        )
      else:
        st.warning(
            "**Tight Time / Spoilage Risk:** Even the best option from"
            f" `{p_subarea}` has a tight window — dispatch immediately."
        )

      st.markdown("---")
      k1, k2, k3 = st.columns(3)
      k1.metric("Assigned Meals", f"{best_p['assigned_meals']} meals")
      k2.metric("Leftover Meals", f"{best_p['leftover_meals']} meals")
      k3.metric("Est. Safety Buffer", f"{best_p['buffer_hr']:.2f} hr")

    st.markdown(f"### 📋 NGO Delivery & Allocation from **{p_subarea} ({p_town})**")
    p_table = pd.DataFrame([
        {
            "NGO Name": c["ngo_name"],
            "Distance (km)": c["distance_km"],
            "Est. Travel": f"{c['travel_min']} min",
            "Capacity": c["capacity_meals"],
            "Assigned": c["assigned_meals"],
            "Leftover": c["leftover_meals"],
            "On-Time Prob (%)": round(c["ontime_prob"] * 100, 1),
            "Suggestion": (
                "★ Best Option"
                if idx == 0
                else ("Safe Window" if c["buffer_hr"] > 0 else "Risky")
            ),
        }
        for idx, c in enumerate(p_candidates)
    ])
    st.dataframe(p_table, width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("📉 Delivery Logistics Analytics")
    t_left, t_right = st.columns(2)

    with t_left:
      st.markdown("**Distance vs. On-Time Probability (%)**")
      sim_distances = [2.0, 5.0, 8.0, 12.0, 16.0, 20.0, 25.0]
      sim_rows = []
      for d in sim_distances:
        tr = round(d / AVG_SPEED_KMPH, 3)
        buf = round(p_rem_post - tr, 3)
        sim_rows.append({
            "area": p_town,
            "food_type": p_food,
            "ngo_name": best_p["ngo_name"],
            "meals_donated": best_p["assigned_meals"],
            "distance_km": d,
            "remaining_hours_at_post": p_rem_post,
            "estimated_travel_hours": tr,
            "estimated_buffer_hours": buf,
            "urgency_index": best_p["urgency_index"],
            "is_tight_window": best_p["is_tight"],
            "large_batch_flag": best_p["large_batch"],
        })
      sim_df = pd.DataFrame(sim_rows)
      sim_probs = np.round(pickup_model.predict_proba(sim_df)[:, 1] * 100, 1)
      dist_chart_df = pd.DataFrame(
          {"On-Time Probability (%)": sim_probs},
          index=[f"{d:.0f} km" for d in sim_distances],
      )
      st.line_chart(dist_chart_df, width="stretch")

    with t_right:
      st.markdown("**Travel Time vs. Remaining Safe Hours (Hours)**")
      time_compare_df = pd.DataFrame(
          {
              "Hours": [
                  best_p["travel_hr"],
                  p_rem_post,
                  max(best_p["buffer_hr"], 0.0),
              ]
          },
          index=["Est. Travel", "Remaining Safe", "Est. Buffer"],
      )
      st.bar_chart(time_compare_df, width="stretch")

    st.markdown("---")
    st.subheader("📄 Dispatch / Pickup Note (For Volunteer or NGO)")
    feasibility_status = (
        "FEASIBLE (Safe Window)"
        if best_p["buffer_hr"] > 0.5
        else (
            "TIGHT / URGENT"
            if best_p["buffer_hr"] >= 0
            else "HIGH RISK / DELAY"
        )
    )
    transport_text = (
        "Donor Can Transport"
        if p_veh == 1
        else "No Transport — Pickup/Drop Needed"
    )
    no_transport_line = ""
    if p_veh == 0:
      if best_p["buffer_hr"] <= 1.0:
        no_transport_line = (
            "Action: Urgent Dispatch Required"
            f" ({best_p['buffer_hr']:.2f} hr buffer left)."
        )
      elif best_p["distance_km"] <= 4.0:
        no_transport_line = (
            f"Action: Local Short-Range Drop to {best_p['ngo_name']}"
            f" ({best_p['distance_km']} km)."
        )
      else:
        no_transport_line = (
            f"Action: Pickup Request Flagged for {best_p['ngo_name']}"
            f" ({best_p['distance_km']} km)."
        )
      if best_p["leftover_meals"] > 0 and p_backup_name:
        no_transport_line += (
            f" Route leftover {best_p['leftover_meals']} meals to"
            f" {p_backup_name}."
        )

    dispatch_note = "\n".join([
        line
        for line in [
            "=== FOODBRIDGE AI — DISPATCH SUMMARY ===",
            f"Location: {p_subarea}, {p_town}",
            f"Food Item: {p_food}",
            f"Target NGO: {best_p['ngo_name']}",
            (
                f"Distance & Travel: {best_p['distance_km']} km"
                f" (~{best_p['travel_min']} min)"
            ),
            (
                f"Remaining Safe Hours: {p_rem_post:.2f} hr | Est. Buffer:"
                f" {best_p['buffer_hr']:.2f} hr"
            ),
            (
                f"Meals: {best_p['assigned_meals']} Assigned |"
                f" {best_p['leftover_meals']} Leftover"
            ),
            f"Transport: {transport_text}",
            f"Timing Feasibility: {feasibility_status}",
            no_transport_line,
        ]
        if line
    ])

    st.code(dispatch_note, language="text")
    st.download_button(
        label="⬇️ Download Dispatch Note (.txt)",
        data=dispatch_note,
        file_name=(
            f"dispatch_{p_town.lower().replace(' ', '_')}_"
            f"{best_p['ngo_name'].lower().replace(' ', '_')}.txt"
        ),
        mime="text/plain",
    )

    if df_pickup is not None:
      with st.expander("📊 View `cleaned_ngo_pickups.csv` Sample"):
        st.dataframe(df_pickup.head(10), width="stretch")
