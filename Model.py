#28-01-2026
import json
import pandas as pd
from datetime import datetime
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from imblearn.over_sampling import SMOTE
import urllib.parse
from sqlalchemy import create_engine
import warnings
warnings.filterwarnings("ignore")

# ================= DATABASE =================
host = "122.176.232.35"
database = "mhems_2025"
user = "postgres"
password = "spero@123#2025$"
port = "5433"

engine = create_engine(
    f"postgresql+psycopg2://{urllib.parse.quote_plus(user)}:"
    f"{urllib.parse.quote_plus(password)}@{host}:{port}/{database}",
    future=True
)

HORIZON_OUTPUT_DAYS = 15
TOP_N = 900

# ================= LOAD DATA =================
df = pd.read_sql("SELECT * FROM mh_app_ambulance_maintenance;", engine)

df["amb_mn_datetime"] = pd.to_datetime(df["amb_mn_datetime"], errors="coerce")
df["curr_odo"] = pd.to_numeric(df["curr_odo"], errors="coerce")
df["fuel_quantity"] = pd.to_numeric(df["fuel_quantity"], errors="coerce")
df["distance_travelled"] = pd.to_numeric(df["distance_travelled"], errors="coerce")
df["daily_avg_km"] = pd.to_numeric(df["daily_avg_km"], errors="coerce")

df["vehicle_type_str"] = df["vehicle_type"].astype(str)

df = df.dropna(subset=[
    "amb_mn_no", "amb_mn_datetime", "curr_odo",
    "fuel_quantity", "daily_avg_km", "vehicle_type"
])

df = df.sort_values(["amb_mn_no", "amb_mn_datetime"]).reset_index(drop=True)

# ================= FEATURE ENGINEERING =================
df["Days_Between_Services"] = (
    df.groupby("amb_mn_no")["amb_mn_datetime"].diff().dt.days
)

df["Mileage"] = df["distance_travelled"] / df["fuel_quantity"]

event_df = df.dropna(subset=["Days_Between_Services"])
event_df = event_df[event_df["Days_Between_Services"] > 0]

fleet_avg_interval = int(
    event_df.groupby("amb_mn_no")["Days_Between_Services"].mean().mean()
)

# ================= LABEL CREATION =================
labels = []
for amb, g in df.groupby("amb_mn_no"):
    g = g.reset_index(drop=True)
    for i in range(len(g) - 1):
        labels.append({
            "amb_mn_no": amb,
            "amb_mn_datetime": g.loc[i, "amb_mn_datetime"],
            "days_until_next_service": (
                g.loc[i + 1, "amb_mn_datetime"] -
                g.loc[i, "amb_mn_datetime"]
            ).days
        })

labels_df = pd.DataFrame(labels)

train = event_df.merge(
    labels_df,
    on=["amb_mn_no", "amb_mn_datetime"],
    how="left"
)

train["Expected_Service_Interval"] = fleet_avg_interval
train["service_due_early"] = (
    train["days_until_next_service"] <= fleet_avg_interval
).astype(int)

# ================= ENCODING =================
encoders = {}
for col in ["dst_name", "vehicle_type"]:
    le = LabelEncoder()
    train[col] = le.fit_transform(train[col].astype(str))
    encoders[col] = le

feature_cols = [
    "dst_name",
    "vehicle_type",
    "curr_odo",
    "daily_avg_km",
    "fuel_quantity",
    "Mileage"
]

X = train[feature_cols].fillna(0)
y = train["service_due_early"]

if y.nunique() > 1:
    X, y = SMOTE(random_state=42).fit_resample(X, y)

# ================= MODEL =================
rf = RandomForestClassifier(
    n_estimators=120,
    max_depth=6,
    min_samples_leaf=25,
    min_samples_split=30,
    class_weight="balanced",
    random_state=42
)

clf = CalibratedClassifierCV(rf, method="sigmoid", cv=5)
clf.fit(X, y)

# ================= USER DATE =================
user_date = input("\nEnter forecast date (dd-mm-yyyy): ")
ref_date = datetime.strptime(user_date, "%d-%m-%Y")

# ================= LATEST BASE =================
latest_base = (
    df.sort_values("amb_mn_datetime")
      .groupby("amb_mn_no")
      .tail(1)
      .reset_index(drop=True)
)

latest_base["latest_daily_avg_km"] = latest_base["daily_avg_km"]

# ================= STATUS FUNCTIONS =================
def status_fn(days_remaining, days_overdue):
    if days_overdue > 0:
        return "Overdue"
    elif days_remaining <= 15:
        return "Due Soon"
    return "Not Due"

def alert_type_fn(status, days):
    if status == "Overdue":
        return "Critical" if days >= 180 else "High"
    elif status == "Due Soon":
        return "Medium"
    return "Low"

# ================= FORECAST =================
final_output = {}
added_ambulances = set()

for offset in range(HORIZON_OUTPUT_DAYS):
    forecast_date = ref_date + pd.Timedelta(days=offset)
    forecast_str = forecast_date.strftime("%d-%m-%Y")

    latest = latest_base.copy()

    latest["Days_Since_Last_Service"] = (
        forecast_date - latest["amb_mn_datetime"]
    ).dt.days.clip(lower=0)

    latest["Expected_Service_Interval"] = fleet_avg_interval

    latest["Days_Remaining"] = (
        latest["Expected_Service_Interval"] - latest["Days_Since_Last_Service"]
    ).clip(lower=0).astype(int)

    latest["Days_Overdue"] = (
        latest["Days_Since_Last_Service"] - latest["Expected_Service_Interval"]
    ).clip(lower=0).astype(int)


    latest["daily_avg_km"] = latest["latest_daily_avg_km"]

    #  LABEL ENCODERS
    for col in ["dst_name", "vehicle_type"]:
        le = encoders[col]
        latest[col] = latest[col].astype(str).apply(
            lambda x: le.transform([x])[0] if x in le.classes_ else -1
        )

    X_future = latest[feature_cols].fillna(0)
    latest["Prob_Service"] = clf.predict_proba(X_future)[:, 1]

    latest["Status"] = latest.apply(
        lambda r: status_fn(r["Days_Remaining"], r["Days_Overdue"]), axis=1
    )

    latest["Alert_Type"] = latest.apply(
        lambda r: alert_type_fn(r["Status"], r["Days_Since_Last_Service"]), axis=1
    )

    latest = latest[~latest["amb_mn_no"].isin(added_ambulances)]

    def build_output(df_sub):
        return [
            {
                "forecast_date": forecast_str,
                "ambulance_no": r["amb_mn_no"],
                "vehicle_type": r["vehicle_type_str"],
                "base_loc": r["base_loc"],
                "last_service_date": r["amb_mn_datetime"].strftime("%d-%m-%Y"),
                "last_service_odometer": int(r["curr_odo"]),
                "avg_daily_travel_km": (
                    None if pd.isna(int(r["latest_daily_avg_km"]))
                    else (int(r["latest_daily_avg_km"]))
                ),
                "days_since_last_service": int(r["Days_Since_Last_Service"]),
                "days_remaining": int(r["Days_Remaining"]),
                "days_overdue": int(r["Days_Overdue"]),
                "maintenance_status": r["Status"],
                "alert_type": r["Alert_Type"],
                "Mileage": int(r["Mileage"]),
                "fuel_quantity": int(r["fuel_quantity"])
            }
            for _, r in df_sub.iterrows()
        ]

    day_output = {}
    for status in ["Overdue", "Due Soon", "Not Due"]:
        df_status = latest[latest["Status"] == status].head(TOP_N)
        day_output[status.lower().replace(" ", "_") + "_ambulances"] = build_output(df_status)
        added_ambulances.update(df_status["amb_mn_no"].tolist())

    final_output[forecast_str] = day_output

print(json.dumps(final_output, indent=4))
