import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import sys
import os

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import logger


N_SEGMENTS = 50
START_DATE = datetime(2023, 7, 1)
END_DATE = datetime(2025, 6, 30)
INTERVAL_MINUTES = 15

ROAD_TYPES = ["highway", "arterial", "collector", "local", "expressway"]

HOLIDAYS = {
    "2023-07-04": "Independence Day",
    "2023-09-04": "Labor Day",
    "2023-10-31": "Halloween",
    "2023-11-23": "Thanksgiving",
    "2023-11-24": "Black Friday",
    "2023-12-24": "Christmas Eve",
    "2023-12-25": "Christmas Day",
    "2023-12-31": "New Year's Eve",
    "2024-01-01": "New Year's Day",
    "2024-01-15": "MLK Day",
    "2024-02-14": "Valentine's Day",
    "2024-02-19": "Presidents' Day",
    "2024-03-17": "St. Patrick's Day",
    "2024-05-27": "Memorial Day",
    "2024-06-19": "Juneteenth",
    "2024-07-04": "Independence Day",
    "2024-09-02": "Labor Day",
    "2024-10-31": "Halloween",
    "2024-11-28": "Thanksgiving",
    "2024-11-29": "Black Friday",
    "2024-12-24": "Christmas Eve",
    "2024-12-25": "Christmas Day",
    "2024-12-31": "New Year's Eve",
    "2025-01-01": "New Year's Day",
    "2025-01-20": "MLK Day",
    "2025-02-17": "Presidents' Day",
    "2025-05-26": "Memorial Day",
    "2025-06-19": "Juneteenth",
    "2025-07-04": "Independence Day",
}

MAJOR_EVENTS = [
    {"date": "2023-12-15", "name": "Winter Festival", "impact": 1.5, "radius": 5},
    {"date": "2024-02-11", "name": "Super Bowl Sunday", "impact": 2.0, "radius": 10},
    {"date": "2024-03-15", "name": "Tech Conference", "impact": 1.8, "radius": 3},
    {"date": "2024-06-01", "name": "City Marathon", "impact": 2.5, "radius": 8},
    {"date": "2024-07-15", "name": "Summer Music Fest", "impact": 2.2, "radius": 4},
    {"date": "2024-08-20", "name": "State Fair", "impact": 1.6, "radius": 6},
    {"date": "2024-10-05", "name": "Football Championship", "impact": 2.0, "radius": 5},
    {"date": "2025-01-25", "name": "Winter Sports Event", "impact": 1.7, "radius": 4},
    {"date": "2025-03-20", "name": "Spring Convention", "impact": 1.8, "radius": 3},
    {"date": "2025-05-15", "name": "Music Awards", "impact": 2.1, "radius": 5},
]


def generate_road_segments(n=N_SEGMENTS):
    np.random.seed(42)
    segments = []
    for i in range(n):
        road_type = np.random.choice(ROAD_TYPES, p=[0.2, 0.3, 0.25, 0.15, 0.1])
        base_speed = {
            "highway": 65,
            "expressway": 55,
            "arterial": 40,
            "collector": 30,
            "local": 25,
        }
        segments.append(
            {
                "road_segment_id": f"SEG_{i:04d}",
                "road_type": road_type,
                "num_lanes": int(
                    np.random.choice([2, 3, 4, 5, 6], p=[0.2, 0.3, 0.3, 0.15, 0.05])
                ),
                "speed_limit": int(base_speed[road_type] + np.random.randint(-5, 6)),
                "traffic_signals": int(np.random.poisson(3)),
                "nearby_intersections": int(np.random.poisson(5)),
                "nearby_poi_density": round(np.random.exponential(0.5), 4),
                "latitude": round(40.7128 + np.random.uniform(-0.1, 0.1), 6),
                "longitude": round(-74.0060 + np.random.uniform(-0.1, 0.1), 6),
            }
        )
    return pd.DataFrame(segments)


def generate_timestamps():
    timestamps = []
    current = START_DATE
    while current <= END_DATE:
        timestamps.append(current)
        current += timedelta(minutes=INTERVAL_MINUTES)
    return timestamps


def hourly_traffic_base(hour, road_type, is_weekend, is_holiday):
    if is_holiday:
        multiplier = 0.6
    elif is_weekend:
        if 8 <= hour <= 11:
            multiplier = 0.7
        elif 12 <= hour <= 16:
            multiplier = 0.8
        elif 17 <= hour <= 21:
            multiplier = 0.9
        else:
            multiplier = 0.3
    else:
        if 7 <= hour <= 9:
            multiplier = 1.8
        elif 16 <= hour <= 18:
            multiplier = 2.0
        elif 10 <= hour <= 15:
            multiplier = 1.2
        elif 5 <= hour <= 6:
            multiplier = 0.6
        elif 19 <= hour <= 21:
            multiplier = 0.8
        else:
            multiplier = 0.25

    type_factor = {
        "highway": 1.5,
        "expressway": 1.3,
        "arterial": 1.2,
        "collector": 0.8,
        "local": 0.5,
    }
    return multiplier * type_factor.get(road_type, 1.0)


def weather_impact(condition, rainfall, visibility, wind_speed):
    impact = 1.0
    if condition == "rainy":
        impact -= 0.15 * min(rainfall / 10, 1)
    elif condition == "snowy":
        impact -= 0.3 * min(rainfall / 5, 1)
    elif condition == "foggy":
        impact -= 0.2 * (1 - min(visibility / 10, 1))
    elif condition == "stormy":
        impact -= 0.4
    if wind_speed > 20:
        impact -= 0.1
    return max(impact, 0.3)


def generate_weather_for_timestamp(timestamp, seed_base):
    rng = np.random.RandomState(seed_base + timestamp.hour * 100 + timestamp.month)

    month = timestamp.month
    if month in [12, 1, 2]:
        temp = rng.normal(35, 10)
        rain_prob = 0.3
    elif month in [3, 4, 5]:
        temp = rng.normal(55, 12)
        rain_prob = 0.4
    elif month in [6, 7, 8]:
        temp = rng.normal(80, 10)
        rain_prob = 0.35
    else:
        temp = rng.normal(60, 12)
        rain_prob = 0.3

    temp = max(0, min(110, temp))
    humidity = rng.uniform(30, 95)
    rainfall = max(0, rng.exponential(0.3) if rng.random() < rain_prob else 0)
    wind_speed = max(0, rng.exponential(8))
    visibility = max(0.1, min(10, rng.normal(8, 2)))

    if rainfall > 1.5:
        condition = "stormy"
    elif rainfall > 0.3:
        condition = "rainy"
    elif temp < 32 and rainfall > 0:
        condition = "snowy"
    elif visibility < 3:
        condition = "foggy"
    elif humidity > 80:
        condition = "cloudy"
    else:
        condition = rng.choice(["clear", "cloudy"], p=[0.6, 0.4])

    return {
        "temperature": round(temp, 1),
        "humidity": round(humidity, 1),
        "rainfall": round(rainfall, 3),
        "weather_condition": condition,
        "visibility": round(visibility, 2),
        "wind_speed": round(wind_speed, 1),
    }


def generate_traffic_demand(
    base_traffic, weather_mult, event_mult, segment_capacity, noise_level=0.08
):
    demand = base_traffic * weather_mult * event_mult * segment_capacity
    noise = np.random.lognormal(0, noise_level)
    return int(round(demand * noise))


def build_dataset(output_path: Path = None):
    logger.info("Starting dataset generation...")
    if output_path is None:
        output_path = Path(__file__).parent / "traffic_dataset.csv"

    road_df = generate_road_segments(N_SEGMENTS)
    road_segments_path = output_path.parent / "road_segments.csv"
    road_df.to_csv(road_segments_path, index=False)
    logger.info(f"Road segments saved to {road_segments_path}")

    timestamps = generate_timestamps()
    n_intervals = len(timestamps)
    total_records = N_SEGMENTS * n_intervals
    logger.info(
        f"Generating {total_records} records across {N_SEGMENTS} segments and {n_intervals} time intervals"
    )

    holiday_dates = set(HOLIDAYS.keys())

    header_written = False
    write_chunk = []
    write_chunk_size = 10000

    for seg_idx, seg in road_df.iterrows():
        seg_id = seg["road_segment_id"]
        road_type = seg["road_type"]
        capacity_factor = 50 + seg["num_lanes"] * 30 + seg["speed_limit"] * 0.5

        for ts_idx, ts in enumerate(timestamps):
            ts_str = ts.strftime("%Y-%m-%d")
            is_weekend = ts.weekday() >= 5
            is_holiday = ts_str in holiday_dates

            base = hourly_traffic_base(ts.hour, road_type, is_weekend, is_holiday)

            weather = generate_weather_for_timestamp(ts, seg_idx * 1000 + ts_idx)
            w_mult = weather_impact(
                weather["weather_condition"],
                weather["rainfall"],
                weather["visibility"],
                weather["wind_speed"],
            )

            e_mult = 1.0
            for ev in MAJOR_EVENTS:
                if ts_str == ev["date"]:
                    dist_factor = np.exp(-abs(seg_idx % 10 - 5) / ev["radius"])
                    e_mult = max(e_mult, 1.0 + (ev["impact"] - 1.0) * dist_factor)

            demand = generate_traffic_demand(
                base, w_mult, e_mult, capacity_factor, noise_level=0.08
            )

            event_name = ""
            for ev in MAJOR_EVENTS:
                if ts_str == ev["date"]:
                    event_name = ev["name"]
                    break
            if not event_name and ts_str in holiday_dates:
                event_name = HOLIDAYS[ts_str]

            record = {
                "road_segment_id": seg_id,
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "day_of_week": ts.weekday(),
                "hour": ts.hour,
                "minute": ts.minute,
                "road_type": road_type,
                "num_lanes": seg["num_lanes"],
                "speed_limit": seg["speed_limit"],
                "traffic_signals": seg["traffic_signals"],
                "nearby_intersections": seg["nearby_intersections"],
                "nearby_poi_density": seg["nearby_poi_density"],
                "temperature": weather["temperature"],
                "humidity": weather["humidity"],
                "rainfall": weather["rainfall"],
                "weather_condition": weather["weather_condition"],
                "visibility": weather["visibility"],
                "wind_speed": weather["wind_speed"],
                "event_holiday": event_name,
                "is_holiday": int(is_holiday),
                "is_weekend": int(is_weekend),
                "historical_avg_speed": round(
                    seg["speed_limit"]
                    * (0.85 - 0.15 * (demand / (capacity_factor * 2.5))),
                    1,
                ),
                "large_vehicles_count": int(max(0, np.random.poisson(demand * 0.08))),
                "small_vehicles_count": int(
                    max(0, demand - int(max(0, np.random.poisson(demand * 0.08))))
                ),
                "congestion_index": round(
                    min(1.0, demand / (capacity_factor * 2.0)), 4
                ),
                "traffic_demand": int(demand),
            }
            write_chunk.append(record)

            if len(write_chunk) >= write_chunk_size:
                chunk_df = pd.DataFrame(write_chunk)
                chunk_df.to_csv(
                    output_path, mode="a", header=not header_written, index=False
                )
                header_written = True
                write_chunk = []
                logger.info(
                    f"Written {seg_idx * n_intervals + ts_idx} / {total_records} records..."
                )

        if seg_idx % 10 == 0:
            logger.info(f"Processed segment {seg_idx + 1}/{N_SEGMENTS}")

    if write_chunk:
        chunk_df = pd.DataFrame(write_chunk)
        chunk_df.to_csv(output_path, mode="a", header=not header_written, index=False)

    df = pd.read_csv(output_path)
    logger.info(
        f"Dataset saved to {output_path} with {len(df)} records and {len(df.columns)} features"
    )
    logger.info(
        f"Traffic demand range: [{df['traffic_demand'].min()}, {df['traffic_demand'].max()}]"
    )
    logger.info(
        f"Mean demand: {df['traffic_demand'].mean():.2f}, Std: {df['traffic_demand'].std():.2f}"
    )
    return df


if __name__ == "__main__":
    build_dataset()
