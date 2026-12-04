"""
Duty: Source 2 places near each camera, from OpenStreetMap 500m.
Run: python -m cctv.scrape.places
Output: data/external/camera_places.parquet
"""

import pandas as pd

from cctv.scrape.common import (
    distance_km, get_json, load_cameras,
    save_raw_json, save_table
)

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
RADIUS_KM = 0.5
BOX_MARGIN_DEG = 0.01

CATEGORIES = ["schools", "malls_markets", "hospitals", "transit", "bus_stops"]

# Build Overpass query
def build_query(south, west, north, east):    
    box = f"({south},{west},{north},{east})"
    return f"""
[out:json][timeout:180];
(
  nwr["amenity"="school"]{box};
  nwr["shop"="mall"]{box};
  nwr["amenity"="marketplace"]{box};
  nwr["amenity"="hospital"]{box};
  nwr["railway"="station"]{box};
  nwr["highway"="bus_stop"]{box};
);
out center;
"""

# Classify places by OSM tags
def category_of(tags):
    if tags.get("amenity") == "school":
        return "schools"
    if tags.get("shop") == "mall" or tags.get("amenity") == "marketplace":
        return "malls_markets"
    if tags.get("amenity") == "hospital":
        return "hospitals"
    if tags.get("railway") == "station":
        return "transit"
    if tags.get("highway") == "bus_stop":
        return "bus_stops"
    return None

# Convert place data to DataFrame
def parse_places(answer):
    rows = []

    for element in answer["elements"]:
        category = category_of(element.get("tags", {}))

        if "lat" in element:
            latitude, longitude = element["lat"], element["lon"]
        elif "center" in element:
            latitude, longitude = element["center"]["lat"], element["center"]["lon"]
        else:
            continue  # no position, cannot use it
        if category is not None:
            rows.append({"category": category, "latitude": latitude, "longitude": longitude})

    return pd.DataFrame(rows, columns=["category", "latitude", "longitude"])

# Count nearby places for each camera
def count_places_near(cameras, places, radius_km=RADIUS_KM):
    place_list = places.to_dict("records")
    rows = []

    for camera in cameras.to_dict("records"):
        counts = {f"{category}_500m": 0 for category in CATEGORIES}

        for place in place_list:
            distance = distance_km(camera["latitude"], camera["longitude"],
                                   place["latitude"], place["longitude"]
            )
            
            if distance <= radius_km:
                counts[f"{place['category']}_500m"] += 1

        rows.append({"camera_id": camera["camera_id"], **counts})

    return pd.DataFrame(rows)


def main():
    cameras = load_cameras()

    # Set the search area
    south = cameras["latitude"].min() - BOX_MARGIN_DEG
    north = cameras["latitude"].max() + BOX_MARGIN_DEG
    west = cameras["longitude"].min() - BOX_MARGIN_DEG
    east = cameras["longitude"].max() + BOX_MARGIN_DEG

    answer = get_json(OVERPASS_URL, data={"data": build_query(south, west, north, east)}, timeout=300)
    save_raw_json(answer, "overpass_places.json")

    places = parse_places(answer)
    print("places found in the whole box:")
    print(places["category"].value_counts().to_string())

    table = count_places_near(cameras, places)
    path = save_table(table, "camera_places.parquet")

    # Summary
    print(f"Cameras: {len(table)}")
    print(f"Places: {len(places)}")

    print("\nPlaces by category:")
    print(places["category"].value_counts().to_string())

    print("\nAverage per camera:")
    print(table.drop(columns="camera_id").mean().round(1).to_string())

    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
