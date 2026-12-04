"""Source 2: places near each camera, from OpenStreetMap (Overpass API).

Run:  python -m cctv.scrape.places
Output: data/external/camera_places.parquet
        columns: camera_id, schools_500m, malls_markets_500m, hospitals_500m,
                 transit_500m, bus_stops_500m

How it works:
  1. ONE request downloads every school, mall/market, hospital, train station
     (BTS/MRT/rail) and bus stop inside a box around all cameras.
     One big request is kinder to the free Overpass server than 100 small ones.
  2. For each camera we count how many of those places are within 500 m.
"""

import pandas as pd

from cctv.scrape.common import (distance_km, get_json, load_cameras,
                                save_raw_json, save_table)

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
RADIUS_KM = 0.5
BOX_MARGIN_DEG = 0.01  # about 1 km extra around the cameras

# The column name for each kind of place, in the order they appear in the output.
CATEGORIES = ["schools", "malls_markets", "hospitals", "transit", "bus_stops"]


def build_query(south, west, north, east):
    """Write the Overpass query that finds all places we care about in the box.

    `nwr` = nodes, ways and relations (a mall can be a point or a building outline).
    `out center` gives every result one lat/lon, even for buildings.
    """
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


def category_of(tags):
    """Decide which of our categories an OpenStreetMap place belongs to."""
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


def parse_places(answer):
    """Turn the Overpass answer into a table: category, latitude, longitude.

    A point (node) has "lat"/"lon"; a building or area (way/relation) has "center".
    """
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


def count_places_near(cameras, places, radius_km=RADIUS_KM):
    """For every camera, count the places of each category within radius_km."""
    place_list = places.to_dict("records")
    rows = []
    for camera in cameras.to_dict("records"):
        counts = {f"{category}_500m": 0 for category in CATEGORIES}
        for place in place_list:
            distance = distance_km(camera["latitude"], camera["longitude"],
                                   place["latitude"], place["longitude"])
            if distance <= radius_km:
                counts[f"{place['category']}_500m"] += 1
        rows.append({"camera_id": camera["camera_id"], **counts})
    return pd.DataFrame(rows)


def main():
    cameras = load_cameras()
    south = cameras["latitude"].min() - BOX_MARGIN_DEG
    north = cameras["latitude"].max() + BOX_MARGIN_DEG
    west = cameras["longitude"].min() - BOX_MARGIN_DEG
    east = cameras["longitude"].max() + BOX_MARGIN_DEG

    print("Downloading places from OpenStreetMap (one request, can take 1-2 minutes)...")
    answer = get_json(OVERPASS_URL, data={"data": build_query(south, west, north, east)}, timeout=300)
    save_raw_json(answer, "overpass_places.json")

    places = parse_places(answer)
    print("places found in the whole box:")
    print(places["category"].value_counts().to_string())

    print("Counting places within 500 m of each camera...")
    table = count_places_near(cameras, places)
    path = save_table(table, "camera_places.parquet")

    print(f"rows: {len(table)} cameras")
    print("average per camera:")
    print(table.drop(columns="camera_id").mean().round(1).to_string())
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
