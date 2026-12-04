import datetime

import pandas as pd

from cctv.features.join_external import join_all

DAY = datetime.date(2026, 8, 25)


def test_join_keeps_every_row_and_lines_up_rain_hour():
    traffic = pd.DataFrame({"camera_id": [1, 1, 2], "date": [DAY, DAY, DAY], "hour": [6, 7, 6],
                            "vehicles": [5.0, None, 3.0]})
    # Rain labelled 07:00 fell during 06:00-07:00, so it belongs to traffic hour 6.
    weather = pd.DataFrame({"date": [DAY, DAY], "hour": [7, 8], "rain_mm": [2.0, 0.0],
                            "temperature_c": [27.0, 28.0], "is_raining": [True, False]})
    places = pd.DataFrame({"camera_id": [1], "schools_500m": [3]})  # camera 2 has no row
    pm25 = pd.DataFrame({"camera_id": [1, 1, 2], "date": [DAY, DAY, DAY], "hour": [6, 7, 6],
                         "pm25": [10.0, 11.0, 12.0], "pm25_station": ["A", "A", "B"]})

    table = join_all(traffic, weather, places, pm25)

    assert len(table) == 3
    assert list(table["rain_mm"]) == [2.0, 0.0, 2.0]
    assert table["schools_500m"].isna().tolist() == [False, False, True]
    assert list(table["pm25"]) == [10.0, 11.0, 12.0]
