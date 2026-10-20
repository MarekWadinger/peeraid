"""
-*- coding: utf-8 -*-
Copyright (c) 2021 Marek Wadinger
"""

# Download most recent data using API
import datetime
import json
import os

import pytz
import requests

# ku ktoremu casu nacitat denne data (v lokalnej casovej zone)
BASE_TIME = datetime.time(hour=23, minute=59)
FIRST_DATE = datetime.date(year=2021, month=6, day=17)
TODAY_DATE = datetime.date.today()


def combine_date_time(date, time):
    """
    Combine date and time into single element.

    :param date:
    :param time:
    :return:
    """
    return datetime.datetime.combine(date, time)


def to_utc(dt):
    """
    Convert timezone to utc.

    :param dt:
    :return:
    """
    return dt.astimezone(pytz.utc)


def get_se_daily(url: str | None = None):
    """
    Get daily data from API.

    :param url: telemetry endpoint incl. access token; defaults to the SE_API_URL env var (see .env.example).
    :return:
    """
    url = url or os.environ.get("SE_API_URL")
    if not url:
        raise RuntimeError("SE_API_URL is not set: copy .env.example to .env, fill it in and export it.")
    daterange = [FIRST_DATE + datetime.timedelta(days=x) for x in range(0, (TODAY_DATE - FIRST_DATE).days)]
    results = []
    for d in daterange:
        before = to_utc(combine_date_time(d, BASE_TIME))
        print(before)
        r = requests.get(url, {"before": before.isoformat()}, timeout=30)
        data = json.loads(r.text.replace("Panel", "Module"))
        results.append(data)
    return results


if __name__ == "__main__":
    se = get_se_daily()
    with open("se_daily1.json", "w", encoding="utf-8") as f:
        f.write(json.dumps(se))
    print('Data written to "se_daily.json"')
