"""
-*- coding: utf-8 -*-
Copyright (c) 2021 Marek Wadinger
"""

# Download most recent data using API
import datetime
import json

import pytz
import requests

from anomalydetection._validation import validated
from anomalydetection.settings import Settings

# ku ktoremu casu nacitat denne data (v lokalnej casovej zone)
BASE_TIME = datetime.time(hour=23, minute=59)
FIRST_DATE = datetime.date(year=2021, month=6, day=17)
TODAY_DATE = datetime.date.today()


@validated
def combine_date_time(date: datetime.date, time: datetime.time):
    """
    Combine date and time into single element.

    :param date:
    :param time:
    :return:
    """
    return datetime.datetime.combine(date, time)


@validated
def to_utc(dt: datetime.datetime):
    """
    Convert timezone to utc.

    :param dt:
    :return:
    """
    return dt.astimezone(pytz.utc)


@validated
def get_se_daily(url: str | None = None):
    """
    Get daily data from API.

    :param url: telemetry endpoint incl. access token; defaults to Settings().se_api_url (SE_API_URL, see .env.example).
    :return:
    """
    # missing or malformed SE_API_URL raises a pydantic ValidationError naming the variable
    url = url or str(Settings().se_api_url)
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
