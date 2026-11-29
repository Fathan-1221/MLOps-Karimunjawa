import argparse
import json
import random
import threading
import time
import urllib.request

URL = "http://localhost:8080/invocations"
COLUMNS = [
    "temperature", "humidity", "pressure", "wind_speed", "rain",
    "pressure_drop_3h", "wind_speed_roll_max_3h", "rain_roll_sum_3h", "hour",
]
errors = []


def make_row(drift):
    if drift:
        wind = random.uniform(20, 35)
        rain = random.choice([0.0, 2.0, 5.0, 8.0])
        drop = random.uniform(2, 6)
    else:
        wind = random.uniform(5, 15)
        rain = 0.0
        drop = random.uniform(-1.5, 1.5)
    return [
        round(random.gauss(29, 1), 1),
        random.randint(65, 90),
        round(random.gauss(1010, 2), 1),
        round(wind, 1),
        rain,
        round(drop, 1),
        round(wind + random.uniform(0, 3), 1),
        rain,
        random.randint(0, 23),
    ]


def send(drift):
    payload = json.dumps({"dataframe_split": {"columns": COLUMNS, "data": [make_row(drift)]}}).encode()
    request = urllib.request.Request(URL, data=payload, headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(request, timeout=10).read()
    except Exception as err:
        errors.append(str(err))


def worker(stop_at, delay, drift):
    while time.time() < stop_at:
        send(drift)
        time.sleep(delay)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=int, default=120)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--delay", type=float, default=0.2)
    parser.add_argument("--drift", action="store_true")
    args = parser.parse_args()

    stop_at = time.time() + args.duration
    threads = [
        threading.Thread(target=worker, args=(stop_at, args.delay, args.drift))
        for _ in range(args.workers)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    print(f"Selesai. Kegagalan: {len(errors)}")


if __name__ == "__main__":
    main()
