"""Write the sample file that ships with the package.

About 200 short product reviews, made up for this project from a handful of
templates so nothing in it belongs to anyone else. It is deliberately messy
in the ways real exports are: a few repeats, empty rows, an email address, a
row in another script and a cell a spreadsheet would run as a formula.

Usage:
    uv run python scripts/make_sample.py
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

OUT = Path("src/sentext/assets/sample.csv")

TOPICS = {
    "battery": {
        "good": [
            "The battery easily lasts two days, really impressed.",
            "Battery life is excellent, I charge it twice a week.",
            "Charges fast and holds the charge all day. Love it.",
            "Great battery, still at 40% after a full day of use.",
        ],
        "bad": [
            "The battery drains overnight even when it is switched off.",
            "Battery life is terrible, it will not last half a day.",
            "It stopped holding a charge after three weeks. Very disappointed.",
            "Charging takes forever and the battery dies by lunch.",
        ],
        "flat": [
            "Battery lasts about a day with normal use.",
            "The charger is the usual size and came in the box.",
        ],
    },
    "delivery": {
        "good": [
            "Arrived a day early and the packaging was perfect.",
            "Fast delivery, the courier was friendly and helpful.",
            "Delivered on time and very well packed. Thank you!",
        ],
        "bad": [
            "Delivery was a week late and the box arrived crushed.",
            "The courier left the parcel outside in the rain. Awful.",
            "Late delivery again, and nobody answered my messages about it.",
            "Parcel arrived damaged and one item was missing.",
        ],
        "flat": [
            "It was delivered on Tuesday afternoon.",
            "The parcel came by standard post.",
        ],
    },
    "support": {
        "good": [
            "Customer support replied within an hour and fixed the problem.",
            "The support team was patient and really helpful. Great service.",
            "Got a replacement with no questions asked, brilliant support.",
        ],
        "bad": [
            "Support kept me on hold for an hour and then hung up.",
            "Nobody replies to emails. The worst customer service I have had.",
            "I asked for a refund three times and was ignored. Furious.",
            "The support agent was rude and did not understand the problem.",
        ],
        "flat": [
            "I contacted support to change the delivery address.",
            "Support sent me the manual by email.",
        ],
    },
    "screen": {
        "good": [
            "The screen is bright and sharp, colours look wonderful.",
            "Lovely display, easy to read even in sunlight.",
            "The screen is gorgeous and the touch response is perfect.",
        ],
        "bad": [
            "The screen cracked after a week with no drop at all.",
            "Dead pixels in the corner and the display flickers. Annoying.",
            "The screen scratches far too easily, very poor quality.",
        ],
        "flat": [
            "The screen is the same size as the old model.",
            "It has a matte screen protector fitted.",
        ],
    },
    "price": {
        "good": [
            "Excellent value for money, cheaper than the others and better.",
            "Worth every penny. A bargain at this price.",
            "Great price and it feels like a much more expensive product.",
        ],
        "bad": [
            "Far too expensive for what you get. A waste of money.",
            "Overpriced, and then they charged extra for the cable.",
            "Not worth the price, I regret buying it.",
        ],
        "flat": [
            "I paid the full price in the spring sale.",
            "The price is the same in the shop and online.",
        ],
    },
}

OPENERS = ["Honestly,", "Overall,", "To be fair,", "After a month,", "Update:", "Second order and"]
CLOSERS = {
    "good": ["Would buy again.", "Highly recommended.", "Five stars.", "Very happy with it."],
    "bad": ["Would not recommend.", "Never again.", "I want my money back.", "One star."],
    "flat": ["Nothing more to add.", "That is all.", "No complaints so far."],
}

ODDITIES = [
    "",
    "   ",
    "ok",
    "Fine",
    "Please email me at sara.khan@example.com about my order.",
    "Call me on +92 300 1234567, I need this fixed today.",
    "See https://example.com/returns for the form they sent me.",
    "Очень медленная доставка, но товар хороший.",
    '=HYPERLINK("http://example.com","click for a prize")',
    "caf� style typo from a bad export, otherwise fine product.",
]


def main() -> None:
    rng = random.Random(7)
    start = date(2026, 5, 1)
    rows: list[tuple[str, str, str]] = []
    for _ in range(190):
        topic = rng.choice(list(TOPICS))
        # Complaints about delivery grow over the months, so the trend chart
        # has something to show.
        day = start + timedelta(days=rng.randrange(180))
        late = (day - start).days / 180
        weights = [3, 3 + (4 * late if topic == "delivery" else 0), 1.5]
        mood = rng.choices(["good", "bad", "flat"], weights=weights)[0]
        text = rng.choice(TOPICS[topic][mood])
        if rng.random() < 0.3:
            text = rng.choice(OPENERS) + " " + text[0].lower() + text[1:]
        if rng.random() < 0.3:
            first = text
            others = [line for line in TOPICS[topic][mood] if line.lower() not in first.lower()]
            text += " " + rng.choice(others)
        if rng.random() < 0.15:
            other = rng.choice([t for t in TOPICS if t != topic])
            text += " " + rng.choice(TOPICS[other][rng.choice(["good", "bad"])])
        if rng.random() < 0.25:
            text += " " + rng.choice(CLOSERS[mood])
        rating = {"good": rng.choice([4, 5, 5]), "bad": rng.choice([1, 1, 2]), "flat": 3}[mood]
        rows.append((day.isoformat(), str(rating), text))
    for text in ODDITIES:
        day = start + timedelta(days=rng.randrange(180))
        rows.append((day.isoformat(), "", text))
    rng.shuffle(rows)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "date", "rating", "review"])
        for number, row in enumerate(rows, start=1):
            writer.writerow([number, *row])
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
