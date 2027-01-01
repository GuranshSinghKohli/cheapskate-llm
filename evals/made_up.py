"""Names, dates and random numbers for the documents we invent."""

import random
from datetime import date

from evals.items import SEED, Split

# Dev and test never share a company, person or product.
PLACES: dict[Split, list[str]] = {
    "dev": ["Ashford", "Brookvale", "Calder", "Dunmore"],
    "test": ["Eastwick", "Fernhill", "Granton", "Harlow", "Inverley", "Kestrel", "Larkfield"]
    + ["Marston", "Northgate", "Oakridge", "Penrose", "Quayside"],
}
TRADES = ["Supplies", "Interiors", "Logistics", "Catering", "Printing", "Electrical"]
FIRST_NAMES: dict[Split, list[str]] = {
    "dev": ["Amara", "Ben", "Chloe", "Dev"],
    "test": ["Elena", "Farid", "Grace", "Hiro", "Isla", "Jonas", "Kavya", "Liam", "Mei", "Noah"],
}
LAST_NAMES: dict[Split, list[str]] = {
    "dev": ["Archer", "Bose", "Costa", "Dalton"],
    "test": ["Eriksen", "Fofana", "Gupta", "Hughes", "Ito", "Jensen", "Khan", "Lopez", "Moreau"],
}
AGENTS = ["Rosa", "Sam", "Tariq", "Uma"]
PRODUCTS: dict[Split, list[str]] = {
    "dev": ["Desk lamp", "Oak shelf", "Paper tray", "Steel kettle", "Wall clock", "Door mat"]
    + ["Cable reel", "Label printer"],
    "test": ["Office chair", "Filing cabinet", "Whiteboard", "Coffee grinder", "Extension lead"]
    + ["Desk fan", "Monitor arm", "Storage crate", "Hand truck", "Laminator", "Step ladder"]
    + ["Water jug", "Notice board", "Tool chest", "Bar stool", "Floor heater"],
}


def random_for(id: str) -> random.Random:
    """Each document has its own random numbers, so adding one never changes the others."""
    return random.Random(f"{SEED}:{id}")  # noqa: S311 - for variety, not for security


def write_date(rng: random.Random, day: date) -> str:
    """Never 03/04/2026, which means two different days."""
    month = day.strftime("%B")
    return rng.choice(
        [
            day.isoformat(),
            f"{day.day} {month} {day.year}",
            f"{month} {day.day}, {day.year}",
            f"{day.day:02}-{month[:3]}-{day.year}",
        ]
    )
