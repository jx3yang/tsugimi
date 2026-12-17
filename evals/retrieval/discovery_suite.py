"""Synthetic discovery requests. Only query is model input, never the rubric.

Split on the authored premise before adding preferences. Each group shares
a premise, so resample by scenario. These are requests without judgments.
"""

import argparse
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

# Each phrase must work after "anime about ...". Keep related premises in one
# split. The broad genre requests are held out as a separate eval slice.
_TRAIN = {
    "action": (
        "bounty hunters",
        "fighting tournaments",
        "ninjas",
        "a prison break",
        "a bodyguard on a mission",
        "giant robot battles",
    ),
    "adventure": (
        "treasure hunters",
        "a trip around the world",
        "mountain climbing",
        "crossing a desert",
        "exploring caves",
        "a quest to cure a disease",
    ),
    "comedy": (
        "practical jokes",
        "a terrible magician",
        "a comedy duo",
        "an unlucky hero",
        "ridiculous school rules",
        "a clumsy spy",
    ),
    "drama": (
        "life in an orphanage",
        "a troubled marriage",
        "a family in debt",
        "losing a parent",
        "an acting career",
        "a custody battle",
    ),
    "fantasy": (
        "dragon riders",
        "a magic academy",
        "talking animals",
        "a fairytale kingdom",
        "a cursed sword",
        "a party of healers",
    ),
    "horror": (
        "zombies",
        "a haunted hospital",
        "a killer doll",
        "a monster in the woods",
        "vampire attacks",
        "a spreading curse",
    ),
    "mystery": (
        "a locked room murder",
        "an amateur sleuth",
        "a stolen painting",
        "anonymous threats",
        "an undercover detective",
        "a missing heir",
    ),
    "romance": (
        "a love triangle",
        "a fake relationship",
        "long distance love",
        "a secret crush",
        "a blind date",
        "a couple from rival families",
    ),
    "sci-fi": (
        "terraforming",
        "genetic engineering",
        "life on a space station",
        "a runaway space probe",
        "a cyborg",
        "a trip to the moon",
    ),
    "slice of life": (
        "a seaside café",
        "everyday life on a farm",
        "a knitting club",
        "running a bookstore",
        "a pet cat",
        "commuting to work",
    ),
    "sports": (
        "soccer",
        "boxing",
        "archery",
        "gymnastics",
        "skateboarding",
        "rugby",
    ),
    "supernatural": (
        "exorcists",
        "a guardian angel",
        "predicting the future",
        "shapeshifters",
        "a sixth sense",
        "demon hunters",
    ),
}

_EVAL = {
    "action": (
        "street fights",
        "samurai duels",
        "martial arts",
        "a bank heist",
        "gang wars",
        "assassins",
        "a rescue mission",
        "superheroes",
        "a rebellion",
        "fighting giant monsters",
        "military pilots",
    ),
    "adventure": (
        "pirates",
        "a lost civilization",
        "surviving on an island",
        "exploring the ocean",
        "a road trip",
        "a journey home",
        "a search for a mythical creature",
        "explorers in the jungle",
        "travel by airship",
        "a dangerous expedition across the ice",
        "a voyage to the edge of the world",
    ),
    "comedy": (
        "a case of mistaken identity",
        "a chaotic family",
        "office pranks",
        "a talking pet getting into trouble",
        "a villain who keeps failing",
        "a ridiculous school club",
        "an embarrassing misunderstanding",
        "odd roommates",
        "a parody of magical girls",
        "a disastrous vacation",
        "an alien trying to fit in",
    ),
    "drama": (
        "a struggling musician",
        "a family reunion",
        "starting over after a disaster",
        "bullying",
        "living with a chronic illness",
        "a friendship falling apart",
        "a divorce",
        "a child growing up too fast",
        "a scandal",
        "an artist losing confidence",
        "a difficult adoption",
    ),
    "fantasy": (
        "witches",
        "reincarnation in another world",
        "elves",
        "a magical forest",
        "exploring dungeons",
        "alchemy",
        "a floating kingdom",
        "an enchanted library",
        "summoning familiars",
        "a quest to defeat a demon king",
        "a potion shop",
    ),
    "horror": (
        "a haunted school",
        "body horror",
        "a creepy village",
        "a cult",
        "a serial killer",
        "a cursed video",
        "a terrifying urban legend",
        "a deadly game",
        "possessed children",
        "a creature that eats people",
        "a nightmare that comes to life",
    ),
    "mystery": (
        "a disappearance",
        "a cold case",
        "a secret society",
        "a suspicious death",
        "a conspiracy",
        "a coded message",
        "a hidden identity",
        "a police investigation",
        "unexplained events at school",
        "a courtroom puzzle",
        "a witness with amnesia",
    ),
    "romance": (
        "first love",
        "childhood friends falling in love",
        "an arranged marriage",
        "a workplace romance",
        "a couple getting back together",
        "dating in college",
        "rivals who fall in love",
        "a newlywed couple",
        "a summer fling",
        "a royal romance",
        "love letters",
    ),
    "sci-fi": (
        "time travel",
        "artificial intelligence",
        "an alien invasion",
        "clones",
        "parallel universes",
        "space exploration",
        "a dystopian future",
        "uploading memories",
        "a colony on Mars",
        "surveillance technology",
        "living in a simulation",
    ),
    "slice of life": (
        "camping",
        "home cooking",
        "small town life",
        "gardening",
        "a school festival",
        "living alone",
        "raising a kid",
        "a neighborhood shop",
        "a photography club",
        "moving to a new city",
        "looking after a dog",
    ),
    "sports": (
        "baseball",
        "volleyball",
        "basketball",
        "swimming",
        "tennis",
        "cycling",
        "figure skating",
        "distance running",
        "badminton",
        "motor racing",
        "table tennis",
    ),
    "supernatural": (
        "seeing ghosts",
        "a deal with a demon",
        "yokai",
        "reading minds",
        "a shrine spirit",
        "swapping bodies",
        "the afterlife",
        "telekinesis",
        "a god living among humans",
        "immortality",
        "an occult club",
    ),
}

# Rotate concrete criteria, not paraphrases. Each premise gets only one
# request per axis. Keep genre exclusions compatible with the premise.
_PREFERENCES = {
    "mood": (
        "chill and comfy",
        "bittersweet",
        "uplifting",
        "melancholy",
        "tense and suspenseful",
        "darkly funny",
        "nostalgic",
        "surreal",
    ),
    "character": (
        "a female lead",
        "an antihero",
        "a shy protagonist",
        "a clever underdog",
        "an unlikely hero",
        "a morally ambiguous lead",
        "a big ensemble cast",
    ),
    "relationship": (
        "a strong sibling bond",
        "a mentor and student",
        "a found family",
        "a bitter rivalry",
        "an unlikely friendship",
        "a close group of friends",
    ),
    "pacing": (
        "slow and atmospheric",
        "fast-paced",
        "episodic",
        "a slow burn",
        "packed with twists",
        "told out of order",
    ),
    "theme": (
        "forgiveness",
        "growing up",
        "ambition",
        "trust",
        "sacrifice",
        "identity",
        "belonging",
        "learning to accept failure",
        "grief",
    ),
}
_EXCLUSIONS = {
    "action": "romance",
    "adventure": "horror",
    "comedy": "romance",
    "drama": "fantasy",
    "fantasy": "horror",
    "horror": "comedy",
    "mystery": "supernatural",
    "romance": "comedy",
    "sci-fi": "romance",
    "slice of life": "fantasy",
    "sports": "romance",
    "supernatural": "horror",
}
_FORMATS = (
    ("movie", None, "movies only"),
    ("tv", None, "TV series only"),
    ("movie", 7200, "a movie under two hours"),
    ("tv", 1200, "a TV series with episodes under 20 minutes"),
)
_OPENINGS = ("{}", "Any recs for {}?", "I want {}", "Can you recommend {}?")


def _requests(
    category: str, topic: str, index: int
) -> Iterator[tuple[str, str, str, dict[str, str | int]]]:
    base = f"anime about {topic}" if topic else f"{category} anime"
    yield "premise", base, topic or category, {}
    for intent, options in _PREFERENCES.items():
        value = options[index % len(options)]
        if intent == "mood" and category == "horror":
            value = ("disturbing", "claustrophobic", "eerie")[index % 3]
        elif intent == "mood" and category in {"action", "mystery", "sports"}:
            value = ("gritty", "tense and suspenseful", "high energy", "darkly funny")[
                index % 4
            ]
        elif intent == "mood" and category == "drama":
            value = ("bittersweet", "melancholy", "hopeful")[index % 3]
        elif intent == "mood" and category == "slice of life":
            value = (
                ("warm", "nostalgic", "gentle")[index % 3]
                if topic
                else "chill and comfy"
            )
        match intent:
            case "pacing":
                text = f"{base}, {('preferably', 'ideally', 'something')[index % 3]} {value}"
            case "mood":
                text = f"{value} {base}"
            case "theme":
                text = f"{base}, {('ideally exploring', 'with themes of', 'focused on')[index % 3]} {value}"
            case _:
                text = f"{base}, {('featuring', 'preferably with', 'focused on')[index % 3]} {value}"
        yield intent, text, value, {}
    excluded = _EXCLUSIONS[category]
    wording = "supernatural elements" if excluded == "supernatural" else excluded
    yield "exclusion", f"{base}, no {wording}", wording, {"exclude": excluded}
    medium, seconds, criterion = _FORMATS[index % len(_FORMATS)]
    constraints: dict[str, str | int] = {"format": medium}
    if seconds is not None:
        constraints["duration_lt_seconds"] = seconds
    yield "format", f"{base}, {criterion}", criterion, constraints


def rows() -> Iterator[dict[str, object]]:
    """Generate discovery-v1. Apply split before exporting training data."""
    for split, groups in (("train", _TRAIN), ("eval", _EVAL)):
        for category, topics in groups.items():
            for topic in topics if split == "train" else ("", *topics):
                key = f"{category}/{topic}"
                scenario = hashlib.sha256(key.encode()).hexdigest()[:16]
                index = int(scenario, 16)
                for offset, (intent, text, focus, constraints) in enumerate(
                    _requests(category, topic, index)
                ):
                    opening = _OPENINGS[((index >> 8) + offset) % len(_OPENINGS)]
                    yield {
                        "qid": f"discovery-v1-{scenario}-{intent}",
                        "scenario": scenario,
                        "split": split,
                        "category": category,
                        "intent": intent,
                        "query": opening.format(text),
                        "topic": topic or category,
                        "focus": focus,
                        "constraints": constraints,
                    }


def implicit_rows() -> Iterator[dict[str, object]]:
    """Keep both expressions of the same need together. No target genre."""
    for line in Path(__file__).with_name("implicit.jsonl").read_text().splitlines():
        group = json.loads(line)
        for variant in ("direct", "indirect"):
            yield {
                "qid": f"implicit-v1-{group['scenario']}-{variant}",
                "scenario": group["scenario"],
                "split": group["split"],
                "intent": "implicit",
                "variant": variant,
                "query": group[variant],
                "constraints": {},
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("train", "eval"))
    parser.add_argument("--implicit", action="store_true")
    args = parser.parse_args()
    for row in implicit_rows() if args.implicit else rows():
        if row["split"] == args.split:
            print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
