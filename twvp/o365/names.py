"""Objects365 category name -> natural singular/plural phrases for questions."""
from __future__ import annotations

# Categories whose names are vague catch-alls; never ask about them.
SKIP_PREFIXES = ("other ",)
# Uncountable, collective, or ambiguous as a counting target.
SKIP = {"green vegetables", "rice", "carpet", "canned", "toiletry", "cleaning products", "cosmetics",
        "candy", "chips", "nuts", "pasta", "noddles", "dessert", "french", "green beans", "grape",
        "crane", "machinery vehicle", "converter", "extractor", "game board", "target", "curling",
        "tissue", "napkin", "toilet paper", "notepaper", "folder", "tape", "cheese", "steak",
        "meat ball", "lettuce", "cabbage", "red cabbage", "green onion", "asparagus", "okra",
        "broccoli", "scale", "brush", "billards", "baozi", "sushi", "dumpling", "spring rolls", "mask",
        "cabinet/shelf", "flower", "awning"}  # fuzzy extent / overlapping boxes

# Exact overrides: lowercase raw name -> (singular, plural). Filled from the v2 category list.
OVERRIDES: dict[str, tuple[str, str]] = {
    "person": ("person", "people"),
    "glasses": ("pair of glasses", "pairs of glasses"),
    "sneakers": ("sneaker", "sneakers"),
    "boots": ("boot", "boots"),
    "slippers": ("slipper", "slippers"),
    "gloves": ("glove", "gloves"),
    "street lights": ("street light", "street lights"),
    "high heels": ("high heel", "high heels"),
    "leather shoes": ("leather shoe", "leather shoes"),
    "sandals": ("sandal", "sandals"),
    "skis": ("ski", "skis"),
    "scissors": ("pair of scissors", "pairs of scissors"),
    "tongs": ("pair of tongs", "pairs of tongs"),
    "pliers": ("pair of pliers", "pairs of pliers"),
    "chopsticks": ("chopstick", "chopsticks"),
    "head phone": ("headphone", "headphones"),
    "earphone": ("earphone", "earphones"),
    "mouse": ("mouse", "mice"),
    "fish": ("fish", "fish"),
    "sheep": ("sheep", "sheep"),
    "deer": ("deer", "deer"),
    "antelope": ("antelope", "antelopes"),
    "goose": ("goose", "geese"),
    "knife": ("knife", "knives"),
    "wolf": ("wolf", "wolves"),
    "leaf": ("leaf", "leaves"),
    "shelf": ("shelf", "shelves"),
    "cabinet/shelf": ("cabinet or shelf", "cabinets and shelves"),
    "monitor/tv": ("monitor or TV", "monitors and TVs"),
    "tv": ("TV", "TVs"),
    "dvd": ("DVD", "DVDs"),
    "suv": ("SUV", "SUVs"),
    "cd": ("CD", "CDs"),
    "router/modem": ("router or modem", "routers and modems"),
    "luggage": ("piece of luggage", "pieces of luggage"),
    "pasta": ("serving of pasta", "servings of pasta"),
    "noodles": ("serving of noodles", "servings of noodles"),
    "french fries": ("french fry", "french fries"),
    "dumbbell": ("dumbbell", "dumbbells"),
    # typo / phrasing fixes in the raw Objects365 v2 names
    "moniter/tv": ("monitor or TV", "monitors and TVs"),
    "bakset": ("basket", "baskets"),
    "ballon": ("balloon", "balloons"),
    "hotair ballon": ("hot-air balloon", "hot-air balloons"),
    "dinning table": ("dining table", "dining tables"),
    "skiboard": ("ski", "skis"),
    "mushroon": ("mushroom", "mushrooms"),
    "campel": ("camel", "camels"),
    "buttefly": ("butterfly", "butterflies"),
    "tape measur/ ruler": ("tape measure or ruler", "tape measures and rulers"),
    "table teniis paddle": ("table tennis paddle", "table tennis paddles"),
    "table tennis": ("table tennis ball", "table tennis balls"),
    "extention cord": ("extension cord", "extension cords"),
    "hamimelon": ("cantaloupe", "cantaloupes"),
    "formula 1": ("Formula 1 car", "Formula 1 cars"),
    "cigar/cigarette": ("cigar or cigarette", "cigars and cigarettes"),
    "soccer": ("soccer ball", "soccer balls"),
    "tennis": ("tennis ball", "tennis balls"),
    "basketball": ("basketball", "basketballs"),
    "american football": ("American football", "American footballs"),
    "trash bin can": ("trash can", "trash cans"),
    "handbag/satchel": ("handbag", "handbags"),
    "picture/frame": ("picture frame", "picture frames"),
    "bowl/basin": ("bowl", "bowls"),
    "barrel/bucket": ("barrel or bucket", "barrels and buckets"),
    "pen/pencil": ("pen or pencil", "pens and pencils"),
    "orange/tangerine": ("orange", "oranges"),
    "blackboard/whiteboard": ("blackboard or whiteboard", "blackboards and whiteboards"),
    "cutting/chopping board": ("cutting board", "cutting boards"),
    "washing machine/drying machine": ("washing machine or dryer", "washing machines and dryers"),
    "wallet/purse": ("wallet or purse", "wallets and purses"),
    "cosmetics brush/eyeliner pencil": ("makeup brush", "makeup brushes"),
    "skating and skiing shoes": ("skate or ski boot", "skates and ski boots"),
    "tong": ("pair of tongs", "pairs of tongs"),
    "poker card": ("playing card", "playing cards"),
    "kiwi fruit": ("kiwi fruit", "kiwi fruits"),
    "tea pot": ("teapot", "teapots"),
    "computer box": ("computer tower", "computer towers"),
    "power outlet": ("power outlet", "power outlets"),
    "wild bird": ("bird", "birds"),
    "egg": ("egg", "eggs"),
    "potato": ("potato", "potatoes"),
    "tomato": ("tomato", "tomatoes"),
    "mango": ("mango", "mangoes"),
    "radish": ("radish", "radishes"),
    "binoculars": ("pair of binoculars", "pairs of binoculars"),
    "lifesaver": ("life buoy", "life buoys"),
    "hoverboard": ("hoverboard", "hoverboards"),
    "cue": ("pool cue", "pool cues"),
    "recorder": ("recorder", "recorders"),
    "seal": ("seal", "seals"),
    "remote": ("remote control", "remote controls"),
    "telephone": ("telephone", "telephones"),
    "rickshaw": ("rickshaw", "rickshaws"),
    "goldfish": ("goldfish", "goldfish"),
    "shrimp": ("shrimp", "shrimp"),
    "scallop": ("scallop", "scallops"),
    "yak": ("yak", "yaks"),
}

_ES = ("s", "x", "z", "ch", "sh")


def pluralize(word: str) -> str:
    w = word
    if w.endswith("y") and len(w) > 1 and w[-2] not in "aeiou":
        return w[:-1] + "ies"
    if w.endswith(_ES):
        return w + "es"
    return w + "s"


def phrase(raw: str) -> tuple[str, str] | None:
    """-> (singular, plural), or None if the category should not be asked about."""
    key = " ".join(raw.strip().lower().split())
    if key.startswith(SKIP_PREFIXES) or key in SKIP:
        return None
    if key in OVERRIDES:
        return OVERRIDES[key]
    if "/" in key:  # "cup/glass"-style names: keep both readings
        parts = [p.strip() for p in key.split("/") if p.strip()]
        return (" or ".join(parts), " and ".join(pluralize_phrase(p) for p in parts))
    return key, pluralize_phrase(key)


def pluralize_phrase(p: str) -> str:
    if p in OVERRIDES:
        return OVERRIDES[p][1]
    words = p.split()
    words[-1] = OVERRIDES.get(words[-1], (None, pluralize(words[-1])))[1]
    return " ".join(words)
