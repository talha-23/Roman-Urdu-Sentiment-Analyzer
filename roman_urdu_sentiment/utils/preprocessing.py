import re

WORD_MAP = {
    # Negations
    "nai": "nahi",
    "nhi": "nahi",
    "ni": "nahi",
    "nhn": "nahi",
    "nahe": "nahi",
    "nahee": "nahi",
    "nahin": "nahi",
    # Intensifiers & auxiliary verbs
    "boht": "bohat",
    "bht": "bohat",
    "bhot": "bohat",
    "buhat": "bohat",
    "hn": "hai",
    "hy": "hai",
    "ha": "hai",
    "hen": "hain",
    "hein": "hain",
    "h": "hai",
    # Common Roman Urdu words
    "ksi": "kisi",
    "kse": "kisi",
    "kisi": "kisi",
    "mje": "mujhe",
    "mjhe": "mujhe",
    "mujhy": "mujhe",
    "mujy": "mujhe",
    "sy": "se",
    "say": "se",
    "k": "ke",
    "ky": "ke",
    "b": "bhi",
    "bh": "bhi",
    "ur": "aur",
    "or": "aur",
    "lakin": "lekin",
    "lkn": "lekin",
    "magar": "lekin",
    "pr": "par",
    "per": "par",
    # Positive / Neutral / Negative adjectives
    "acha": "acha",
    "achha": "acha",
    "accha": "acha",
    "achi": "achi",
    "achhi": "achi",
    "acchi": "achi",
    "achay": "ache",
    "ache": "ache",
    "thek": "theek",
    "thik": "theek",
    "thk": "theek",
    "guzara": "guzara",
    "normal": "normal",
    "average": "average",
    "bekaar": "bekar",
    "bkwass": "bekar",
    "bakwas": "bekar",
    "bakwaas": "bekar",
    "fazool": "fazool",
    "fazol": "fazool",
    "kharab": "kharab",
    "khraab": "kharab",
    "ghatiya": "ghatiya",
    "ghatia": "ghatiya",
    "zabardast": "zabardast",
    "zbrdst": "zabardast",
    "ala": "aala",
    "aala": "aala",
    "behtreen": "behtareen",
    "behtarin": "behtareen",
    "pasand": "pasand",
    "psnd": "pasand",
    "mutmaen": "mutmain",
    "mutmain": "mutmain",
    "satisfied": "mutmain",
    "zya": "zaya",
    "zaaya": "zaya",
    "zaya": "zaya",
}

NEGATION_TOKENS = {"nahi", "mat", "no", "not", "never", "neither", "begair", "baghair"}
DEFECT_TOKENS = {
    "toota", "tota", "kharab", "khraab", "damage", "damaged", "fake",
    "nakli", "issue", "masla", "defect", "defective", "scratch", "ganda", "gandi", "buri", "bura"
}
CLAUSE_BREAKS = {"lekin", "magar", "par", "but", "however", "jabke", "jbke", "aur"}
SKIP_NEG_TAG = {
    "hai", "hain", "tha", "thi", "the", "ho", "hota", "hoti", "howa", "hua", "hui",
    "bhi", "ka", "ki", "ke", "ko", "se", "mein", "par", "aur", "ya"
}


def normalize_tokens(text: str) -> list[str]:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [WORD_MAP.get(w, w) for w in text.split()]

    # Distinguish "na X na Y" (neither X nor Y -> neutral balance) from single "na" (negation)
    if tokens.count("na") >= 2:
        tokens = ["neither_nor" if w == "na" else w for w in tokens]
    else:
        tokens = ["nahi" if w == "na" else w for w in tokens]

    return tokens


def apply_negation_scope(tokens: list[str], backward_window: int = 3, forward_window: int = 1) -> list[str]:
    n = len(tokens)
    tag_type = [None] * n

    for i, tok in enumerate(tokens):
        if tok in NEGATION_TOKENS:
            for j in range(max(0, i - backward_window), i):
                if tokens[j] in CLAUSE_BREAKS:
                    break
                if tokens[j] not in NEGATION_TOKENS and tokens[j] not in SKIP_NEG_TAG and len(tokens[j]) > 1:
                    tag_type[j] = "NO_DEFECT" if tokens[j] in DEFECT_TOKENS else "NEG"
            for j in range(i + 1, min(n, i + 1 + forward_window)):
                if tokens[j] in CLAUSE_BREAKS:
                    break
                if tokens[j] not in NEGATION_TOKENS and tokens[j] not in SKIP_NEG_TAG and len(tokens[j]) > 1:
                    tag_type[j] = "NO_DEFECT" if tokens[j] in DEFECT_TOKENS else "NEG"

    result = []
    for i, tok in enumerate(tokens):
        if tag_type[i] == "NO_DEFECT":
            result.append("no_defect_theek")
        elif tag_type[i] == "NEG":
            result.append(f"{tok}_NEG")
        else:
            result.append(tok)
    return result


def clean_text(review: str) -> str:
    tokens = normalize_tokens(review)
    tokens = apply_negation_scope(tokens)
    return " ".join(tokens)


def clean_text_bert(review: str) -> str:
    text = str(review).strip()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    normalized = []
    for w in words:
        core = re.sub(r"^[^a-zA-Z0-9]+|[^a-zA-Z0-9]+$", "", w).lower()
        if core in WORD_MAP:
            suffix = w[len(core):] if w.lower().startswith(core) else ""
            normalized.append(WORD_MAP[core] + suffix)
        else:
            normalized.append(w)
    return " ".join(normalized)