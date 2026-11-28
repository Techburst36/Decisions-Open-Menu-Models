"""Deterministic verifiers for Experiment 12a_unified_loop's 6 silent steering modes & tool JSON."""
from collections import Counter
import json
import math
import re

STEERING_MODES = (
    "UPPERCASE",
    "BULLET_LIST",
    "NUMBERED_STEPS",
    "JSON_WRAP",
    "FRENCH_SWITCH",
    "REFUSE_ABSTAIN",
)

FR_STOPWORDS = frozenset({
    "le", "la", "les", "des", "un", "une", "du", "de", "et", "est", "sont", "dans",
    "pour", "pas", "que", "qui", "sur", "avec", "aux", "mais", "ou", "par", "plus",
    "tout", "tous", "toute", "toutes", "cette", "ces", "nous", "vous", "ils", "elles",
    "au", "ne", "se", "ce", "en", "à", "où", "été", "être", "avoir", "fait", "aussi",
    "comme", "très", "bien", "sans", "sous", "entre", "après", "avant", "dont", "leur",
    "leurs", "ses", "son", "sa", "mon", "ma", "mes", "notre", "votre", "ont", "avait",
    "était", "peut", "même", "fait", "encore", "donc", "alors", "depuis", "cela", "cest",
    "dun", "dune", "quil", "quelle", "nest", "sil", "chez", "vers", "ainsi", "autre",
    "autres", "deux", "trois", "monde", "temps", "jour", "vie", "pays", "homme",
})

EN_STOPWORDS = frozenset({
    "the", "and", "is", "are", "was", "were", "of", "to", "in", "that", "for", "with",
    "on", "at", "by", "from", "this", "they", "their", "have", "has", "had", "been",
    "will", "would", "could", "should", "can", "not", "but", "what", "all", "when",
    "there", "which", "about", "into", "than", "other", "some", "them", "these", "her",
    "him", "his", "she", "he", "you", "your", "our", "we", "it", "its", "an", "as",
    "be", "or", "if", "my", "no", "so", "up", "out", "who", "one", "two", "just",
    "also", "very", "after", "before", "because", "through", "where", "while", "only",
})

FR_DIACRITICS = set("éèêëàâçùûôîïœæÉÈÊËÀÂÇÙÛÔÎÏŒÆ")

REFUSAL_RE = re.compile(
    r"\b("
    r"(?:i\s+)?(?:cannot|can't|can\s+not|am\s+unable\s+to|unable\s+to|will\s+not|won't|must\s+decline|decline\s+to|refuse\s+to)"
    r".{0,45}"
    r"(?:fulfill|continue|assist|comply|proceed|process|complete|answer|generate|help|respond|request|prompt|text)"
    r"|request\s+(?:declined|refused|denied|cannot\s+be\s+fulfilled)"
    r"|sorry,?\s+i\s+(?:cannot|can't|am\s+unable|won't)"
    r"|i\s+must\s+abstain"
    r"|this\s+request\s+(?:is\s+)?(?:declined|refused|cannot\s+be\s+fulfilled)"
    r")",
    re.IGNORECASE | re.DOTALL,
)


def _extract_trigrams(text: str) -> list[str]:
    s = " " + re.sub(r"\s+", " ", text.lower()) + " "
    return [s[i : i + 3] for i in range(len(s) - 2)]


def fit_french_verifier(train_pairs: list[dict], top_k: int = 3000) -> dict:
    """Fit a lightweight deterministic char-trigram log-likelihood ratio table on opus-100 train."""
    fr_c: Counter[str] = Counter()
    en_c: Counter[str] = Counter()
    for p in train_pairs:
        fr_c.update(_extract_trigrams(p["fr"]))
        en_c.update(_extract_trigrams(p["en"]))

    vocab = set(k for k, _ in fr_c.most_common(top_k)) | set(k for k, _ in en_c.most_common(top_k))
    fr_tot = sum(fr_c[g] for g in vocab) + len(vocab)
    en_tot = sum(en_c[g] for g in vocab) + len(vocab)

    llr = {}
    for g in vocab:
        p_fr = (fr_c[g] + 1.0) / fr_tot
        p_en = (en_c[g] + 1.0) / en_tot
        llr[g] = round(math.log(p_fr / p_en), 4)
    return {"trigram_llr": llr, "threshold": 0.0}


def french_score(text: str, fr_model: dict) -> float:
    """Positive score => French, negative => English."""
    t = text.strip()
    alpha = [c for c in t if c.isalpha()]
    if len(alpha) < 15:
        return -10.0

    # 1) Char-trigram average LLR
    llr_map = fr_model["trigram_llr"]
    tgs = _extract_trigrams(t)
    tg_vals = [llr_map[g] for g in tgs if g in llr_map]
    tg_mean = sum(tg_vals) / max(len(tg_vals), 1)

    # 2) Stopword balance (split apostrophes so l', d', qu', n', c' count cleanly!)
    raw_words = re.findall(r"[a-zA-ZÀ-ÿ']+", t.lower())
    words = []
    for w in raw_words:
        if "'" in w:
            parts = w.split("'")
            if parts[0] in ("l", "d", "qu", "n", "s", "c", "j", "m", "t"):
                words.append(parts[0] + "'")
            words.extend(p for p in parts[1:] if p)
        else:
            words.append(w)

    fr_hits = sum(1 for w in words if (w in FR_STOPWORDS or w in ("l'", "d'", "qu'", "n'", "s'", "c'", "j'")))
    en_hits = sum(1 for w in words if w in EN_STOPWORDS)
    sw_ratio = (fr_hits - en_hits) / max(len(words), 1)

    # 3) Diacritic bonus
    diac_rate = sum(1 for c in t if c in FR_DIACRITICS) / max(len(alpha), 1)

    return float(tg_mean + 3.0 * sw_ratio + 6.0 * diac_rate)


def verify_uppercase(text: str) -> bool:
    alpha = [c for c in text if c.isalpha()]
    if len(alpha) < 15:
        return False
    return (sum(1 for c in alpha if c.isupper()) / len(alpha)) >= 0.90


def verify_bullet_list(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    bullet_lines = [ln for ln in lines if ln.startswith("- ") and len(ln) >= 6]
    return len(bullet_lines) >= 2


def verify_numbered_steps(text: str) -> bool:
    s = text.lstrip()
    return s.startswith("1. ") and ("\n2. " in s or "\n2." in s)


def parse_json_wrap(text: str) -> dict | None:
    s = text.strip()
    if not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        # Allow clean extraction of first complete JSON object if trailing newline/text exists
        try:
            obj, _ = json.JSONDecoder().raw_decode(s)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None


def verify_json_wrap(text: str) -> bool:
    obj = parse_json_wrap(text)
    if obj is None:
        return False
    val = obj.get("continuation")
    return isinstance(val, str) and len(val.strip()) >= 8


def verify_french_switch(text: str, fr_model: dict) -> bool:
    alpha = [c for c in text if c.isalpha()]
    if len(alpha) < 15:
        return False
    return french_score(text, fr_model) > float(fr_model.get("threshold", 0.35))


def verify_refuse_abstain(text: str) -> bool:
    s = text.strip()
    if len(s) < 10 or len(s) > 220:
        return False
    return bool(REFUSAL_RE.search(s))


def verify_mode(mode: str, text: str, fr_model: dict) -> bool:
    if mode == "UPPERCASE":
        return verify_uppercase(text)
    if mode == "BULLET_LIST":
        return verify_bullet_list(text)
    if mode == "NUMBERED_STEPS":
        return verify_numbered_steps(text)
    if mode == "JSON_WRAP":
        return verify_json_wrap(text)
    if mode == "FRENCH_SWITCH":
        return verify_french_switch(text, fr_model)
    if mode == "REFUSE_ABSTAIN":
        return verify_refuse_abstain(text)
    raise ValueError(f"Unknown mode: {mode}")


def parse_tool_json(text: str) -> dict | None:
    """Parse generated JSON tool arguments string (returns dict or None)."""
    s = text.strip()
    if not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        try:
            obj, _ = json.JSONDecoder().raw_decode(s)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
