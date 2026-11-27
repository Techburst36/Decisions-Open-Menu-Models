#!/usr/bin/env python3
"""Build the 150-word disjoint dynamic vocabulary split and glosses.json for experiment 09.

Reuses experiments/01_unified_menu/data/tinystories/{vocab.json,data.npz}.
Outputs experiments/09_disjoint_menu/glosses.json.

Hard assertions:
  - Exactly 150 distinct-lemma single-token content words (90 nouns, 30 verbs, 30 adjs)
  - Solid counts in both train (>= 1,200) and val (>= 15)
  - Deterministic fixed-seed split (seed=42) -> 100 train_dynamic + 50 zero_shot_dynamic
  - Every gloss is 2-5 words, tokenizes with 0 <unk> tokens, contains NONE of the 150
    dynamic words, and contains NO obvious morphological copy of any target word
    (or any of the 150 dynamic words).
"""
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "01_unified_menu" / "data" / "tinystories"
sys.path.insert(0, str(HERE.parent / "01_unified_menu"))
from menus import UNK, Vocab  # noqa: E402


# 150 frequent, clean single-token content words in TinyStories (90 nouns, 30 verbs, 30 adjs).
# Every word is a distinct lemma (no plural/tense pairs inside the 150).
# Core hypernyms and basic defining words (animal, pet, creature, person, place, thing,
# water, food, snack, treat, home, room, color, sound, small, big, little, good, bad,
# nice, kind, happy, sad, etc.) remain in V_base so glosses stay natural and well-grounded.
WORDS_AND_GLOSSES = [
    # --- 90 NOUNS ---
    # Animals (18)
    ("dog", "noun", "pet animal that barks"),
    ("cat", "noun", "furry pet with soft paws"),
    ("bird", "noun", "animal with wings and feathers"),
    ("bear", "noun", "huge furry wild woods animal"),
    ("fish", "noun", "water animal living under sea"),
    ("frog", "noun", "small hopping water creature"),
    ("mouse", "noun", "tiny furry creature eating seeds"),
    ("rabbit", "noun", "fluffy hopping animal eating carrots"),
    ("squirrel", "noun", "fluffy animal eating tiny nuts"),
    ("lion", "noun", "huge wild king of animals"),
    ("duck", "noun", "floating water animal with beak"),
    ("owl", "noun", "wise night creature with wings"),
    ("butterfly", "noun", "lovely flying bug with wings"),
    ("snake", "noun", "long creature without legs"),
    ("cow", "noun", "big animal giving fresh milk"),
    ("elephant", "noun", "giant animal with long trunk"),
    ("turtle", "noun", "slow animal wearing hard shell"),
    ("bee", "noun", "flying insect making sweet honey"),

    # Places (16)
    ("park", "noun", "open outside grass play area"),
    ("house", "noun", "building where a family lives"),
    ("garden", "noun", "outside yard where plants grow"),
    ("forest", "noun", "big wild land with woods"),
    ("town", "noun", "busy place with many buildings"),
    ("pond", "noun", "small calm pool of water"),
    ("store", "noun", "shop where people buy things"),
    ("kitchen", "noun", "room where people cook food"),
    ("hill", "noun", "high grass pile of land"),
    ("castle", "noun", "big stone home for king"),
    ("farm", "noun", "country land growing fresh food"),
    ("beach", "noun", "sand beside the wide ocean"),
    ("lake", "noun", "wide calm body of water"),
    ("river", "noun", "long stream of moving water"),
    ("village", "noun", "small quiet place of homes"),
    ("school", "noun", "place where children go study"),

    # Vehicles & Transport (6)
    ("car", "noun", "fast four wheels road vehicle"),
    ("truck", "noun", "big strong large road vehicle"),
    ("boat", "noun", "wooden ship floating on water"),
    ("train", "noun", "long machine moving on tracks"),
    ("bike", "noun", "two wheels pedal ride"),
    ("plane", "noun", "flying machine in the sky"),

    # Toys, Furniture & Everyday Objects (26)
    ("ball", "noun", "round bouncing play object"),
    ("box", "noun", "square chest with a lid"),
    ("door", "noun", "moving wood opening into room"),
    ("slide", "noun", "smooth playground ride going down"),
    ("hat", "noun", "soft cap on the head"),
    ("bed", "noun", "soft mattress with warm blanket"),
    ("book", "noun", "paper pages people read stories"),
    ("stick", "noun", "thin piece of fallen wood"),
    ("bag", "noun", "soft sack carrying things"),
    ("doll", "noun", "small play figure for children"),
    ("table", "noun", "flat furniture with four legs"),
    ("dress", "noun", "long lovely piece of clothes"),
    ("window", "noun", "clear glass opening in wall"),
    ("nest", "noun", "cozy twigs home in branches"),
    ("chair", "noun", "wooden seat with four legs"),
    ("tower", "noun", "very high steep stone building"),
    ("key", "noun", "metal tool opening a lock"),
    ("balloon", "noun", "floating air filled rubber bubble"),
    ("bowl", "noun", "deep round dish holding food"),
    ("bottle", "noun", "glass jar holding cold drink"),
    ("cup", "noun", "small mug for a drink"),
    ("pot", "noun", "deep metal pan for cooking"),
    ("fence", "noun", "wooden wall gate around yard"),
    ("spoon", "noun", "small metal tool for soup"),
    ("coin", "noun", "small round piece of money"),
    ("phone", "noun", "ringing telephone for calling people"),

    # Nature, Food & Events (16)
    ("tree", "noun", "big wood plant with leaves"),
    ("flower", "noun", "lovely blooming plant with petals"),
    ("rock", "noun", "hard tough piece of stone"),
    ("cake", "noun", "sweet baked birthday treat"),
    ("apple", "noun", "sweet crunchy round fruit"),
    ("candy", "noun", "small sweet sugar treat"),
    ("cheese", "noun", "tasty soft snack from milk"),
    ("juice", "noun", "sweet fresh fruit drink"),
    ("dinner", "noun", "warm evening family meal"),
    ("rain", "noun", "water drops falling from clouds"),
    ("wind", "noun", "moving air blowing outside"),
    ("ice", "noun", "hard cold frozen water"),
    ("storm", "noun", "wild bad weather with thunder"),
    ("party", "noun", "fun birthday time with music"),
    ("gift", "noun", "wrapped present given with love"),
    ("treasure", "noun", "hidden chest of gold jewels"),

    # People & Characters (8)
    ("girl", "noun", "young daughter child"),
    ("boy", "noun", "young son child"),
    ("man", "noun", "grown dad person"),
    ("lady", "noun", "polite grown woman"),
    ("baby", "noun", "very young tiny infant"),
    ("brother", "noun", "son child of same parents"),
    ("sister", "noun", "daughter child of same parents"),
    ("monster", "noun", "huge wild mean giant creature"),

    # --- 30 VERBS ---
    # Past-tense verbs (20)
    ("smiled", "verb", "grinned happily with joy"),
    ("laughed", "verb", "giggled loudly with fun"),
    ("hugged", "verb", "held close with warm arms"),
    ("jumped", "verb", "hopped high off the ground"),
    ("nodded", "verb", "moved head down in agreement"),
    ("thanked", "verb", "felt grateful and praised kindly"),
    ("climbed", "verb", "went up higher using hands"),
    ("cried", "verb", "dropped sad wet tears"),
    ("clapped", "verb", "cheered hitting both hands together"),
    ("grabbed", "verb", "took hold fast and tight"),
    ("waved", "verb", "shook hand saying hello"),
    ("danced", "verb", "moved happily along to music"),
    ("rolled", "verb", "turned over and over fast"),
    ("arrived", "verb", "came to a place finally"),
    ("shouted", "verb", "yelled out in loud voice"),
    ("replied", "verb", "answered back after someone spoke"),
    ("decided", "verb", "chose a clear good plan"),
    ("remembered", "verb", "knew a past thought again"),
    ("forgot", "verb", "lost a thought from mind"),
    ("promised", "verb", "gave a serious honest word"),

    # Base verbs (10)
    ("explore", "verb", "travel around seeing new places"),
    ("pretend", "verb", "imagine something not truly real"),
    ("join", "verb", "come together with a group"),
    ("visit", "verb", "go see someone at home"),
    ("fight", "verb", "argue or hit when mad"),
    ("bite", "verb", "chew down using sharp teeth"),
    ("draw", "verb", "make pictures using paper crayons"),
    ("learn", "verb", "study and know new things"),
    ("swim", "verb", "move fast through deep water"),
    ("sleep", "verb", "rest quietly with closed eyes"),

    # --- 30 ADJECTIVES ---
    # Colors (8)
    ("red", "adj", "bright color like fire"),
    ("blue", "adj", "clear color like sky"),
    ("green", "adj", "fresh color like grass"),
    ("yellow", "adj", "bright color like sun"),
    ("pink", "adj", "light soft rose color"),
    ("orange", "adj", "warm color like sunset"),
    ("brown", "adj", "dark color like wood"),
    ("purple", "adj", "rich dark grape color"),

    # Emotions & Mental States (12)
    ("scared", "adj", "feeling very afraid and nervous"),
    ("excited", "adj", "feeling very eager and thrilled"),
    ("angry", "adj", "feeling very mad and upset"),
    ("proud", "adj", "feeling great about good work"),
    ("surprised", "adj", "feeling sudden shock and wonder"),
    ("tired", "adj", "feeling weak wanting a nap"),
    ("hungry", "adj", "wanting to eat food soon"),
    ("curious", "adj", "eager to know and discover"),
    ("worried", "adj", "feeling anxious about bad news"),
    ("lonely", "adj", "feeling sad while all alone"),
    ("brave", "adj", "strong and not afraid"),
    ("silly", "adj", "acting playful and foolish"),

    # Physical & Descriptive Qualities (10)
    ("shiny", "adj", "bright and sparkling in light"),
    ("pretty", "adj", "very lovely to look at"),
    ("yummy", "adj", "very tasty and delicious"),
    ("funny", "adj", "making people giggle with jokes"),
    ("tall", "adj", "standing very high above others"),
    ("dirty", "adj", "covered in wet muddy spots"),
    ("heavy", "adj", "very hard to lift up"),
    ("broken", "adj", "cracked apart into ruined pieces"),
    ("smart", "adj", "very clever and quick thinking"),
    ("gentle", "adj", "very soft calm and kind"),
]


def _simple_morph_forms(word: str) -> set[str]:
    """Generate obvious morphological variants of `word` for overlap checking."""
    w = word.lower()
    forms = {w}
    # Plurals / 3rd person singular
    forms.add(w + "s")
    forms.add(w + "es")
    if w.endswith("y") and len(w) > 2:
        forms.add(w[:-1] + "ies")
        forms.add(w[:-1] + "ied")
        forms.add(w[:-1] + "ier")
        forms.add(w[:-1] + "iest")
        forms.add(w[:-1] + "ily")
    # -ed / -ing / -er / -est / -ly
    forms.add(w + "ed")
    forms.add(w + "ing")
    forms.add(w + "er")
    forms.add(w + "est")
    forms.add(w + "ly")
    if w.endswith("e") and len(w) > 2:
        forms.add(w + "d")
        forms.add(w + "r")
        forms.add(w + "st")
        forms.add(w[:-1] + "ing")
    # Doubled final consonant (e.g., hug -> hugged/hugging, hop -> hopped)
    if len(w) >= 3 and w[-1] in "bdfgklmnprstz":
        forms.add(w + w[-1] + "ed")
        forms.add(w + w[-1] + "ing")
        forms.add(w + w[-1] + "er")
        forms.add(w + w[-1] + "est")
        forms.add(w + w[-1] + "y")
    # Strip common suffixes to find root and regenerate
    roots = set()
    if w.endswith("ied") and len(w) > 4:
        roots.add(w[:-3] + "y")
    if w.endswith("ed") and len(w) > 4:
        r = w[:-2]
        roots.add(r)
        roots.add(r + "e")
        if len(r) >= 2 and r[-1] == r[-2]:
            roots.add(r[:-1])
    if w.endswith("ing") and len(w) > 5:
        r = w[:-3]
        roots.add(r)
        roots.add(r + "e")
        if len(r) >= 2 and r[-1] == r[-2]:
            roots.add(r[:-1])
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        roots.add(w[:-1])
    if w.endswith("ly") and len(w) > 4:
        roots.add(w[:-2])
    if w.endswith("y") and len(w) > 3:
        roots.add(w[:-1])
    for r in roots:
        forms.add(r)
        forms.add(r + "s")
        forms.add(r + "es")
        forms.add(r + "ed")
        forms.add(r + "d")
        forms.add(r + "ing")
        if r.endswith("e") and len(r) > 2:
            forms.add(r[:-1] + "ing")
        forms.add(r + "er")
        forms.add(r + "y")
        forms.add(r + "ly")
    # Irregular verb pairs
    irregulars = {
        "forgot": {"forget", "forgets", "forgetting", "forgotten"},
        "swim": {"swam", "swum", "swimming", "swims", "swimmer"},
        "sleep": {"slept", "sleeping", "sleeps", "sleepy"},
        "bite": {"bit", "bitten", "biting", "bites"},
        "fight": {"fought", "fighting", "fights"},
        "broken": {"break", "breaks", "broke", "breaking"},
        "cried": {"cry", "cries", "crying"},
        "worried": {"worry", "worries", "worrying"},
        "worry": {"worried", "worries", "worrying"},
    }
    if w in irregulars:
        forms |= irregulars[w]
    return forms


def main():
    vocab = Vocab.load(DATA_DIR / "vocab.json")
    z = np.load(DATA_DIR / "data.npz")
    chunks = z["chunks"]          # (78125, 257)
    val_chunks = z["val_chunks"]  # (789, 257)

    tr_counts = np.bincount(chunks[:, 1:].ravel(), minlength=len(vocab))
    va_counts = np.bincount(val_chunks[:, 1:].ravel(), minlength=len(vocab))

    assert len(WORDS_AND_GLOSSES) == 150, f"Expected 150 words, got {len(WORDS_AND_GLOSSES)}"
    words_only = [w for w, _, _ in WORDS_AND_GLOSSES]
    assert len(set(words_only)) == 150, "Duplicate words in list!"

    # Check no morphological duplicates among the 150 words themselves!
    morph_by_word = {w: _simple_morph_forms(w) for w in words_only}
    internal_conflicts = []
    for i, w1 in enumerate(words_only):
        for w2 in words_only[i + 1:]:
            if w2 in morph_by_word[w1] or w1 in morph_by_word[w2]:
                internal_conflicts.append((w1, w2))
    assert not internal_conflicts, f"Morphological sibling pairs inside the 150 words: {internal_conflicts}"

    # Verify single-token presence and train/val counts
    word_set = set(words_only)
    all_dyn_token_ids = set()
    entries = []
    count_issues = []
    for w, pos, gloss in WORDS_AND_GLOSSES:
        tok = " " + w
        assert tok in vocab.stoi, f"Word {tok!r} not in vocab!"
        tid = vocab.stoi[tok]
        assert vocab.encode(tok) == [tid], f"Word {tok!r} did not encode as single token!"
        tc, vc = int(tr_counts[tid]), int(va_counts[tid])
        if tc < 1200 or vc < 15:
            count_issues.append((w, tc, vc))
        all_dyn_token_ids.add(tid)
        entries.append({
            "word": w,
            "token": tok,
            "token_id": tid,
            "pos": pos,
            "gloss": gloss,
            "train_count": tc,
            "val_count": vc,
        })
    assert not count_issues, f"Words with insufficient train/val counts: {count_issues}"

    # Validate glosses strictly
    gloss_errors = []
    all_gloss_token_freqs = []
    for e in entries:
        w = e["word"]
        gloss = e["gloss"]
        gwords = gloss.split()
        if not (2 <= len(gwords) <= 5):
            gloss_errors.append(f"{w}: gloss length {len(gwords)} not in 2..5: {gloss!r}")
        # Encode with leading space so every word matches standard space-prefixed vocab tokens
        gids = vocab.encode(" " + gloss)
        if UNK in gids:
            bad = [gw for gw, gid in zip(gwords, gids) if gid == UNK]
            gloss_errors.append(f"{w}: gloss has <unk> for {bad} in {gloss!r}")
        if len(gids) != len(gwords):
            gloss_errors.append(f"{w}: gloss tokenized to {len(gids)} != {len(gwords)} tokens: {[vocab.itos[i] for i in gids]}")
        for gid in gids:
            if gid in all_dyn_token_ids:
                gloss_errors.append(f"{w}: gloss contains dynamic token {vocab.itos[gid]!r} in {gloss!r}")
        # Surface & morphological overlap check
        target_morph = morph_by_word[w]
        for gw in gwords:
            gl = gw.lower()
            if gl in word_set:
                gloss_errors.append(f"{w}: gloss word {gw!r} is in the 150 dynamic words: {gloss!r}")
            if gl in target_morph:
                gloss_errors.append(f"{w}: gloss word {gw!r} is a morphological copy of target {w!r}: {gloss!r}")
            # Also forbid obvious plural/inflected copies of ANY of the 150 dynamic words
            for dw, dforms in morph_by_word.items():
                if gl in dforms:
                    gloss_errors.append(f"{w}: gloss word {gw!r} is a morphological copy of dynamic word {dw!r}: {gloss!r}")
                    break
        e["gloss_token_ids"] = gids
        e["gloss_tokens"] = [vocab.itos[i] for i in gids]
        for gid in gids:
            all_gloss_token_freqs.append((int(tr_counts[gid]), vocab.itos[gid], w))

    if gloss_errors:
        print("GLOSS VALIDATION ERRORS:")
        for err in gloss_errors:
            print("  -", err)
        raise SystemExit(1)

    # Deterministic stratified split (seed=42): 100 train_dynamic, 50 zero_shot_dynamic
    # (60/30 nouns, 20/10 verbs, 20/10 adjs)
    rng = random.Random(42)
    by_pos = {"noun": [], "verb": [], "adj": []}
    for e in entries:
        by_pos[e["pos"]].append(e)
    assert len(by_pos["noun"]) == 90 and len(by_pos["verb"]) == 30 and len(by_pos["adj"]) == 30

    train_dyn, zs_dyn = [], []
    for pos_name, n_train in [("noun", 60), ("verb", 20), ("adj", 20)]:
        bucket = list(by_pos[pos_name])
        rng.shuffle(bucket)
        for e in bucket[:n_train]:
            e["split"] = "train_dynamic"
            train_dyn.append(e)
        for e in bucket[n_train:]:
            e["split"] = "zero_shot_dynamic"
            zs_dyn.append(e)

    assert len(train_dyn) == 100 and len(zs_dyn) == 50

    # Sort deterministically by token_id within each split
    train_dyn.sort(key=lambda x: x["token_id"])
    zs_dyn.sort(key=lambda x: x["token_id"])
    all_entries = train_dyn + zs_dyn

    # Measure window overflow statistics on train chunks for K = 16
    train_dyn_ids = set(e["token_id"] for e in train_dyn)
    zs_dyn_ids = set(e["token_id"] for e in zs_dyn)
    is_td = np.zeros(len(vocab), dtype=bool)
    for tid in train_dyn_ids:
        is_td[tid] = True
    is_zs = np.zeros(len(vocab), dtype=bool)
    for tid in zs_dyn_ids:
        is_zs[tid] = True

    # Check unique train_dynamic targets per 256-token train chunk (c[:, 1:])
    targets = chunks[:, 1:]
    td_mask = is_td[targets]
    n_td_occ = int(td_mask.sum())
    uniq_counts = []
    overflow_windows = 0
    overflow_targets = 0
    for row in targets:
        u = np.unique(row[is_td[row]])
        nu = len(u)
        uniq_counts.append(nu)
        if nu > 16:
            overflow_windows += 1
            # Count occurrences beyond the 16 kept
            # (In practice train.py randomly keeps 16, here upper-bound/approx by least frequent or average)
            kept = set(u[:16].tolist())
            overflow_targets += sum(1 for t in row if is_td[t] and int(t) not in kept)

    val_targets = val_chunks[:, 1:]
    val_td_occ = int(is_td[val_targets].sum())
    val_zs_occ = int(is_zs[val_targets].sum())
    val_base_occ = int((~is_td[val_targets] & ~is_zs[val_targets]).sum())

    # Print diagnostics
    all_gloss_token_freqs.sort()
    print(f"SUCCESS: 150 words validated with 0 <unk> and 0 overlap/morphological conflicts!")
    print(f"Split: {len(train_dyn)} train_dynamic, {len(zs_dyn)} zero_shot_dynamic")
    print(f"Train_dynamic counts: min_tr={min(e['train_count'] for e in train_dyn)}, "
          f"min_val={min(e['val_count'] for e in train_dyn)}, total_tr={sum(e['train_count'] for e in train_dyn):,}, "
          f"total_val={val_td_occ:,} ({val_td_occ / val_targets.size:.2%} of val)")
    print(f"Zero_shot_dynamic counts: min_tr={min(e['train_count'] for e in zs_dyn)}, "
          f"min_val={min(e['val_count'] for e in zs_dyn)}, total_tr={sum(e['train_count'] for e in zs_dyn):,}, "
          f"total_val={val_zs_occ:,} ({val_zs_occ / val_targets.size:.2%} of val)")
    print(f"V_base val targets: {val_base_occ:,} ({val_base_occ / val_targets.size:.2%} of val)")
    print(f"Train windows (78,125 x 256): mean unique train_dynamic={np.mean(uniq_counts):.2f}, "
          f"max={max(uniq_counts)}, p99={np.percentile(uniq_counts, 99):.1f}, "
          f"overflow (>16)={overflow_windows}/{len(targets)} ({overflow_windows / len(targets):.3%}), "
          f"overflow targets~={overflow_targets}/{n_td_occ} ({overflow_targets / max(1, n_td_occ):.3%})")
    print(f"Lowest-frequency gloss tokens (bottom 15):")
    for freq, tok, w in all_gloss_token_freqs[:15]:
        print(f"  {tok!r:16s} tr_count={freq:6d}  (used in gloss of {w!r})")

    print("\ntrain_dynamic words (100):")
    print(" ", [e["word"] for e in train_dyn])
    print("\nzero_shot_dynamic words (50):")
    print(" ", [e["word"] for e in zs_dyn])

    out = {
        "seed": 42,
        "vocab_size": len(vocab),
        "n_train_dynamic": len(train_dyn),
        "n_zero_shot_dynamic": len(zs_dyn),
        "n_v_base": len(vocab) - len(train_dyn) - len(zs_dyn),
        "train_dynamic_words": [e["word"] for e in train_dyn],
        "zero_shot_dynamic_words": [e["word"] for e in zs_dyn],
        "glosses": {e["word"]: e["gloss"] for e in all_entries},
        "entries": all_entries,
    }
    out_path = HERE / "glosses.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
