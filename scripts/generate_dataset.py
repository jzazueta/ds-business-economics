"""Seeded synthetic data for Chapter 16: Consumer Intelligence from Text.

Cocina Ocampo, a Puebla brand of moles and salsas in glass jars, sells
direct to US consumers from a warehouse in Laredo, Texas. On 2026-01-05
the West and Southwest lanes move from Carrier A to a cheaper Carrier B.
Breakage and late arrivals rise on those lanes; flavor does not change.

Breakage is not recorded in the order system. It appears only in the
review text. Late arrival is recorded (promised vs. actual days).

Outputs:
    data/ch16_orders.csv   one row per order, Jul 2025 - Jun 2026
    data/ch16_reviews.csv  one row per review, linked by order_id
    data/ch16_labeled_sentences.csv  600 hand-coded review sentences
"""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 1616
rng = np.random.default_rng(SEED)

START = pd.Timestamp("2025-07-01")
END = pd.Timestamp("2026-06-30")       # last order date in the extract
HORIZON = pd.Timestamp("2026-09-30")   # reorders observed through here
SWITCH = pd.Timestamp("2026-01-05")    # western lanes move to Carrier B

REGIONS = ["West", "Southwest", "Midwest", "South", "Northeast"]
REGION_P = [0.27, 0.18, 0.17, 0.20, 0.18]
WESTERN = {"West", "Southwest"}
PROMISED = {"West": 5, "Southwest": 4, "Midwest": 5, "South": 4, "Northeast": 6}

PRODUCTS = ["mole poblano", "mole negro", "pipian verde",
            "salsa macha", "chipotle salsa", "morita salsa"]
PRODUCT_P = [0.28, 0.17, 0.10, 0.18, 0.15, 0.12]
JAR_PRICE = 11.50

# carrier service profile: P(late), P(at least one jar breaks)
CARRIER = {"Carrier A": (0.06, 0.025), "Carrier B": (0.20, 0.14)}

N_CUSTOMERS = 12_500


def carrier_for(region, date):
    if region in WESTERN and date >= SWITCH:
        return "Carrier B"
    return "Carrier A"


# ---------------------------------------------------------------- orders
def simulate_orders():
    cust_region = rng.choice(REGIONS, N_CUSTOMERS, p=REGION_P)
    cust_taste = rng.normal(0, 1, N_CUSTOMERS)           # how much they like the food
    first_day = rng.integers(0, (END - START).days + 1, N_CUSTOMERS)

    rows = []
    for c in range(N_CUSTOMERS):
        date = START + pd.Timedelta(days=int(first_day[c]))
        k = 0
        while date <= HORIZON:
            region = cust_region[c]
            carrier = carrier_for(region, date)
            p_late, p_break = CARRIER[carrier]
            n_jars = int(rng.choice([2, 3, 4, 6], p=[0.30, 0.35, 0.20, 0.15]))
            late = rng.random() < p_late
            # more jars, more chances to break
            broken = rng.random() < 1 - (1 - p_break) ** (n_jars / 3)
            promised = PROMISED[region]
            actual = promised + (int(rng.integers(3, 9)) if late
                                 else int(rng.integers(-2, 1)))
            # reorder within 90 days
            logit = (-0.45 + 1.40 * cust_taste[c] + 0.30 * min(k, 3)
                     - 1.30 * broken - 0.60 * late)
            reorder = rng.random() < 1 / (1 + np.exp(-logit))
            gap = int(rng.integers(12, 91))
            rows.append(dict(
                customer_id=c, order_seq=k + 1, order_date=date,
                region=region, carrier=carrier,
                product=rng.choice(PRODUCTS, p=PRODUCT_P),
                n_jars=n_jars,
                order_value_usd=round(n_jars * JAR_PRICE + 7.95, 2),
                promised_days=promised, actual_days=max(actual, 2),
                _broken=broken, _taste=cust_taste[c],
                reorder_90d=int(reorder)))
            if not reorder:
                break
            date = date + pd.Timedelta(days=gap)
            k += 1
    df = pd.DataFrame(rows)
    df = df[df.order_date <= END].sort_values(["order_date", "customer_id"])
    df = df.reset_index(drop=True)
    df.insert(0, "order_id", [f"O{100000 + i}" for i in range(len(df))])
    df["customer_id"] = df.customer_id.map(lambda c: f"C{20000 + c}")
    return df


# ---------------------------------------------------------------- text
# Sentences are built from subject x predicate x tail, so the same words
# (arrived, jar, box, flavor) cross aspect boundaries the way they do in
# real reviews.
PARTS = {
    "flavor_pos": (
        ["The {p}", "This {p}", "The sauce", "Their {p}", "My {p}"],
        ["is amazing", "tastes like home", "is rich and smoky",
         "is the real thing", "has real depth", "beats anything at the store",
         "reminds me of Puebla", "is perfectly balanced", "is delicious",
         "tastes just like my grandmother's", "is complex and earthy"],
        ["", "", " on enchiladas", ", my family loved it",
         ", you can taste the dried chiles", " with chicken",
         ", we finished the jar in one dinner"]),
    "flavor_neg": (
        ["The {p}", "This {p}", "The sauce", "My {p}"],
        ["was bland", "tasted flat", "was too sweet", "tasted like ketchup",
         "had a bitter aftertaste", "was disappointing", "lacked depth",
         "tasted like paste", "was oddly sour"],
        ["", "", ", not what I expected", " compared to homemade",
         ", I will stick to my usual brand"]),
    "heat": (
        ["The {p}", "The salsa", "This one", "It"],
        ["is not as spicy as I expected", "is mild",
         "is pretty spicy so go easy", "has a nice slow heat",
         "could use more heat", "was too hot for my kids",
         "has the right spice level", "is hotter than it looks"],
        ["", "", " for my taste", " the first time"]),
    "price": (
        ["The {p}", "The jar", "It"],
        ["is a bit pricey", "gets expensive once you add shipping",
         "is worth the price", "is a fair price for the quality",
         "is pricey for a small jar", "is not cheap but worth it",
         "costs more than I would like"],
        ["", "", " for the size", ", but it is imported"]),
    "breakage": (
        ["One jar", "A jar", "The {p} jar", "Two jars", "The glass jar",
         "One of the jars"],
        ["arrived cracked", "was broken", "came shattered",
         "broke in transit", "was in pieces", "leaked all over the box",
         "had a cracked lid", "arrived wet and sticky",
         "came with broken glass inside"],
        ["", "", " and the box was soaked", ", what a mess",
         " because there was no padding", ", sauce everywhere",
         " and ruined the other jars"]),
    "late": (
        ["The package", "My order", "The box", "The order"],
        ["took {d} days", "arrived {x} days late", "was delayed",
         "was very slow", "showed up after the promised date",
         "got stuck in transit", "arrived a week late",
         "sat in a warehouse for days"],
        ["", "", ", tracking never updated", " and I missed the dinner I planned",
         ", no explanation", ", I had to buy something else"]),
    "delivery_pos": (
        ["The package", "My order", "Everything", "The order"],
        ["arrived fast", "came on time", "was quick", "arrived early",
         "showed up in {d} days", "arrived as promised"],
        ["", " and well packed", ", every jar intact", ", nicely wrapped",
         ", the jars were well protected"]),
    "generic_pos": (
        [""],
        ["will order again", "great gift for my family", "highly recommend",
         "already told my friends", "my new favorite", "five stars"],
        [""]),
    "generic_neg": (
        [""],
        ["probably will not order again", "very disappointed",
         "not happy with this order", "expected better"],
        [""]),
}


def build(key, **kw):
    subj, pred, tail = PARTS[key]
    s = " ".join(x for x in [rng.choice(subj), rng.choice(pred)] if x)
    s = (s + rng.choice(tail)).format(**kw)
    return s[0].upper() + s[1:] + "."


ASPECT = {"flavor_pos": "flavor_pos", "flavor_neg": "flavor_neg",
          "heat": "heat", "price": "price",
          "breakage": "breakage", "late": "late",
          "delivery_pos": "delivery_pos",
          "generic_pos": "other", "generic_neg": "other"}
OPENERS = ["Also, ", "Honestly, ", "Overall, ", "To be fair, ", "Btw, "]


def typo(word):
    i = int(rng.integers(0, len(word) - 1))
    return word[:i] + word[i + 1] + word[i] + word[i + 2:]


def perturb(s):
    """Light surface noise so that identical templates rarely repeat."""
    if rng.random() < 0.15:
        s = rng.choice(OPENERS) + s[0].lower() + s[1:]
    if rng.random() < 0.15:
        s = s.rstrip(".") + "!"
    if rng.random() < 0.12:
        words = s.split()
        j = int(rng.integers(0, len(words)))
        if len(words[j]) > 4 and words[j].isalpha():
            words[j] = typo(words[j])
        s = " ".join(words)
    if rng.random() < 0.08:
        s = s.lower()
    return s


def pick(key, **kw):
    return (perturb(build(key, **kw)), ASPECT[key])


def write_review(o):
    p = o["product"]
    taste_good = o["_taste"] + rng.normal(0, 0.6) > -0.6
    parts = []
    # flavor is mentioned in most reviews, even complaints about shipping
    if rng.random() < 0.80:
        parts.append(pick("flavor_pos" if taste_good else "flavor_neg", p=p))
    if o["_broken"] and rng.random() < 0.88:
        parts.append(pick("breakage", p=p))
    if o["late"] and rng.random() < 0.80:
        parts.append(pick("late", d=o["actual_days"],
                          x=o["actual_days"] - o["promised_days"]))
    if not o["_broken"] and not o["late"] and rng.random() < 0.25:
        parts.append(pick("delivery_pos", d=o["actual_days"]))
    if rng.random() < 0.25:
        parts.append(pick("heat", p=p))
    if rng.random() < 0.18:
        parts.append(pick("price", p=p))
    if not parts:
        parts.append(pick("flavor_pos" if taste_good else "flavor_neg", p=p))
    order = rng.permutation(len(parts))
    parts = [parts[i] for i in order]
    # stars: flavor carries the review unless the delivery went wrong
    latent = (5.1 + (0.0 if taste_good else -0.7)
              - 2.2 * o["_broken"] - 1.1 * o["late"] + rng.normal(0, 0.45))
    stars = int(np.clip(np.round(latent), 1, 5))
    closer = "generic_pos" if (stars >= 4 and taste_good) else "generic_neg"
    if rng.random() < 0.35:
        parts.append(pick(closer))
    return parts, stars


def simulate_reviews(orders):
    p_review = (0.16 + 0.17 * orders["_broken"] + 0.08 * orders["late"])
    has = rng.random(len(orders)) < p_review
    rows, sents = [], []
    for _, o in orders[has].iterrows():
        parts, stars = write_review(o)
        rid = f"R{50000 + len(rows)}"
        rows.append(dict(
            review_id=rid, order_id=o["order_id"],
            review_date=o["order_date"] + pd.Timedelta(
                days=int(o["actual_days"] + rng.integers(1, 15))),
            stars=stars, text=" ".join(t for t, _ in parts)))
        sents += [dict(review_id=rid, sentence=t, aspect=a) for t, a in parts]
    return pd.DataFrame(rows), pd.DataFrame(sents)


def main(out_dir=Path(__file__).resolve().parents[1] / "data",
         truth_dir=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    orders = simulate_orders()
    orders["late"] = orders.actual_days > orders.promised_days
    reviews, sents = simulate_reviews(orders)
    # the hand-coded sample: 600 sentences an analyst labeled by reading them
    labeled = sents.sample(600, random_state=SEED).reset_index(drop=True)
    # human coders disagree on a few percent of sentences
    flip = rng.random(len(labeled)) < 0.04
    labeled.loc[flip, "aspect"] = rng.choice(sorted(set(ASPECT.values())),
                                             flip.sum())
    labeled.to_csv(out_dir / "ch16_labeled_sentences.csv", index=False)
    public = orders.drop(columns=["_broken", "_taste", "late"])
    public.to_csv(out_dir / "ch16_orders.csv", index=False)
    reviews.to_csv(out_dir / "ch16_reviews.csv", index=False)
    if truth_dir is not None:
        # Hidden mechanism, for the author's checks only
        orders[["order_id", "_broken", "_taste"]].to_csv(
            truth_dir / "truth_orders.csv", index=False)
        sents.to_csv(truth_dir / "truth_sentences.csv", index=False)
    print(f"{len(public):,} orders, {len(reviews):,} reviews")


if __name__ == "__main__":
    import sys
    truth = Path(sys.argv[sys.argv.index("--truth") + 1]) \
        if "--truth" in sys.argv else None
    main(truth_dir=truth)
