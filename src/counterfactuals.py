# src/counterfactuals.py
import random
import datetime
from copy import deepcopy
from src.preprocess import get_ents_nums  # assumes your preprocess exposes this

# Fallback substitution pools (can extend with domain-specific lists)
ENTITY_SUBS = {
    "PERSON": ["Alice", "Bob", "Charlie", "David"],
    "GPE": ["Paris", "London", "Delhi", "New York"],
    "LOC": ["Asia", "Europe", "Africa"],
    "ORG": ["Google", "Microsoft", "UN", "NASA"],
}

def _perturb_number(num_str):
    """Shift numeric entities a bit (e.g., 2020 → 2021, 50 → 55)."""
    try:
        val = int(num_str)
        return str(val + random.choice([-5, -1, 1, 5]))
    except ValueError:
        try:
            val = float(num_str)
            return str(round(val + random.uniform(-1, 1), 2))
        except ValueError:
            return num_str + "_cf"

def _perturb_date(date_str):
    """Naively shift year/month/day in date strings."""
    try:
        year = int(date_str)
        return str(year + random.choice([-1, 1]))
    except Exception:
        # fallback: append suffix
        return date_str + "_cf"

def substitute_entity(e, lab):
    """Return a perturbed substitute for a given entity & label."""
    if lab in ENTITY_SUBS:
        return random.choice(ENTITY_SUBS[lab])
    elif lab == "DATE":
        return _perturb_date(e)
    elif lab == "CARDINAL":
        return _perturb_number(e)
    else:
        return e + "_cf"

def make_perturbations(claim_text, ents, num_samples=3):
    """
    Create perturbed counterfactual variants of claim_text.
    - ents: list of (entity_text, label)
    - num_samples: how many perturbed versions to generate
    """
    perturbs = []
    ents = list(set(ents))  # remove duplicates

    for _ in range(num_samples):
        t = claim_text
        for e, lab in ents:
            fake = substitute_entity(e, lab)
            if fake != e:
                # Replace only first occurrence to avoid over-substitution
                t = t.replace(e, fake, 1)
        if t != claim_text:  # keep only if perturbed
            perturbs.append(t)

    return list(set(perturbs))  # unique perturbations
