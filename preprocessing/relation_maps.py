"""Relation-label maps for the two non-Freebase knowledge graphs, consumed by convert_qagnn.py
to textualize relation ids.

Maps each ConceptNet relation (17) and each MedQA/ddb relation (15) to a natural-language
verb-phrase string.
"""

# ── ConceptNet relations (17), index-aligned ──────────
CONCEPTNET_RELATIONS = [
    "antonym", "atlocation", "capableof", "causes", "createdby", "isa",
    "desires", "hassubevent", "partof", "hascontext", "hasproperty",
    "madeof", "notcapableof", "notdesires", "receivesaction", "relatedto",
    "usedfor",
]
CONCEPTNET_MAP = {
    "antonym":        "is an antonym of",
    "atlocation":     "is located at",
    "capableof":      "is capable of",
    "causes":         "causes",
    "createdby":      "is created by",
    "isa":            "is a",
    "desires":        "desires",
    "hassubevent":    "has subevent",
    "partof":         "is part of",
    "hascontext":     "is used in the context of",
    "hasproperty":    "has property",
    "madeof":         "is made of",
    "notcapableof":   "is not capable of",
    "notdesires":     "does not desire",
    "receivesaction": "receives the action",
    "relatedto":      "is related to",
    "usedfor":        "is used for",
}

# ── MedQA / ddb relations (15), index-aligned ─────────────────
DDB_RELATIONS = [
    "belongs_to_the_category_of", "is_a_category", "may_cause",
    "is_a_subtype_of", "is_a_risk_factor_of", "is_associated_with",
    "may_contraindicate", "interacts_with", "belongs_to_the_drug_family_of",
    "belongs_to_drug_super-family", "is_a_vector_for", "may_be_allelic_with",
    "see_also", "is_an_ingradient_of", "may_treat",
]
DDB_MAP = {
    "belongs_to_the_category_of":     "belongs to the category of",
    "is_a_category":                  "is a category",
    "may_cause":                      "may cause",
    "is_a_subtype_of":                "is a subtype of",
    "is_a_risk_factor_of":            "is a risk factor of",
    "is_associated_with":             "is associated with",
    "may_contraindicate":             "may contraindicate",
    "interacts_with":                 "interacts with",
    "belongs_to_the_drug_family_of":  "belongs to the drug family of",
    "belongs_to_drug_super-family":   "belongs to the drug super-family of",
    "is_a_vector_for":                "is a vector for",
    "may_be_allelic_with":            "may be allelic with",
    "see_also":                       "see also",
    "is_an_ingradient_of":            "is an ingredient of",
    "may_treat":                      "may treat",
}


def conceptnet_rel_text(rel_id):
    """rel_id (int 0..16) or merged name -> natural-language phrase."""
    if isinstance(rel_id, int):
        name = CONCEPTNET_RELATIONS[rel_id]
    else:
        name = str(rel_id).lower()
    return CONCEPTNET_MAP.get(name, name.replace("_", " "))


def ddb_rel_text(rel_id):
    if isinstance(rel_id, int):
        name = DDB_RELATIONS[rel_id]
    else:
        name = str(rel_id).lower()
    return DDB_MAP.get(name, name.replace("_", " "))


if __name__ == "__main__":
    import json, sys
    out = {
        "conceptnet": {r: CONCEPTNET_MAP[r] for r in CONCEPTNET_RELATIONS},
        "ddb":        {r: DDB_MAP[r] for r in DDB_RELATIONS},
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
