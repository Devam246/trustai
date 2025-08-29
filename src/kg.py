# src/kg.py
import spacy

nlp = spacy.load("en_core_web_sm")

def extract_svo(text):
    """
    Extract subject-verb-object triples using spaCy dependency parse.
    Includes compound subjects/objects and negation handling.
    """
    doc = nlp(text)
    triples = []

    for sent in doc.sents:
        subj, verb, obj = None, None, None
        negation = False

        for token in sent:
            # Capture negation (e.g., "not", "never")
            if token.dep_ == "neg":
                negation = True

            # Find subject
            if "subj" in token.dep_:
                subj = expand_compound(token)

            # Find verb (head of sentence or clause)
            if token.pos_ == "VERB" and not verb:
                verb = token.lemma_

            # Find object
            if "obj" in token.dep_:
                obj = expand_compound(token)

        if subj and verb and obj:
            if negation:
                verb = "NOT_" + verb
            triples.append((subj.lower(), verb.lower(), obj.lower()))

    return triples


def expand_compound(token):
    """
    Expand a subject or object to include compounds, conjuncts, and modifiers.
    E.g., "New York City" or "John and Mary".
    """
    parts = [token.text]
    for child in token.children:
        if child.dep_ in ("compound", "amod", "conj"):
            parts.append(child.text)
    return " ".join(sorted(parts, key=lambda x: token.i))

def triple_overlap(claim_triples, src_triples):
    cset = set(claim_triples)
    sset = set(src_triples)
    overlap = len(cset & sset) / max(1, len(cset))
    return overlap

if __name__ == "__main__":
    text = "John and Mary did not win the Nobel Prize. Google was founded by Larry Page."
    triples = extract_svo(text)
    print(triples)
    # [('john mary', 'NOT_win', 'nobel prize'), ('google', 'be', 'founded')]
