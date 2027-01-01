"""Offline tests for the `article` argument (no network, no Redis, no LLM calls).

A subject that names the article the text comes from is linked to the article's
own page. Everything else still goes through the surface-form index.

Run:  USE_TF=0 python3 test_article_subject.py
"""
import os, sys, types
os.environ.setdefault("USE_TF", "0")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

# Importing the pipeline asks for an API key, loads the embedding model and looks
# for Redis, which it starts if needed. These stand-ins keep the tests offline.
os.environ["OPENROUTER_API_KEY"] = "not-used"
os.environ["REDIS_HOST"] = "not-used"  # Redis is only started on localhost
sys.modules["redis"] = types.SimpleNamespace()  # so connecting fails at once
sys.modules["sentence_transformers"] = types.SimpleNamespace(
    SentenceTransformer=lambda name: types.SimpleNamespace(encode=lambda text: [0.0]))

import autonomous_pipeline_v13 as pl

results = []
def check(name, got, want):
    ok = got == want
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: got {got!r}, want {want!r}")


# A tiny index: the full name is unknown, "Pearce" is a list of meanings.
INDEX = {"pearce": [("Pearce", 1.0)], "actor": [("Actor", 1.0)]}
sys.modules["surface_index"] = types.SimpleNamespace(
    lookup=lambda m, k=15: INDEX.get(m.lower(), [])[:k])
pl.USE_LOCAL_INDEX = True

PEARCE = "Guy Edward Pearce (born 5 October 1967) is an actor and musician."

def linked(subject, text, article, origin=None):
    out = pl.node_2_fetcher({"raw_subject": subject, "raw_object": "actor",
                             "sentence": text, "original_sentence": text,
                             "article": article, "origin_subject": origin or subject})
    assert [c["resource"][0] for c in out["object_candidates"]] == \
        ["http://dbpedia.org/resource/Actor"]
    return [c["resource"][0].rsplit("/", 1)[-1] for c in out["subject_candidates"]]

print("== a subject that names the article is linked to its page ==")
check("full name the text opens with", linked("Guy Edward Pearce", PEARCE, "Guy_Pearce"), ["Guy_Pearce"])
check("the title itself", linked("Guy Pearce", PEARCE, "Guy_Pearce"), ["Guy_Pearce"])
check("title without its qualifier",
      linked("Mermaid", "Mermaid is a song by Train.", "Mermaid_(Train_song)"),
      ["Mermaid_(Train_song)"])
check("leading The", linked("The Mongol", "The Mongol is a song.", "The_Mongol"), ["The_Mongol"])
check("a retry that reworded the subject",
      linked("Guy Edward Pearce actor", PEARCE, "Guy_Pearce", origin="Guy Edward Pearce"), ["Guy_Pearce"])
for name, article, text in [
        ("Dale Earnhardt Jr.", "Dale_Earnhardt_Jr.", "Ralph Dale Earnhardt Jr. is a driver."),
        ("Ralph Dale Earnhardt Jr.", "Dale_Earnhardt_Jr.", "Ralph Dale Earnhardt Jr. is a driver."),
        ("Pa Sak", "Pa_Sak,_Lamphun", "Pa Sak, Lamphun (Thai) is a village in Thailand."),
        ("Deh-e Dasht", "Deh-e_Dasht,_Sistan_and_Baluchestan", "Deh-e Dasht (Persian) is a village.")]:
    check(f"{name} in {article}", pl._refers_to_article(name, article, text), True)

print("== other names are not linked to the article ==")
check("no article given", linked("Guy Edward Pearce", PEARCE, None), [])
check("another name", linked("Pearce", PEARCE, "Guy_Pearce"), ["Pearce"])
for name, article, text in [
        ("Skarnes", "Skarnes_Station", "Skarnes Station is a railway station in Norway."),
        ("Par", "Paris", "Paris is a city. Par is a town."),
        ("Toronto", "Sports_in_Toronto", "Toronto is home to several teams."),
        ("India", "2000_Asia_Cup", "India, Pakistan, Sri Lanka and Bangladesh took part."),
        ("Germany", "Tripartite_Pact", "Germany, Italy and Japan signed the pact."),
        ("Latin freestyle", "List_of_Latin_freestyle_musicians_and_songs",
         "Latin freestyle is a form of dance music."),
        ("Al Pacino", "Al_Pacino_filmography", "Al Pacino is an American actor.")]:
    check(f"{name} in {article}", pl._refers_to_article(name, article, text), False)

print("== extract_all_triples hands the article on and keeps its name ==")
SMITH = "Robert J. Smith is an actor."
pl.node_0_preprocessor = lambda st: {}
pl.node_1_extractor = lambda st: {"extracted_triples": [
    {"subject": "Robert J. Smith", "predicate": "occupation", "object": "actor"}]}

class _Graph:
    """Stands in for Nodes 2-4: links the subject with the real Node 2."""
    def invoke(self, state):
        sub = pl.node_2_fetcher(state)["subject_candidates"][0]["resource"][0]
        return {"validation_status": "APPROVED", "final_triple":
                f"<{sub}> <http://dbpedia.org/ontology/occupation> <http://dbpedia.org/resource/Actor>"}

pl.compiled_triple_graph = _Graph()
for form in ("Robert Smith", "Robert_Smith", "http://dbpedia.org/resource/Robert_Smith"):
    out = pl.extract_all_triples(SMITH, article=form, verbose=False)
    check(f"article={form!r}", [t["sub"] for t in out["triples"]], ["Robert_Smith"])
pl.node_1_extractor = lambda st: {"extracted_triples": [
    {"subject": "AC/DC", "predicate": "occupation", "object": "actor"}]}
out = pl.extract_all_triples("AC/DC are a rock band.", article="AC/DC", verbose=False)
check("a title with a slash", [t["sub"] for t in out["triples"]], ["AC/DC"])
check("percent-encoded name", pl._article_name("Beyonc%C3%A9"), "Beyonc\u00e9")
check("a title with brackets, commas and accents", pl._article_name("Pa Sak, Lamphun (Thaïland)"),
      "Pa_Sak,_Lamphun_(Thaïland)")
# The name is written into SPARQL as <http://dbpedia.org/resource/NAME>.
for bad in ("x>\t}\tSERVICE\t<http://example.org/>\t{", "x%3E%7D", "x\ny", '"Weird Al" Yankovic'):
    check(f"not usable in a query: {bad!r}", pl._article_name(bad), None)
# Each one alone, so a filter that misses one of them is noticed.
check("every character the query can't hold is refused",
      [c for c in [chr(n) for n in range(0x20)] + list('<>"{}|^`\\') + ["\ud800", "\udfff"]
       if pl._article_name(f"a{c}b") is not None], [])
# Wikipedia titles are at most 255 bytes, so a longer name is not an article.
check("a name of 255 bytes", pl._article_name("a" * 255), "a" * 255)
check("a name of 256 bytes", pl._article_name("a" * 256), None)
check("bytes are counted, not letters", pl._article_name("\u00e9" * 128), None)
check("the resource prefix doesn't count",
      pl._article_name("http://dbpedia.org/resource/" + "a" * 255), "a" * 255)
check("255 bytes, percent-encoded",
      pl._article_name("http://dbpedia.org/resource/" + "%C3%A9" * 127 + "%61"), "\u00e9" * 127 + "a")
check("a very long value is refused before it is decoded",
      pl._article_name(" " * 2000 + "Guy Pearce"), None)
check("the graph state declares the key", "article" in pl.GraphState.__annotations__, True)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
