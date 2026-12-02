"""Offline tests for the index-build scripts (no Redis, no network, no dumps).

- build_redirect_aliases.py writes the rd:* comma-compound aliases that the
  pipeline's CANONICALIZE_COMMA_COMPOUNDS rule reads, in the exact form the
  pipeline looks them up (percent-decoded local names).
- repair_tiers.py imports from build_index.py and raises a stuck tier.

Uses tiny synthetic dumps in the DBpedia line format and an in-memory stand-in
for the few Redis commands the scripts use.

Run:  USE_TF=0 PYTHONPATH=src:scripts python3 tests/test_index_build.py
"""
import bz2, os, sys, tempfile
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("OPENROUTER_API_KEY", "offline-test")

import build_index
import build_redirect_aliases
import repair_tiers

R = "http://dbpedia.org/resource/"
REDIRECT = "<http://dbpedia.org/ontology/wikiPageRedirects>"
LABEL = "<http://www.w3.org/2000/01/rdf-schema#label>"


class FakeRedis:
    """The subset of redis.Redis the index scripts use (decode_responses=True)."""
    def __init__(self):
        self.strings, self.hashes = {}, {}
    def ping(self): return True
    def set(self, k, v): self.strings[k] = str(v); return True
    def get(self, k): return self.strings.get(k)
    def mget(self, keys): return [self.strings.get(k) for k in keys]
    def hget(self, k, f): return self.hashes.get(k, {}).get(f)
    def hset(self, k, f, v): self.hashes.setdefault(k, {})[f] = str(v); return 1
    def pipeline(self, transaction=False): return _Pipe(self)


class _Pipe:
    def __init__(self, r): self.r, self.ops = r, []
    def __getattr__(self, name):
        return lambda *a: self.ops.append((name, a))
    def execute(self):
        out = [getattr(self.r, name)(*a) for name, a in self.ops]
        self.ops = []
        return out


def write_dump(directory, stem, lines):
    with bz2.open(os.path.join(directory, f"{stem}.ttl.bz2"), "wt", encoding="utf-8") as f:
        f.write("# started 2022-12-01\n")
        for line in lines:
            f.write(line + "\n")


results = []
def check(name, got, want):
    ok = got == want
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: got {got!r}, want {want!r}")


tmp = tempfile.mkdtemp()
build_index.DUMPS_DIR = tmp          # find_dump() reads this module global

write_dump(tmp, "redirects_lang=en", [
    f"<{R}Gujarat%2C_India> {REDIRECT} <{R}Gujarat> .",                 # encoded comma
    f"<{R}Abilene,_TX> {REDIRECT} <{R}Abilene,_Texas> .",                 # literal comma
    f"<{R}S%C3%A3o_Paulo,_Brazil> {REDIRECT} <{R}S%C3%A3o_Paulo> .",      # encoded target
    f"<{R}USA> {REDIRECT} <{R}United_States> .",                          # no comma: skipped
    f"<{R}Same,_Name> {REDIRECT} <{R}Same,_Name> .",                      # self-redirect: skipped
    f"<{R}Something> {LABEL} \"Something\"@en .",                         # not a redirect
])
write_dump(tmp, "labels_lang=en", [f"<{R}Australia> {LABEL} \"Australia\"@en ."])

print("== build_redirect_aliases.py ==")
r = FakeRedis()
lines, written = build_redirect_aliases.build(r, build_index.find_dump("redirects_lang=en"))
check("keys written", written, 3)
check("percent-encoded comma alias", r.get("rd:Gujarat,_India"), "Gujarat")
check("literal comma alias", r.get("rd:Abilene,_TX"), "Abilene,_Texas")
check("percent-encoded target", r.get("rd:São_Paulo,_Brazil"), "São_Paulo")
check("alias without a comma is not stored", r.get("rd:USA"), None)
check("self-redirect is not stored", r.get("rd:Same,_Name"), None)
written_again = build_redirect_aliases.build(r, build_index.find_dump("redirects_lang=en"))[1]
check("idempotent re-run", (written_again, len(r.strings)), (3, 3))

print("== the pipeline reads what the builder wrote ==")
import autonomous_pipeline_v13 as pl
saved = (pl.redis_client, pl.REDIS_AVAILABLE, pl.CANONICALIZE_COMMA_COMPOUNDS)
pl.redis_client, pl.REDIS_AVAILABLE, pl.CANONICALIZE_COMMA_COMPOUNDS = r, True, True
try:
    check("mention 'Gujarat, India' is canonicalized",
          pl._canonicalize_comma_compound("Gujarat,_India", "Gujarat, India"), "Gujarat")
    check("decoded name 'São Paulo, Brazil' is canonicalized",
          pl._canonicalize_comma_compound("São_Paulo,_Brazil", "São Paulo, Brazil"), "São_Paulo")
finally:
    pl.redis_client, pl.REDIS_AVAILABLE, pl.CANONICALIZE_COMMA_COMPOUNDS = saved

print("== repair_tiers.py ==")
r2 = FakeRedis()
r2.hset("sf:australia", "Australia", "0.8")        # tier pinned too low by a trial run
r2.set("pop:Australia", "100")
lines, upgraded = repair_tiers.repair(r2, "labels_lang=en", repair_tiers.parse_label, 1.0, None)
check("stuck tier upgraded", (upgraded, r2.hget("sf:australia", "Australia")), (1, "1|3.0043"))
check("second run finds nothing", repair_tiers.repair(r2, "labels_lang=en", repair_tiers.parse_label, 1.0, None)[1], 0)

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
