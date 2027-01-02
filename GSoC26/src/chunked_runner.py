# ── CHUNKED RUNNER — keeps every burst inside the fast API window ──────────────
# Run AFTER pipeline + breaker + robust cells.
#
# Observation: a run starts fast (~70-90s/sent) for the first ~25 sentences, then
# the SPARQL/OpenRouter connection pools accumulate load and everything crawls to
# 150-200s with rising timeouts. The fast window is real but short-lived.
#
# This runner processes a domain in small CHUNKS, and between chunks it does a hard
# COOLDOWN + connection reset so each chunk starts near-fresh — mimicking a kernel
# restart WITHOUT losing loaded state. It also SAVES after every chunk, so a wedge
# never costs more than one chunk: re-run with resume=True to pick up from the
# saved results_<slug>.json instead of starting again at sentence 1.
#
# A sentence whose extraction raises (crash, timeout, API error) is still scored
# as a miss, so the headline numbers stay comparable with earlier runs, but its
# row carries an "error" field and the summary reports how many errored and what
# P/R/F1 is over the sentences that actually ran.
#
# It does NOT need kernel restarts and is fully automated.
import time, json, gc, os
from text2kg_harness import (load_ontology, load_test, load_ground_truth,
                             score_sentence, learn_quote_conventions)
try:
    from text2kg_harness import learn_literal_predicates
except ImportError:
    learn_literal_predicates = lambda s: set()

def _reset_connections():
    """Force-close pooled HTTP/SPARQL sockets so the next chunk starts fresh.
    This is what a kernel restart does implicitly; we do it explicitly."""
    gc.collect()
    try:
        import requests
        # close any module-level sessions the pipeline may hold
        for mod in list(globals().values()):
            s = getattr(mod, "session", None)
            if isinstance(s, requests.Session):
                s.close()
    except Exception:
        pass
    gc.collect()

def _save_rows(rows, fname):
    """Write atomically, so a crash mid-write can't corrupt the file resume reads."""
    tmp = fname + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(rows, fh, indent=2)
    os.replace(tmp, fname)

def _load_saved(fname, test_ids):
    """Rows from an earlier run of this domain, keyed by id. Errored rows are
    kept, so they stay in the file until a retry replaces them."""
    if not os.path.exists(fname):
        return {}
    try:
        with open(fname) as fh:
            rows = json.load(fh)
    except ValueError as e:
        raise ValueError(f"{fname} is not valid JSON ({e}); move it aside or "
                         f"run with resume=False") from None
    return {r["id"]: r for r in rows if r.get("id") in test_ids}

def _summary(rows):
    """(P, R, F1) averaged over rows; zeros if there are none."""
    if not rows:
        return 0.0, 0.0, 0.0
    n = len(rows)
    return (sum(x["p"] for x in rows)/n, sum(x["r"] for x in rows)/n,
            sum(x["f1"] for x in rows)/n)

def chunked_domain(slug, chunk_size=22, chunk_cooldown=45, save_every_chunk=True,
                   resume=False, retry_errors=True):
    """Run one domain in chunks. Returns (P, R, F1, rows) over every test sentence,
    with errored sentences scored as misses (F1 = 0).

    resume=True       keep the finished rows in results_<slug>.json and run only
                      the rest. Only resume a file from the same config/model.
    retry_errors=True with resume, also re-run sentences whose saved row errored.
    """
    onto = load_ontology(slug); tests = load_test(slug); gold = load_ground_truth(slug)
    allowed = onto["pids"]
    _LR = {"number","string","date","year"}
    literal = {p for p,r in onto["relations"].items() if str(r.get("range","")).lower() in _LR}
    literal = literal | learn_literal_predicates(slug)
    ranges  = {p: str(r.get("range","")) for p,r in onto["relations"].items()}
    qhints  = learn_quote_conventions(slug)
    try:
        from text2kg_harness import learn_predicate_aliases
        aliases = learn_predicate_aliases(slug)
    except ImportError:
        aliases = {}
    try:
        from text2kg_harness import learn_value_formats
        vformats = learn_value_formats(slug)
    except ImportError:
        vformats = {}
    try:
        from text2kg_harness import retrieve_examples
    except ImportError:
        retrieve_examples = None

    fname = f"results_{slug}.json"
    results = _load_saved(fname, {t["id"] for t in tests}) if resume else {}
    # what still has to run: sentences with no row, plus errored rows if retrying
    pending = {t["id"] for t in tests if t["id"] not in results
               or (retry_errors and results[t["id"]].get("error"))}
    n = len(tests)
    n_chunks = (n + chunk_size - 1) // chunk_size
    print(f"\n{'#'*66}\n# {slug}: {n} sentences in {n_chunks} chunks of {chunk_size}")
    if resume:
        print(f"# resuming from {fname}: {n-len(pending)} done, {len(pending)} to run")
    print(f"# cooldown {chunk_cooldown}s between chunks to reset the API window")
    print(f"{'#'*66}")

    for ci in range(n_chunks):
        chunk = tests[ci*chunk_size : (ci+1)*chunk_size]
        todo = [t for t in chunk if t["id"] in pending]
        if not todo:
            continue   # finished in an earlier run: no work, no cooldown
        print(f"\n─── CHUNK {ci+1}/{n_chunks}  (sentences {ci*chunk_size+1}-{ci*chunk_size+len(chunk)}) ───", flush=True)
        t_chunk = time.time()
        for j, item in enumerate(chunk, 1):
            sid, sent = item["id"], item["sent"]
            if sid not in pending:
                continue
            gt = gold.get(sid, [])
            t0 = time.time()
            err = None
            try:
                fewshot = retrieve_examples(slug, sent) if retrieve_examples else None
                out = extract_all_triples(sent, allowed_predicates=allowed,
                                          literal_predicates=literal,
                                          predicate_ranges=ranges,
                                          quote_hints=qhints,
                                          predicate_aliases=aliases,
                                          value_formats=vformats,
                                          fewshot_examples=fewshot, verbose=False)
                pred = out["triples"]
                err = out.get("error")   # a wrapper may report a failure it caught
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:200]}"
            if err:
                pred = []   # still scored as a miss, but recorded so it can't pass for one
            p, r, f = score_sentence(pred, gt)
            results[sid] = {"id":sid,"sent":sent,"gold":gt,"pred":pred,"p":p,"r":r,"f1":f}
            if err:
                results[sid]["error"] = err
            dt = time.time() - t0
            tag = f"  ERROR {err[:60]}" if err else ""
            print(f"   [{ci*chunk_size+j:3d}/{n}] F1={f:.2f} ({dt:.0f}s) {sent[:38]}{tag}", flush=True)
            time.sleep(0.5)
        # save after each chunk
        if save_every_chunk:
            rows_so_far = [results[t["id"]] for t in tests if t["id"] in results]
            _save_rows(rows_so_far, fname)
        done = len(results)
        mf = sum(x["f1"] for x in results.values())/done
        chunk_avg = (time.time()-t_chunk)/len(todo)
        print(f"   chunk done in {chunk_avg:.0f}s/sent | running F1={mf:.4f} | {done}/{n} saved", flush=True)
        # cooldown + connection reset before next chunk (skip after last)
        if ci < n_chunks - 1:
            if chunk_avg > 110:
                cd = chunk_cooldown * 2   # window was already degraded, cool longer
                print(f"   ⚠️ chunk was slow ({chunk_avg:.0f}s/sent) — extending cooldown to {cd}s", flush=True)
            else:
                cd = chunk_cooldown
            _reset_connections()
            print(f"   ❄️ cooldown {cd}s (resetting API window)...", flush=True)
            time.sleep(cd)

    rows = [results[t["id"]] for t in tests if t["id"] in results]
    P, R, F = _summary(rows)
    errored = [x for x in rows if x.get("error")]
    z = sum(1 for x in rows if x["f1"]==0 and not x.get("error"))
    _save_rows(rows, fname)
    print(f"\n>>> {slug}: P={P:.4f} R={R:.4f} F1={F:.4f}  zeros={z}  errors={len(errored)}"
          f"  (chunked, saved to {fname})")
    if errored:
        Pok, Rok, Fok = _summary([x for x in rows if not x.get("error")])
        print(f"    {len(errored)}/{len(rows)} sentences errored and count as F1=0 above."
              f" Over the {len(rows)-len(errored)} that ran: P={Pok:.4f} R={Rok:.4f} F1={Fok:.4f}."
              f" Re-run with resume=True to retry only the errored ones.")
    return P, R, F, rows

print("chunked_domain(slug, chunk_size=22, chunk_cooldown=45) ready.")
print("Processes in bursts inside the fast window, cooling down between to reset it.")
