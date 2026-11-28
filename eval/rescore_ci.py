"""Case-insensitive rescoring of stored p1 answers: eval_p1.py's own score_records on the same raw answers, with its two
answer parsers ignoring the case of the answer:
  mcq          'b', '(b)', 'b.', 'b. <text of option B>'      -> B
  mcq_caption  'caption A', 'sentence b: <text of option B>'  -> that identifier
The <answer> block rule, the canonical form, the per-row scores and the aggregation are the script's own, so a row that
was already valid keeps its score. For every complete benchmark of each result directory, writes
<benchmark>/summary_ci.json (official and case-insensitive primary metric, the rows whose parse status changed) and
prints both, with their mean over the benchmarks.
  python eval/rescore_ci.py results/p1/<name> [...]
"""
import importlib.util
import json
import os.path as osp
import re
import sys

SCRIPT = osp.join(osp.dirname(osp.abspath(__file__)), "eval_p1.py")
_LOW = re.compile(r"^(\(?)([a-z])(\)?[\.\):]?)$")
_LOW_TEXT = re.compile(r"^(\(?)([a-z])(\)?[\.\):]?\s+.+)$", re.S)
_CAPTION = re.compile(r"^(sentence|option|caption)\b", re.I)


def may_change(d):
    """Invalid answers that a case-insensitive parser could read differently."""
    n = 0
    for line in open(f"{d}/canonical.jsonl"):
        r = json.loads(line)
        p = (r.get("payload") or "").strip()
        if r["status"] == "invalid" and (_LOW.match(p) or _LOW_TEXT.match(p) or _CAPTION.match(p)):
            n += 1
    return n


def patch(p1):
    """The script's parsers with the case of the answer ignored; returns the originals."""
    mcq0, cap0 = p1._parse_mcq, p1._parse_caption

    def mcq(p, labels, options):
        m = _LOW.match(p) or _LOW_TEXT.match(p)
        return mcq0(m.group(1) + m.group(2).upper() + m.group(3) if m else p, labels, options)

    def cap(p, short_ids, full_ids, options):
        cand = p.split(": ", 1)
        head = cand[0].strip().rstrip(".").lower()
        for s, f in zip(short_ids, full_ids):
            if head in (s.lower(), f.lower()):
                return cap0(": ".join([f] + cand[1:]), short_ids, full_ids, options)
        return cap0(p, short_ids, full_ids, options)

    p1._parse_mcq, p1._parse_caption = mcq, cap
    return mcq0, cap0


def primary(summ):
    return next(iter(summ["primary"].items()))


def rescore(p1, datasets, d, sc):
    summ = json.load(open(f"{d}/summary.json"))
    name, off = primary(summ)
    out = {"scope": sc, "metric": name, "official": off, "case_insensitive": off, "n_changed": 0, "changed": []}
    if may_change(d):
        exp = json.load(open(f"{d}/expected.json"))
        if sc not in datasets:
            ds = p1.build_dataset(sc)
            datasets[sc] = (p1.tsv_md5(ds), p1.dataset_rows(sc, ds))
        md5, rows = datasets[sc]
        assert md5 == exp["tsv_md5"], sc
        raw = p1.load_raw(d, exp["run_hash"])
        s0, c0, _ = p1.score_records(sc, rows, exp["qids"], raw, osp.join(d, "ci_work_official"))
        assert s0["complete"] and abs(primary(s0)[1] - off) < 1e-9, (sc, primary(s0), off)
        orig = patch(p1)
        try:
            s1, c1, r1 = p1.score_records(sc, rows, exp["qids"], raw, osp.join(d, "ci_work"))
        finally:
            p1._parse_mcq, p1._parse_caption = orig
        assert s1["complete"] and len(c0) == len(c1)
        score = {r["qid"]: r for r in r1}
        for a, b in zip(c0, c1):
            assert a["qid"] == b["qid"] and (a["status"] != "ok" or (b["status"], b["value"]) == ("ok", a["value"])), a
            if a["status"] != b["status"]:
                row = {k: v for k, v in score[a["qid"]].items() if k in ("answer", "score", "hit", "kind")}
                out["changed"].append({"qid": a["qid"], "payload": a["payload"], "official": a["reason"],
                                       "value": b["value"], **p1.jsonable(row)})
        out["case_insensitive"] = primary(s1)[1]
        out["n_changed"] = len(out["changed"])
    json.dump(out, open(f"{d}/summary_ci.json", "w"), indent=1, default=str)
    return out


def main():
    spec = importlib.util.spec_from_file_location("eval_p1", SCRIPT)
    p1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p1)
    p1.block_judges()
    datasets = {}
    for run in sys.argv[1:]:
        rows = []
        for sc in p1.ORDER:
            d = osp.join(run, sc)
            if osp.exists(f"{d}/summary.json") and json.load(open(f"{d}/summary.json")).get("complete"):
                rows.append(rescore(p1, datasets, d, sc))
        print(f"== {run}")
        for r in rows:
            print(f"  {r['scope']:18s} official {r['official']:6.2f}  case-insensitive {r['case_insensitive']:6.2f}"
                  f"  ({r['n_changed']} rows changed)")
        if rows:
            n = len(rows)
            print(f"  {'mean of ' + str(n):18s} official {sum(r['official'] for r in rows) / n:6.2f}  "
                  f"case-insensitive {sum(r['case_insensitive'] for r in rows) / n:6.2f}")


if __name__ == "__main__":
    main()
