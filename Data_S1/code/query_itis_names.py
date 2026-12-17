"""Check all sourced names against ITIS and retain candidates for concept review."""
import csv
import hashlib
import json
import re
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from datetime import date
today = date.today().isoformat()
base = Path(__file__).resolve().parents[1]
root = Path(sys.argv[1]).resolve()
if root.is_relative_to(base) or root.exists():
    raise ValueError("Supply a new directory outside Data S1 for the fresh searches")
root.mkdir(parents=True)
roster_path = base / "species_manifest.csv"
raw = root / "itis_responses"
raw.mkdir(exist_ok=True)
API = "https://services.itis.gov/"
FIELDS = ("tsn", "nameWOInd", "nameWInd", "usage", "rank", "kingdom",
          "taxonAuthor", "acceptedTSN", "unacceptReason", "taxonCompleteness", "updateDate")
AGENT = "ECOINF manuscript taxonomy verification/1.0"


def name_key(name):
    name = unicodedata.normalize("NFC", name).casefold()
    name = re.sub(r"\b(var\.|subsp\.|ssp\.|f\.|forma|subvar\.)\s+", "", name)
    return " ".join(name.split())


def literal(name):
    return '"' + name.replace("\\", "\\\\").replace('"', '\\"') + '"'


def response(q):
    params = {"q": q, "rows": 300, "wt": "json", "fl": ",".join(FIELDS)}
    url = API + "?" + urlencode(params)
    tag = hashlib.sha256(q.encode("utf-8")).hexdigest()
    path = raw / (tag + ".json")
    if path.exists():
        wrapper = json.loads(path.read_text(encoding="utf-8"))
        return wrapper["result"]["response"]["docs"], url
    for i in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": AGENT}), timeout=18) as page:
                parsed = json.load(page)
            rows = parsed["response"]
            if parsed["responseHeader"]["status"] != 0 or rows["numFound"] != len(rows["docs"]):
                raise ValueError(f"ITIS page incomplete: {len(rows['docs'])}/{rows['numFound']}")
            wrapper = {"crawl_date": today, "request_url": url, "result": parsed}
            path.write_text(json.dumps(wrapper, ensure_ascii=False), encoding="utf-8")
            return rows["docs"], url
        except (OSError, ValueError, KeyError) as e:
            if i == 2:
                raise RuntimeError(f"ITIS request failed for {q}: {e}") from e
            time.sleep(i + 1)


def search(group):
    q = "nameWOInd:(" + " OR ".join(map(literal, group)) + ") AND kingdom:Plantae"
    try:
        docs, url = response(q)
    except RuntimeError as e:
        if len(group) == 1:
            print(f"UNVERIFIED {group[0]} {e}", flush=True)
            return {}, {}, set(group)
        mid = len(group) // 2
        left, la, lf = search(group[:mid])
        right, ra, rf = search(group[mid:])
        return left | right, la | ra, lf | rf
    hits = {name_key(n): [] for n in group}
    for doc in docs:
        key = name_key(doc.get("nameWOInd", ""))
        if key in hits:
            item = doc | {"query_url": url}
            hits[key].append(item)
    return hits, {name_key(n):url for n in group}, set()


def target(tsn):
    docs, url = response(f"tsn:{tsn} AND kingdom:Plantae")
    for doc in docs:
        if doc["tsn"] == tsn:
            return tsn, doc | {"query_url": url}
    return tsn, None


with roster_path.open(encoding="utf-8-sig", newline="") as input_handle:
    old = {row["species_name"]: row for row in csv.DictReader(input_handle)}
profiles = json.loads((base / "sources/candidate_names.json").read_text(encoding="utf-8"))
names = {name_key(n): name_key(n) for n in old}
for profile in profiles:
    for ref in profile["candidates"]:
        name = name_key(ref["name"])
        if len(name.split()) in (2, 3) and not name.startswith(("?", "×")):
            names[name] = name
names = sorted(names)
hits, lookup, failures = {}, {}, set()
result_file = root / "itis_followup_search.json"
if result_file.exists():
    prior = json.loads(result_file.read_text(encoding="utf-8"))
    if prior["summary"]["query_date"] == today:
        hits = {n: v for n, v in prior["matched_records"].items() if n in names}
        lookup = {n: v for n, v in prior["names_to_queries"].items() if n in names}
pending = [n for n in names if n not in lookup]
groups = [pending[i:i+16] for i in range(0, len(pending), 16)]
print(f"Checking {len(pending)} new names in {len(groups)} requests. "
      f"{len(lookup)} names already checked today.", flush=True)
with ThreadPoolExecutor(max_workers=6) as pool:
    for batch_hits, batch_urls, batch_failures in pool.map(search, groups):
        hits.update(batch_hits)
        lookup.update(batch_urls)
        failures.update(batch_failures)
accepted = {str(tsn) for docs in hits.values() for item in docs for tsn in item.get("acceptedTSN", [])}
with ThreadPoolExecutor(max_workers=5) as pool:
    accepted = dict(pool.map(target, sorted(accepted, key=int)))
summary = {"query_date": today, "number_of_roster_names": len(old),
           "queried_names": len(names), "successful_names": len(lookup),
           "failed_names": sorted(failures), "raw_hit_count": sum(len(docs) for docs in hits.values())}
result = {"summary":summary, "profiles":profiles, "names_to_queries":lookup,
          "matched_records": {name:docs for name,docs in hits.items() if docs},
          "accepted_targets": accepted}
result_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
for profile in profiles:
    source = {}
    for ref in profile["candidates"]:
        source.setdefault(name_key(ref["name"]), []).append(f'{ref["source"]} [{ref["relation"]}]')
    for name, evidence in source.items():
        for d in hits.get(name, []):
            print(f'{profile["modelling_name"]} | {d["nameWInd"]} {d["taxonAuthor"]} | {d["tsn"]} | '
                  f'{d["usage"]} | {d["rank"]} | {d.get("acceptedTSN", [])} | {"; ".join(set(evidence))}')
print(json.dumps(summary, ensure_ascii=False), flush=True)
