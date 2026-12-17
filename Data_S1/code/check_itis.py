"""Create a 49-name ITIS cross-check without replacing the modelling taxonomy."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import csv
import json
import sys
import time

source = Path(sys.argv[1])
folder = Path("itis_exact_rerun")
raw = folder / "raw"
raw.mkdir(parents=True, exist_ok=True)
api = "https://services.itis.gov/"
from datetime import date as current_date
date = current_date.today().isoformat()
keep = ("tsn", "nameWOInd", "usage", "rank", "kingdom", "taxonAuthor",
        "acceptedTSN", "unacceptReason", "taxonCompleteness", "updateDate")


def query(q):
    params = {"q": q, "rows": 100, "wt": "json", "fl": ",".join(keep)}
    url = api + "?" + urlencode(params)
    for attempt in range(4):
        try:
            req = Request(url, headers={"User-Agent": "ECOINF manuscript taxonomy verification/1.0"})
            with urlopen(req, timeout=16) as res:
                output = json.load(res)
            response = output["response"]
            if output["responseHeader"]["status"] != 0 or response["numFound"] > 100:
                raise ValueError(f"Unusable ITIS response: {q}")
            return url, output
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 + attempt * 2)


def display(item):
    return f'{item["tsn"]} {item["nameWOInd"]} {item.get("taxonAuthor", "")}'.strip()


def check(row):
    name = row["species_name"]
    safe = name.replace(" ", "_")
    report = raw / (safe + ".json")
    if report.exists():
        trace = json.loads(report.read_text(encoding="utf-8"))
        if trace["query_date"] == date and trace["query_name"] == name:
            return row | trace["result"]
    url, out = query(f'nameWOInd:"{name}" AND kingdom:Plantae')
    docs = [d for d in out["response"]["docs"]
            if d["nameWOInd"].casefold() == name.casefold() and d["rank"] == "Species"]
    tsns = {d["tsn"] for d in docs if d["usage"] in {"accepted", "valid"}}
    for d in docs:
        tsns.update(d.get("acceptedTSN", []))
    accepted = {}
    responses = []
    for tsn in sorted(tsns, key=int):
        target = next((d for d in docs if d["tsn"] == tsn), None)
        if target is None:
            target_url, native = query(f"tsn:{tsn}")
            responses.append({"url": target_url, "response": native})
            target = next((d for d in native["response"]["docs"]
                           if d["tsn"] == tsn and d.get("kingdom") == "Plantae"), None)
        if target is not None and target["usage"] in {"accepted", "valid"}:
            accepted[tsn] = target
    if not docs:
        status = "no_exact_species_name_in_query"
    elif not accepted:
        status = "matching_record_accepted_target_unresolved"
    elif len(accepted) > 1:
        status = "multiple_accepted_targets"
    elif not any(d["tsn"] in accepted for d in docs):
        status = "synonym_link_different_accepted_name"
    elif len(docs) > 1:
        status = "multiple_records_one_accepted_target"
    else:
        status = "exact_accepted_name"
    distinct_names = sorted({i["nameWOInd"] for i in accepted.values()})
    note = "Source taxonomy and study labels retained."
    if status == "no_exact_species_name_in_query":
        note = "The exact modelling binomial returned no species-rank Plantae record from ITIS."
    if status == "synonym_link_different_accepted_name":
        note = "ITIS synonym link retained for cross-reference. Review the taxonomic concept against S17."
    if len(docs) > 1:
        note = "All exact-name records retained with authorship. Review in conjunction with S17."
    result = {"itis_query_date": date, "itis_query_name": name, "itis_status": status,
              "itis_exact_record_count": len(docs),
              "itis_exact_records": " | ".join(map(display, docs)),
              "itis_matched_tsns": " | ".join(sorted((d["tsn"] for d in docs), key=int)),
              "itis_accepted_tsns": " | ".join(sorted(accepted, key=int)), "itis_accepted_names": " | ".join(distinct_names),
              "itis_accepted_records": " | ".join(map(display, accepted.values())),
              "itis_search_url": url, "itis_note": note}
    trace = {"query_date": date, "query_name": name, "request_url": url, "response": out,
             "resolved_accepted_tsns": responses, "result": result}
    report.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f'{name} | {status} | {result["itis_accepted_tsns"]}', flush=True)
    return row | result


with source.open(encoding="utf-8-sig", newline="") as file:
    roster = list(csv.DictReader(file))
assert len(roster) == len({row["species_name"] for row in roster}) == 49
with ThreadPoolExecutor(max_workers=5) as pool:
    rows = list(pool.map(check, roster))
with (folder / "ITIS_exact_only.csv").open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
from collections import Counter
counts = dict(Counter(row["itis_status"] for row in rows))
summary = {"date": date, "queries": len(rows), "counts": counts, "matched": sum(int(r["itis_exact_record_count"]) > 0 for r in rows),
           "regional_names": [r["species_name"] for r in rows if not r["verification"].startswith("GBIF_exact")],
           "roster_changed": False}
(folder / "ITIS_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
