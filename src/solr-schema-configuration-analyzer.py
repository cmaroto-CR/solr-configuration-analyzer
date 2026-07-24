import xml.etree.ElementTree as ET
import pandas as pd
from difflib import SequenceMatcher
from itertools import combinations


SCHEMA_FILE = "schema.xml"


def short_name(class_name):
    return class_name.split(".")[-1]


def parse_analyzer(analyzer):
    if analyzer is None:
        return {
            "charfilters": [],
            "tokenizer": "",
            "filters": []
        }

    charfilters = [
        short_name(cf.attrib.get("class", ""))
        for cf in analyzer.findall("charFilter")
    ]

    tokenizer = analyzer.find("tokenizer")
    tokenizer_name = ""

    if tokenizer is not None:
        tokenizer_name = short_name(
            tokenizer.attrib.get("class", "")
        )

    filters = [
        short_name(f.attrib.get("class", ""))
        for f in analyzer.findall("filter")
    ]

    return {
        "charfilters": charfilters,
        "tokenizer": tokenizer_name,
        "filters": filters
    }


tree = ET.parse(SCHEMA_FILE)
root = tree.getroot()

records = []

for ft in root.findall(".//fieldType"):

    name = ft.attrib["name"]

    analyzers = ft.findall("analyzer")

    if not analyzers:
        continue

    for analyzer in analyzers:

        analyzer_type = analyzer.attrib.get(
            "type",
            "default"
        )

        parsed = parse_analyzer(analyzer)

        full_signature = (
            "|".join(parsed["charfilters"])
            + "||"
            + parsed["tokenizer"]
            + "||"
            + "|".join(parsed["filters"])
        )

        records.append({
            "fieldType": name,
            "analyzerType": analyzer_type,
            "tokenizer": parsed["tokenizer"],
            "charFilters":
                ",".join(parsed["charfilters"]),
            "filters":
                ",".join(parsed["filters"]),
            "fullSignature": full_signature,
            "filterSignature":
                "|".join(parsed["filters"])
        })

df = pd.DataFrame(records)

df.to_csv(
    "fieldtype_analyzers.csv",
    index=False
)

#
# Same filters / different tokenizer
#

duplicates = []

for sig, grp in df.groupby("filterSignature"):

    if len(grp) > 1:

        duplicates.append({
            "filterSignature": sig,
            "fieldTypes":
                ", ".join(grp["fieldType"]),
            "tokenizers":
                ", ".join(grp["tokenizer"].unique())
        })

pd.DataFrame(
    duplicates
).to_csv(
    "same_filters_different_tokenizer.csv",
    index=False
)

#
# Similarity matrix
#

rows = []

for a, b in combinations(records, 2):

    score = SequenceMatcher(
        None,
        a["fullSignature"],
        b["fullSignature"]
    ).ratio()

    if score >= 0.75:

        rows.append({
            "fieldTypeA": a["fieldType"],
            "analyzerA": a["analyzerType"],
            "fieldTypeB": b["fieldType"],
            "analyzerB": b["analyzerType"],
            "similarity": round(score, 3)
        })

pd.DataFrame(rows).sort_values(
    "similarity",
    ascending=False
).to_csv(
    "similar_analyzers.csv",
    index=False
)

#TODO: Add a main function that accepts an input schema file (default to data/sample-schema.xml), and optional output path (default to local data/output/similar-analyzers-{CURRENT-DATE-TIME}.csv)
print("Done")