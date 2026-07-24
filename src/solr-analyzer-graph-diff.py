#!/usr/bin/env python3

import argparse
import csv
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path


# ----------------------------
# Helpers
# ----------------------------

def short_class_name(class_name: str) -> str:
    """
    Convert solr.StandardTokenizerFactory -> StandardTokenizerFactory.
    """
    if not class_name:
        return ""
    return class_name.split(".")[-1]


def normalize_component_name(name: str) -> str:
    """
    Optional normalization hook.
    Currently only strips package prefix already handled elsewhere.
    """
    return short_class_name(name)


def clean_param_value(value: str) -> str:
    """
    Normalize parameter values for stable comparison.
    """
    if value is None:
        return ""
    return str(value).strip()


def params_without_class(element):
    """
    Return all attributes except class, sorted for stable signatures.
    """
    params = {}
    for k, v in element.attrib.items():
        if k == "class":
            continue
        params[k] = clean_param_value(v)

    return dict(sorted(params.items()))


def component_to_string(component, include_params=True):
    """
    Convert a pipeline component to a stable string.

    Example:
      filter:StopFilterFactory(ignoreCase=true,words=stopwords.txt)

    If include_params=False:
      filter:StopFilterFactory
    """
    kind = component["kind"]
    cls = component["class"]

    if not include_params:
        return f"{kind}:{cls}"

    params = component.get("params", {})
    if not params:
        return f"{kind}:{cls}"

    param_str = ",".join(f"{k}={v}" for k, v in sorted(params.items()))
    return f"{kind}:{cls}({param_str})"


def md5_hash(value: str) -> str:
    return hashlib.md5(value.encode("utf-8")).hexdigest()


def sequence_similarity(seq_a, seq_b):
    """
    Ordered similarity between two token/component sequences.
    """
    return SequenceMatcher(None, seq_a, seq_b).ratio()


def jaccard_similarity(seq_a, seq_b):
    """
    Unordered overlap score.
    Useful for identifying shared filters even if order differs.
    """
    set_a = set(seq_a)
    set_b = set(seq_b)

    if not set_a and not set_b:
        return 1.0

    if not set_a or not set_b:
        return 0.0

    return len(set_a & set_b) / len(set_a | set_b)


def list_diff(a, b):
    """
    Return simple items only in A and only in B.
    """
    return {
        "only_in_a": [x for x in a if x not in b],
        "only_in_b": [x for x in b if x not in a]
    }


# ----------------------------
# XML Parsing
# ----------------------------

def extract_pipeline_components(analyzer_el):
    """
    Extract charFilters, tokenizer, and filters as ordered components.

    Returns:
      {
        "charFilters": [...],
        "tokenizer": {...} or None,
        "filters": [...]
      }
    """
    char_filters = []
    filters = []
    tokenizer = None

    for child in list(analyzer_el):
        tag = child.tag

        if tag == "charFilter":
            char_filters.append({
                "kind": "charFilter",
                "class": short_class_name(child.attrib.get("class", "")),
                "params": params_without_class(child)
            })

        elif tag == "tokenizer":
            tokenizer = {
                "kind": "tokenizer",
                "class": short_class_name(child.attrib.get("class", "")),
                "params": params_without_class(child)
            }

        elif tag == "filter":
            filters.append({
                "kind": "filter",
                "class": short_class_name(child.attrib.get("class", "")),
                "params": params_without_class(child)
            })

    return {
        "charFilters": char_filters,
        "tokenizer": tokenizer,
        "filters": filters
    }


def load_analyzers(schema_file):
    """
    Parse Solr schema.xml and create one analyzer node per:
      fieldType + analyzer type

    A fieldType can have:
      - analyzer type="index"
      - analyzer type="query"
      - analyzer with no type, represented as "default"
    """
    tree = ET.parse(schema_file)
    root = tree.getroot()

    analyzers = []

    for field_type in root.findall(".//fieldType"):
        field_type_name = field_type.attrib.get("name", "")
        field_type_class = field_type.attrib.get("class", "")

        analyzer_elements = field_type.findall("analyzer")

        if not analyzer_elements:
            continue

        for analyzer_el in analyzer_elements:
            analyzer_type = analyzer_el.attrib.get("type", "default")

            pipeline = extract_pipeline_components(analyzer_el)

            char_filter_classes = [
                c["class"] for c in pipeline["charFilters"]
            ]

            tokenizer_class = (
                pipeline["tokenizer"]["class"]
                if pipeline["tokenizer"]
                else ""
            )

            filter_classes = [
                f["class"] for f in pipeline["filters"]
            ]

            # Signatures with params
            char_filter_signature = "|".join(
                component_to_string(c, include_params=True)
                for c in pipeline["charFilters"]
            )

            tokenizer_signature = (
                component_to_string(pipeline["tokenizer"], include_params=True)
                if pipeline["tokenizer"]
                else ""
            )

            filter_signature = "|".join(
                component_to_string(f, include_params=True)
                for f in pipeline["filters"]
            )

            full_signature = " || ".join([
                char_filter_signature,
                tokenizer_signature,
                filter_signature
            ])

            # Structural signatures without params
            char_filter_structure = "|".join(
                component_to_string(c, include_params=False)
                for c in pipeline["charFilters"]
            )

            tokenizer_structure = (
                component_to_string(pipeline["tokenizer"], include_params=False)
                if pipeline["tokenizer"]
                else ""
            )

            filter_structure = "|".join(
                component_to_string(f, include_params=False)
                for f in pipeline["filters"]
            )

            full_structure = " || ".join([
                char_filter_structure,
                tokenizer_structure,
                filter_structure
            ])

            node_id = f"{field_type_name}::{analyzer_type}"

            analyzers.append({
                "node_id": node_id,
                "field_type": field_type_name,
                "field_type_class": field_type_class,
                "analyzer_type": analyzer_type,

                "char_filter_classes": char_filter_classes,
                "tokenizer_class": tokenizer_class,
                "filter_classes": filter_classes,

                "char_filters": pipeline["charFilters"],
                "tokenizer": pipeline["tokenizer"],
                "filters": pipeline["filters"],

                "char_filter_signature": char_filter_signature,
                "tokenizer_signature": tokenizer_signature,
                "filter_signature": filter_signature,
                "full_signature": full_signature,

                "char_filter_structure": char_filter_structure,
                "tokenizer_structure": tokenizer_structure,
                "filter_structure": filter_structure,
                "full_structure": full_structure,

                "full_hash": md5_hash(full_signature),
                "structure_hash": md5_hash(full_structure),
                "filter_hash": md5_hash(filter_signature),
                "filter_structure_hash": md5_hash(filter_structure)
            })

    return analyzers


# ----------------------------
# Difference Classification
# ----------------------------

def same_filter_classes(a, b):
    return a["filter_classes"] == b["filter_classes"]


def same_char_filter_classes(a, b):
    return a["char_filter_classes"] == b["char_filter_classes"]


def same_tokenizer_class(a, b):
    return a["tokenizer_class"] == b["tokenizer_class"]


def same_filter_signature(a, b):
    return a["filter_signature"] == b["filter_signature"]


def same_filter_structure(a, b):
    return a["filter_structure"] == b["filter_structure"]


def same_full_signature(a, b):
    return a["full_signature"] == b["full_signature"]


def same_full_structure(a, b):
    return a["full_structure"] == b["full_structure"]


def component_params_differ_same_structure(a, b):
    """
    True when full structure is identical but full signature differs.
    This usually means same classes in same order, but parameters differ.
    """
    return same_full_structure(a, b) and not same_full_signature(a, b)


def filter_params_differ_same_filter_structure(a, b):
    """
    True when filter classes are same and in same order, but filter params differ.
    """
    return same_filter_structure(a, b) and not same_filter_signature(a, b)


def one_filter_difference(a, b):
    """
    Approximate check: filter chains differ by one inserted/removed/replaced filter.
    Uses SequenceMatcher opcodes over filter class names.
    """
    fa = a["filter_classes"]
    fb = b["filter_classes"]

    matcher = SequenceMatcher(None, fa, fb)
    edits = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            edits.append((tag, i2 - i1, j2 - j1))

    if len(edits) != 1:
        return False

    tag, len_a, len_b = edits[0]

    # One insertion, deletion, or one-for-one replacement.
    return (
        (tag == "insert" and len_a == 0 and len_b == 1) or
        (tag == "delete" and len_a == 1 and len_b == 0) or
        (tag == "replace" and len_a == 1 and len_b == 1)
    )


def classify_difference(a, b):
    """
    Assign a human-readable relationship type for graph edges.

    Higher-priority / more explainable classifications are evaluated first.
    """

    if same_full_signature(a, b):
        return "EXACT_MATCH"

    if same_full_structure(a, b):
        return "SAME_STRUCTURE_DIFFERENT_PARAMS"

    if (
        same_char_filter_classes(a, b)
        and same_filter_signature(a, b)
        and not same_tokenizer_class(a, b)
    ):
        return "TOKENIZER_ONLY_DIFFERENCE"

    if (
        same_char_filter_classes(a, b)
        and same_filter_structure(a, b)
        and not same_filter_signature(a, b)
        and same_tokenizer_class(a, b)
    ):
        return "FILTER_PARAMS_ONLY_DIFFERENCE"

    if (
        same_char_filter_classes(a, b)
        and same_filter_structure(a, b)
        and not same_tokenizer_class(a, b)
    ):
        return "TOKENIZER_AND_FILTER_PARAMS_DIFFERENCE"

    if (
        same_filter_signature(a, b)
        and not same_char_filter_classes(a, b)
        and same_tokenizer_class(a, b)
    ):
        return "CHAR_FILTER_ONLY_DIFFERENCE"

    if one_filter_difference(a, b) and same_tokenizer_class(a, b):
        return "ONE_FILTER_DIFFERENCE"

    if same_filter_structure(a, b) and not same_tokenizer_class(a, b):
        return "SAME_FILTER_CLASSES_DIFFERENT_TOKENIZER_OR_PARAMS"

    if same_tokenizer_class(a, b) and same_char_filter_classes(a, b):
        return "SAME_TOKENIZER_RELATED_FILTER_CHAIN"

    return "SIMILAR_ANALYZER"

def consolidation_score(edge_context):
    """
    Assign a 0-100 score representing how strong the consolidation opportunity is.

    Higher score = stronger candidate for consolidation or shared analyzer-family governance.
    """

    relationship = edge_context["relationship"]
    structure_similarity = edge_context["structure_similarity"]
    full_similarity = edge_context["full_similarity"]
    filter_ordered_similarity = edge_context["filter_ordered_similarity"]
    filter_jaccard_similarity = edge_context["filter_jaccard_similarity"]

    base_scores = {
        "EXACT_MATCH": 100,
        "SAME_STRUCTURE_DIFFERENT_PARAMS": 95,
        "FILTER_PARAMS_ONLY_DIFFERENCE": 90,
        "TOKENIZER_ONLY_DIFFERENCE": 85,
        "TOKENIZER_AND_FILTER_PARAMS_DIFFERENCE": 80,
        "CHAR_FILTER_ONLY_DIFFERENCE": 78,
        "ONE_FILTER_DIFFERENCE": 72,
        "SAME_FILTER_CLASSES_DIFFERENT_TOKENIZER_OR_PARAMS": 68,
        "SAME_TOKENIZER_RELATED_FILTER_CHAIN": 55,
        "SIMILAR_ANALYZER": 40
    }

    score = base_scores.get(relationship, 0)

    # Similarity bonus for non-exact relationships.
    if relationship not in {
        "EXACT_MATCH",
        "SAME_STRUCTURE_DIFFERENT_PARAMS",
        "FILTER_PARAMS_ONLY_DIFFERENCE"
    }:
        if structure_similarity >= 0.95:
            score += 8
        elif structure_similarity >= 0.90:
            score += 5
        elif structure_similarity >= 0.85:
            score += 3

        if filter_ordered_similarity >= 0.95:
            score += 5
        elif filter_ordered_similarity >= 0.85:
            score += 3

        if filter_jaccard_similarity >= 0.95:
            score += 3

    # Penalize low full similarity when structure is only loosely related.
    if full_similarity < 0.60 and structure_similarity < 0.75:
        score -= 10

    return max(0, min(100, round(score)))


def consolidation_tier(score):
    """
    Map numeric score to an actionable tier.
    """
    if score >= 95:
        return "Tier 1 - Immediate consolidation"
    if score >= 85:
        return "Tier 2 - Strong consolidation candidate"
    if score >= 70:
        return "Tier 3 - Analyzer-family candidate"
    if score >= 55:
        return "Tier 4 - Governance/documentation candidate"
    return "Tier 5 - Low consolidation value"


def consolidation_recommendation(relationship, score):
    """
    Human-readable recommendation.
    """

    if relationship == "EXACT_MATCH":
        return (
            "Consolidate. Analyzer chains and parameters are identical. "
            "Consider replacing duplicate fieldTypes with a shared base fieldType."
        )

    if relationship == "SAME_STRUCTURE_DIFFERENT_PARAMS":
        return (
            "Create a shared analyzer template or base family. "
            "Keep parameterized resources separate only if they support different vocabularies, locales, or business rules."
        )

    if relationship == "FILTER_PARAMS_ONLY_DIFFERENCE":
        return (
            "Review filter parameters. If parameter differences are resource-file or locale differences, "
            "standardize through managed resources or naming conventions."
        )

    if relationship == "TOKENIZER_ONLY_DIFFERENCE":
        return (
            "Strong family candidate. Filters are aligned and only tokenizer behavior differs. "
            "Document as one analyzer family with tokenizer variants."
        )

    if relationship == "TOKENIZER_AND_FILTER_PARAMS_DIFFERENCE":
        return (
            "Likely same analyzer family. Review tokenizer intent and parameter differences before consolidation."
        )

    if relationship == "CHAR_FILTER_ONLY_DIFFERENCE":
        return (
            "Keep specialized variant if char filtering handles source-specific content such as HTML or cleanup rules. "
            "Otherwise move common tokenizer and filters into a shared base pattern."
        )

    if relationship == "ONE_FILTER_DIFFERENCE":
        return (
            "Review whether the additional, missing, or replaced filter is intentional. "
            "Good documentation or template-consolidation candidate."
        )

    if relationship == "SAME_FILTER_CLASSES_DIFFERENT_TOKENIZER_OR_PARAMS":
        return (
            "Potential analyzer family. Same filter classes indicate shared purpose, but tokenizer or parameters may justify separation."
        )

    if relationship == "SAME_TOKENIZER_RELATED_FILTER_CHAIN":
        return (
            "Related analyzer design. Usually not an immediate consolidation candidate, "
            "but useful for governance, naming, and analyzer-family documentation."
        )

    if score >= 55:
        return (
            "Low-to-medium consolidation value. Review manually before changing schema behavior."
        )

    return (
        "Low consolidation value. Keep separate unless business requirements indicate otherwise."
    )

def build_component_diff(a, b):
    """
    Create a structured difference payload for the edge.
    """
    return {
        "char_filter_class_diff": list_diff(
            a["char_filter_classes"],
            b["char_filter_classes"]
        ),
        "tokenizer_a": a["tokenizer_class"],
        "tokenizer_b": b["tokenizer_class"],
        "filter_class_diff": list_diff(
            a["filter_classes"],
            b["filter_classes"]
        ),
        "filter_classes_a": a["filter_classes"],
        "filter_classes_b": b["filter_classes"],
        "char_filter_signature_a": a["char_filter_signature"],
        "char_filter_signature_b": b["char_filter_signature"],
        "tokenizer_signature_a": a["tokenizer_signature"],
        "tokenizer_signature_b": b["tokenizer_signature"],
        "filter_signature_a": a["filter_signature"],
        "filter_signature_b": b["filter_signature"]
    }


# ----------------------------
# Graph Construction
# ----------------------------

def build_edges(analyzers, min_similarity=0.72, include_cross_analyzer_types=True):
    """
    Compare every pair of analyzer nodes and create edges when they are related.

    Similarity is computed two ways:
      - full_signature_similarity: includes params
      - structure_similarity: ignores params
    """
    edges = []

    for a, b in itertools.combinations(analyzers, 2):

        if not include_cross_analyzer_types:
            if a["analyzer_type"] != b["analyzer_type"]:
                continue

        full_seq_a = (
            a["char_filter_signature"].split("|")
            + [a["tokenizer_signature"]]
            + a["filter_signature"].split("|")
        )

        full_seq_b = (
            b["char_filter_signature"].split("|")
            + [b["tokenizer_signature"]]
            + b["filter_signature"].split("|")
        )

        # Remove empty tokens
        full_seq_a = [x for x in full_seq_a if x]
        full_seq_b = [x for x in full_seq_b if x]

        struct_seq_a = (
            a["char_filter_structure"].split("|")
            + [a["tokenizer_structure"]]
            + a["filter_structure"].split("|")
        )

        struct_seq_b = (
            b["char_filter_structure"].split("|")
            + [b["tokenizer_structure"]]
            + b["filter_structure"].split("|")
        )

        struct_seq_a = [x for x in struct_seq_a if x]
        struct_seq_b = [x for x in struct_seq_b if x]

        full_similarity = sequence_similarity(full_seq_a, full_seq_b)
        structure_similarity = sequence_similarity(struct_seq_a, struct_seq_b)

        filter_ordered_similarity = sequence_similarity(
            a["filter_classes"],
            b["filter_classes"]
        )

        filter_jaccard_similarity = jaccard_similarity(
            a["filter_classes"],
            b["filter_classes"]
        )

        relationship = classify_difference(a, b)

        score_context = {
            "relationship": relationship,
            "full_similarity": full_similarity,
            "structure_similarity": structure_similarity,
            "filter_ordered_similarity": filter_ordered_similarity,
            "filter_jaccard_similarity": filter_jaccard_similarity
        }

        score = consolidation_score(score_context)
        tier = consolidation_tier(score)
        recommendation = consolidation_recommendation(relationship, score)

        # Keep high-value classifications even if similarity threshold is lower.
        important_relationships = {
            "EXACT_MATCH",
            "SAME_STRUCTURE_DIFFERENT_PARAMS",
            "TOKENIZER_ONLY_DIFFERENCE",
            "FILTER_PARAMS_ONLY_DIFFERENCE",
            "TOKENIZER_AND_FILTER_PARAMS_DIFFERENCE",
            "CHAR_FILTER_ONLY_DIFFERENCE",
            "ONE_FILTER_DIFFERENCE",
            "SAME_FILTER_CLASSES_DIFFERENT_TOKENIZER_OR_PARAMS"
        }

        keep_edge = (
            relationship in important_relationships
            or structure_similarity >= min_similarity
            or full_similarity >= min_similarity
        )

        if not keep_edge:
            continue

        diff = build_component_diff(a, b)

        edges.append({
            "source": a["node_id"],
            "target": b["node_id"],
            "source_field_type": a["field_type"],
            "source_analyzer_type": a["analyzer_type"],
            "target_field_type": b["field_type"],
            "target_analyzer_type": b["analyzer_type"],
            "relationship": relationship,

            "consolidation_score": score,
            "consolidation_tier": tier,
            "consolidation_recommendation": recommendation,

            "full_similarity": round(full_similarity, 4),
            "structure_similarity": round(structure_similarity, 4),
            "filter_ordered_similarity": round(filter_ordered_similarity, 4),
            "filter_jaccard_similarity": round(filter_jaccard_similarity, 4),

            "tokenizer_a": diff["tokenizer_a"],
            "tokenizer_b": diff["tokenizer_b"],
            "filters_a": " > ".join(diff["filter_classes_a"]),
            "filters_b": " > ".join(diff["filter_classes_b"]),
            "only_filters_in_a": " > ".join(diff["filter_class_diff"]["only_in_a"]),
            "only_filters_in_b": " > ".join(diff["filter_class_diff"]["only_in_b"]),
            "char_filters_a": " > ".join(a["char_filter_classes"]),
            "char_filters_b": " > ".join(b["char_filter_classes"]),
            "component_diff_json": json.dumps(diff, ensure_ascii=False)
        })

    return edges


def connected_components(nodes, edges):
    """
    Compute connected components over kept graph edges.
    """
    adjacency = defaultdict(set)

    for node in nodes:
        adjacency[node["node_id"]]

    for edge in edges:
        adjacency[edge["source"]].add(edge["target"])
        adjacency[edge["target"]].add(edge["source"])

    seen = set()
    components = []

    for node_id in adjacency:
        if node_id in seen:
            continue

        queue = deque([node_id])
        seen.add(node_id)
        component = []

        while queue:
            current = queue.popleft()
            component.append(current)

            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append(neighbor)

        components.append(sorted(component))

    return components


# ----------------------------
# Export
# ----------------------------

def write_nodes_csv(analyzers, output_file):
    fields = [
        "node_id",
        "field_type",
        "field_type_class",
        "analyzer_type",
        "tokenizer_class",
        "char_filter_signature",
        "filter_signature",
        "full_signature",
        "full_hash",
        "full_structure",
        "structure_hash",
        "filter_structure_hash"
    ]

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for row in analyzers:
            writer.writerow({k: row.get(k, "") for k in fields})


def write_edges_csv(edges, output_file):
    fields = [
        "source",
        "target",
        "source_field_type",
        "source_analyzer_type",
        "target_field_type",
        "target_analyzer_type",

        "relationship",
        "consolidation_score",
        "consolidation_tier",
        "consolidation_recommendation",

        "full_similarity",
        "structure_similarity",
        "filter_ordered_similarity",
        "filter_jaccard_similarity",

        "tokenizer_a",
        "tokenizer_b",
        "char_filters_a",
        "char_filters_b",
        "filters_a",
        "filters_b",
        "only_filters_in_a",
        "only_filters_in_b",
        "component_diff_json"
    ]

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for edge in edges:
            writer.writerow({k: edge.get(k, "") for k in fields})


def write_components_csv(components, output_file):
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "cluster_id",
                "cluster_size",
                "nodes"
            ]
        )
        writer.writeheader()

        for i, component in enumerate(components, start=1):
            writer.writerow({
                "cluster_id": i,
                "cluster_size": len(component),
                "nodes": ", ".join(component)
            })

def write_consolidation_candidates_csv(edges, output_file, min_score=55):
    """
    Create a prioritized consolidation report.

    This is the main executive/actionable output:
      highest score first,
      strongest relationships first.
    """

    candidate_edges = [
        edge for edge in edges
        if int(edge.get("consolidation_score", 0)) >= min_score
    ]

    candidate_edges = sorted(
        candidate_edges,
        key=lambda e: (
            -int(e.get("consolidation_score", 0)),
            e.get("relationship", ""),
            e.get("source", ""),
            e.get("target", "")
        )
    )

    fields = [
        "consolidation_score",
        "consolidation_tier",
        "relationship",
        "source",
        "target",
        "source_field_type",
        "source_analyzer_type",
        "target_field_type",
        "target_analyzer_type",
        "structure_similarity",
        "full_similarity",
        "tokenizer_a",
        "tokenizer_b",
        "only_filters_in_a",
        "only_filters_in_b",
        "consolidation_recommendation"
    ]

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for edge in candidate_edges:
            writer.writerow({k: edge.get(k, "") for k in fields})

def dot_safe(value):
    """
    Escape string for Graphviz DOT.
    """
    value = str(value)
    value = value.replace("\\", "\\\\")
    value = value.replace('"', '\\"')
    return value


def relationship_color(relationship):
    """
    Basic color coding for Graphviz.
    """
    colors = {
        "EXACT_MATCH": "darkgreen",
        "SAME_STRUCTURE_DIFFERENT_PARAMS": "blue",
        "TOKENIZER_ONLY_DIFFERENCE": "orange",
        "FILTER_PARAMS_ONLY_DIFFERENCE": "purple",
        "TOKENIZER_AND_FILTER_PARAMS_DIFFERENCE": "brown",
        "CHAR_FILTER_ONLY_DIFFERENCE": "goldenrod",
        "ONE_FILTER_DIFFERENCE": "red",
        "SAME_FILTER_CLASSES_DIFFERENT_TOKENIZER_OR_PARAMS": "darkorange",
        "SAME_TOKENIZER_RELATED_FILTER_CHAIN": "gray40",
        "SIMILAR_ANALYZER": "gray60"
    }

    return colors.get(relationship, "gray60")

def score_penwidth(score):
    """
    Graphviz edge thickness based on consolidation opportunity.
    """
    try:
        score = int(score)
    except Exception:
        return 1

    if score >= 95:
        return 5
    if score >= 85:
        return 4
    if score >= 70:
        return 3
    if score >= 55:
        return 2
    return 1

def write_graphviz_dot(analyzers, edges, output_file):
    """
    Export Graphviz DOT file.

    Render example:
      dot -Tpng analyzer_graph.dot -o analyzer_graph.png
    """
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("graph SolrAnalyzerDiff {\n")
        f.write('  graph [rankdir=LR, overlap=false, splines=true];\n')
        f.write('  node [shape=box, style="rounded,filled", fillcolor="#F7F7F7", fontsize=10];\n')
        f.write('  edge [fontsize=9];\n\n')

        for node in analyzers:
            label = (
                f"{node['field_type']}\\n"
                f"{node['analyzer_type']}\\n"
                f"{node['tokenizer_class']}"
            )
            f.write(
                f'  "{dot_safe(node["node_id"])}" '
                f'[label="{dot_safe(label)}"];\n'
            )

        f.write("\n")

        for edge in edges:
            color = relationship_color(edge["relationship"])
            penwidth = score_penwidth(edge.get("consolidation_score", 0))

            label = (
                f"{edge['relationship']}\\n"
                f"score={edge.get('consolidation_score', '')}\\n"
                f"struct={edge['structure_similarity']}"
            )

            f.write(
                f'  "{dot_safe(edge["source"])}" -- "{dot_safe(edge["target"])}" '
                f'[label="{dot_safe(label)}", '
                f'color="{color}", '
                f'fontcolor="{color}", '
                f'penwidth="{penwidth}"];\n'
            )

        f.write("}\n")


def find_dot_executable():
    """
    Locate the Graphviz dot executable from PATH or common Windows install paths.
    """
    candidates = []

    dot_path = shutil.which("dot")
    if dot_path:
        candidates.append(dot_path)

    for base_dir in [
        os.environ.get("ProgramFiles"),
        os.environ.get("ProgramFiles(x86)"),
        r"C:\Program Files\Graphviz\bin",
        r"C:\Program Files (x86)\Graphviz\bin"
    ]:
        if base_dir:
            candidates.append(str(Path(base_dir) / "Graphviz" / "bin" / "dot.exe"))
            candidates.append(str(Path(base_dir) / "Graphviz" / "bin" / "dot"))

    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return str(candidate)

    return None


def export_dot_to_png(dot_file, png_file):
    """
    Render the generated DOT file to PNG using Graphviz if available.
    """
    dot_executable = find_dot_executable()
    if not dot_executable:
        print("Graphviz 'dot' executable not found; skipped PNG export.")
        return False

    result = subprocess.run(
        [dot_executable, "-Tpng", dot_file, "-o", png_file],
        capture_output=True,
        text=True,
        check=False
    )

    if result.returncode != 0:
        error_msg = result.stderr.strip() or result.stdout.strip() or "unknown Graphviz error"
        print(f"Failed to export PNG from {dot_file}: {error_msg}")
        return False

    return True


def write_markdown_report(analyzers, edges, components, output_file):
    """
    Human-readable report.
    """
    relationship_counts = defaultdict(int)

    for edge in edges:
        relationship_counts[edge["relationship"]] += 1

    tier_counts = defaultdict(int)

    for edge in edges:
        tier_counts[edge.get("consolidation_tier", "Unknown")] += 1

    top_edges = sorted(
        edges,
        key=lambda e: (
            e["relationship"] != "EXACT_MATCH",
            -float(e["structure_similarity"]),
            -float(e["full_similarity"])
        )
    )

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("# Solr Analyzer Graph-Based Differences Report\n\n")

        f.write("## Summary\n\n")
        f.write(f"- Analyzer nodes: {len(analyzers)}\n")
        f.write(f"- Difference edges: {len(edges)}\n")
        f.write(f"- Analyzer clusters: {len(components)}\n\n")

        f.write("## Relationship Counts\n\n")
        f.write("| Relationship | Count |\n")
        f.write("|---|---:|\n")

        f.write("\n## Consolidation Tier Counts\n\n")
        f.write("| Tier | Count |\n")
        f.write("|---|---:|\n")

        for tier, count in sorted(tier_counts.items()):
            f.write(f"| {tier} | {count} |\n")

        for rel, count in sorted(relationship_counts.items()):
            f.write(f"| {rel} | {count} |\n")

        f.write("\n## Analyzer Clusters\n\n")
        f.write("| Cluster | Size | Nodes |\n")
        f.write("|---:|---:|---|\n")

        for i, component in enumerate(components, start=1):
            f.write(
                f"| {i} | {len(component)} | "
                f"{', '.join(component)} |\n"
            )

        f.write("\n## Top Consolidation Candidates\n\n")
        f.write(
            "| Score | Tier | Source | Target | Relationship | "
            "Structure Similarity | Full Similarity | Recommendation |\n"
        )
        f.write("|---:|---|---|---|---|---:|---:|---|\n")

        top_candidates = sorted(
            edges,
            key=lambda e: (
                -int(e.get("consolidation_score", 0)),
                e.get("relationship", ""),
                e.get("source", "")
            )
        )

        for edge in top_candidates[:100]:
            f.write(
                f"| {edge.get('consolidation_score', '')} | "
                f"{edge.get('consolidation_tier', '')} | "
                f"{edge['source']} | "
                f"{edge['target']} | "
                f"{edge['relationship']} | "
                f"{edge['structure_similarity']} | "
                f"{edge['full_similarity']} | "
                f"{edge.get('consolidation_recommendation', '').replace('|', '/')} |\n"
            )

        for edge in top_edges[:100]:
            f.write(
                f"| {edge['source']} | {edge['target']} | "
                f"{edge['relationship']} | "
                f"{edge['structure_similarity']} | "
                f"{edge['full_similarity']} | "
                f"{edge['tokenizer_a']} | "
                f"{edge['tokenizer_b']} |\n"
            )

        f.write("\n## Notes\n\n")
        f.write("- `EXACT_MATCH` means the full analyzer chain and parameters match.\n")
        f.write("- `SAME_STRUCTURE_DIFFERENT_PARAMS` means the same component classes appear in the same order, but parameters differ.\n")
        f.write("- `TOKENIZER_ONLY_DIFFERENCE` means char filters and token filters match, but tokenizer differs.\n")
        f.write("- `FILTER_PARAMS_ONLY_DIFFERENCE` means filter classes match in order, but filter attributes differ.\n")
        f.write("- `ONE_FILTER_DIFFERENCE` means the filter chain differs by approximately one inserted, removed, or replaced filter.\n")


# ----------------------------
# Main
# ----------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Create a graph-based differences report for Solr fieldType analyzers."
    )

    parser.add_argument(
        "schema",
        nargs="?",
        default=str(Path(__file__).resolve().parents[1] / "data" / "sample-schema.xml"),
        help="Path to Solr schema.xml. Default: data/sample-schema.xml"
    )

    parser.add_argument(
        "--min-similarity",
        type=float,
        default=0.72,
        help="Minimum similarity for generic SIMILAR_ANALYZER edges. Default: 0.72"
    )

    parser.add_argument(
        "--same-analyzer-type-only",
        action="store_true",
        help="Only compare index with index, query with query, default with default."
    )

    parser.add_argument(
        "--prefix",
        default=None,
        help="Output file prefix. A short date/time stamp will be appended in dd-mmm-yy_24HHMISS format."
    )

    args = parser.parse_args()

    timestamp = datetime.now().strftime("%d-%b-%y_%H%M%S")
    repo_root = Path(__file__).resolve().parents[1]
    prefix_arg = args.prefix or "solr_analyzer"
    prefix_path = Path(prefix_arg)

    if prefix_path.is_absolute():
        output_prefix = prefix_path
    elif prefix_path.parent == Path("."):
        output_prefix = repo_root / "data" / "output" / prefix_path.name
    else:
        output_prefix = repo_root / prefix_path

    output_prefix = output_prefix.parent / f"{output_prefix.name}_{timestamp}"
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    analyzers = load_analyzers(args.schema)

    edges = build_edges(
        analyzers,
        min_similarity=args.min_similarity,
        include_cross_analyzer_types=not args.same_analyzer_type_only
    )

    components = connected_components(analyzers, edges)

    nodes_csv = f"{output_prefix}_nodes.csv"
    edges_csv = f"{output_prefix}_graph_edges.csv"
    clusters_csv = f"{output_prefix}_clusters.csv"
    candidates_csv = f"{output_prefix}_consolidation_candidates.csv"
    dot_file = f"{output_prefix}_graph.dot"
    png_file = f"{output_prefix}_graph.png"
    markdown_file = f"{output_prefix}_report.md"

    write_nodes_csv(analyzers, nodes_csv)
    write_edges_csv(edges, edges_csv)
    write_components_csv(components, clusters_csv)
    write_consolidation_candidates_csv(edges, candidates_csv, min_score=55)
    write_graphviz_dot(analyzers, edges, dot_file)
    export_dot_to_png(dot_file, png_file)
    write_markdown_report(analyzers, edges, components, markdown_file)

    print("Generated:")
    print(f"  {nodes_csv}")
    print(f"  {edges_csv}")
    print(f"  {clusters_csv}")
    print(f"  {candidates_csv}")
    print(f"  {dot_file}")
    if Path(png_file).exists():
        print(f"  {png_file}")
    print(f"  {markdown_file}")


if __name__ == "__main__":
    main()