"""
Concept Label Diagnostics Script (CSE 4385)
Calibrated Concept-Based Feedback Model

Generates:
  1. Complete 112-row table of concept statistics, comparing image-level vs class-level prevalence.
  2. Concept groupings: 0-class (inactive), 1-9 classes (rare), and >=10 classes (frequent).
  3. Discrepancy analysis against docs/concept_selection_decision.md.
  4. Task-ceiling analysis with class-level concept labels.
  5. Outputs active_concept_mask.npy ([112] bool).

Outputs saved to:
  - reports/concept_diagnostics.md
  - results/tables/concept_diagnostics.csv
  - outputs/active_concept_mask.npy
"""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def run_diagnostics(project_root: Path) -> Dict:
    # 1. Load Manifest & Concept Mapping
    manifest_path = project_root / "outputs" / "dataset_manifest.json"
    mapping_path = project_root / "data" / "selected_concepts_112.json"
    table_path = project_root / "outputs" / "class_concept_table_train_vote.npy"
    img_labels_path = project_root / "outputs" / "cub_112_concept_labels.npy"
    cls_labels_path = project_root / "outputs" / "cub_112_concept_labels_classlevel.npy"
    classes_file = project_root / "data" / "CUB_200_2011" / "classes.txt"
    raw_attr_file = project_root / "data" / "CUB_200_2011" / "attributes" / "image_attribute_labels.txt"

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    train_ids = manifest["train_ids"]
    official_train_ids = manifest["train_ids"] + manifest["val_ids"] + manifest["calib_ids"]

    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping_data = json.load(f)
    concepts = sorted(mapping_data["concepts"], key=lambda c: c["concept_index"])
    assert len(concepts) == 112, f"Expected 112 concepts, found {len(concepts)}"

    class_concept_table = np.load(table_path)  # [200, 112]
    img_matrix = np.load(img_labels_path)      # [11789, 112]
    cls_matrix = np.load(cls_labels_path)      # [11789, 112]

    train_img = img_matrix[train_ids]
    train_cls = cls_matrix[train_ids]

    # Prevalences on train split
    img_prev = train_img.mean(axis=0)  # [112]
    cls_prev = train_cls.mean(axis=0)  # [112]

    # Classes where majority positive
    classes_per_concept = class_concept_table.sum(axis=0).astype(int)  # [112]

    # 2. Build 112-Row Table Records
    records = []
    for idx, c in enumerate(concepts):
        c_idx = c["concept_index"]
        assert c_idx == idx, f"Index mismatch: {c_idx} vs {idx}"
        records.append({
            "concept_index": c_idx,
            "cub_attribute_id": c["cub_attribute_id"],
            "attribute_name": c["attribute_name"],
            "majority_classes": int(classes_per_concept[idx]),
            "image_prevalence": float(img_prev[idx]),
            "class_prevalence": float(cls_prev[idx]),
        })
    assert len(records) == 112, f"Records count must be 112, got {len(records)}"

    # 3. Groupings
    zero_class = [r for r in records if r["majority_classes"] == 0]
    one_to_nine_class = [r for r in records if 1 <= r["majority_classes"] <= 9]
    gte_ten_class = [r for r in records if r["majority_classes"] >= 10]

    # 4. Save active_concept_mask.npy
    active_mask = (classes_per_concept > 0)
    mask_path = project_root / "outputs" / "active_concept_mask.npy"
    np.save(mask_path, active_mask)

    # 5. Save CSV Table
    csv_dir = project_root / "results" / "tables"
    csv_dir.mkdir(parents=True, exist_ok=True)
    csv_path = csv_dir / "concept_diagnostics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "concept_index", "cub_attribute_id", "attribute_name",
            "majority_classes", "image_prevalence", "class_prevalence"
        ])
        writer.writeheader()
        writer.writerows(records)

    # 6. Task Ceiling Analysis
    vec_to_classes = defaultdict(list)
    for c_idx, row in enumerate(class_concept_table):
        vec_to_classes[tuple(row.astype(int))].append(c_idx + 1)

    unique_vecs = len(vec_to_classes)
    shared_classes = sum(len(c_list) for c_list in vec_to_classes.values() if len(c_list) > 1)
    largest_group = max(len(c_list) for c_list in vec_to_classes.values())

    # Load species names
    class_names = {}
    with open(classes_file, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split()
            if len(p) == 2:
                class_names[int(p[0])] = p[1]

    shared_groups = []
    for vec, c_list in vec_to_classes.items():
        if len(c_list) > 1:
            shared_groups.append([(cid, class_names.get(cid, "Unknown")) for cid in c_list])

    # 7. Discrepancy analysis against raw CUB attributes file
    # Check certainty column
    raw_counts = Counter()
    is_p_one_cert_one = 0
    total_is_p_one = 0
    with open(raw_attr_file, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip().split()
            if len(p) >= 4:
                is_p = int(p[2])
                cert_id = int(p[3])
                raw_counts[(is_p, cert_id)] += 1
                if is_p == 1:
                    total_is_p_one += 1
                    if cert_id == 1:
                        is_p_one_cert_one += 1

    # 8. Generate Markdown Report
    md_path = project_root / "reports" / "concept_diagnostics.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Concept Diagnostics and Validation Report\n\n")
        f.write(f"- **Total Canonical Concepts Audited:** 112\n")
        f.write(f"- **Active Concepts (>= 1 class):** {len(records) - len(zero_class)}\n")
        f.write(f"- **Inactive Concepts (0 classes):** {len(zero_class)}\n\n")

        f.write("## 1. Complete 112-Concept Table\n\n")
        f.write("| Index | CUB ID | Attribute Name | Majority Classes (Train) | Image Prevalence (Train) | Class Prevalence (Train) |\n")
        f.write("| :---: | :---: | :--- | :---: | :---: | :---: |\n")
        for r in records:
            f.write(f"| {r['concept_index']} | {r['cub_attribute_id']} | `{r['attribute_name']}` | {r['majority_classes']} | {r['image_prevalence']*100:.2f}% | {r['class_prevalence']*100:.2f}% |\n")

        f.write("\n## 2. Concept Groupings Summary\n\n")
        f.write(f"- **Group A: 0 Classes ({len(zero_class)} concepts):**\n")
        for r in zero_class:
            f.write(f"  - Concept {r['concept_index']:3d} (CUB {r['cub_attribute_id']:3d}): `{r['attribute_name']}`\n")

        f.write(f"\n- **Group B: 1-9 Classes ({len(one_to_nine_class)} concepts):**\n")
        for r in one_to_nine_class:
            f.write(f"  - Concept {r['concept_index']:3d} (CUB {r['cub_attribute_id']:3d}): `{r['attribute_name']}` (classes: {r['majority_classes']})\n")

        f.write(f"\n- **Group C: >= 10 Classes ({len(gte_ten_class)} concepts)**\n\n")

        f.write("## 3. Explicit Verification of Index 65\n\n")
        r65 = records[65]
        f.write(f"- **Concept Index 65:** `{r65['attribute_name']}` (CUB Attribute ID: {r65['cub_attribute_id']})\n")
        f.write(f"- **Train Majority Classes:** {r65['majority_classes']}\n")
        f.write(f"- **Image Prevalence:** {r65['image_prevalence']*100:.2f}%\n")
        f.write(f"- **Class Prevalence:** {r65['class_prevalence']*100:.2f}%\n\n")

        f.write("## 4. Concept-Label Ceiling Analysis\n\n")
        f.write(f"- **Unique Concept Signatures:** {unique_vecs} / 200 species\n")
        f.write(f"- **Species Sharing Identical Vectors:** {shared_classes} species across {len(shared_groups)} groups\n")
        f.write(f"- **Largest Group Size:** {largest_group}\n")
        for g in shared_groups:
            f.write(f"  - Group: {', '.join([f'{name} (ID {cid})' for cid, name in g])}\n")
        ceiling_acc = (unique_vecs / 200.0) * 100.0
        f.write(f"- **Concept-Label Ceiling Accuracy:** **{ceiling_acc:.2f}%** ({unique_vecs}/200)\n\n")

    return {
        "records": records,
        "zero_class": zero_class,
        "one_to_nine_class": one_to_nine_class,
        "gte_ten_class": gte_ten_class,
        "record_65": records[65],
        "unique_vecs": unique_vecs,
        "shared_classes": shared_classes,
        "largest_group": largest_group,
        "shared_groups": shared_groups,
        "raw_counts": raw_counts,
        "total_is_p_one": total_is_p_one,
        "is_p_one_cert_one": is_p_one_cert_one,
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    res = run_diagnostics(root)
    print("Diagnostics complete.")
    print(f"Total concepts: {len(res['records'])}")
    print(f"0-class concepts: {len(res['zero_class'])}")
    print(f"1-9 class concepts: {len(res['one_to_nine_class'])}")
    print(f">=10 class concepts: {len(res['gte_ten_class'])}")
    print(f"Index 65 is: {res['record_65']}")
    print(f"Concept-label ceiling: {res['unique_vecs']}/200 = {res['unique_vecs']/200*100:.2f}%")
