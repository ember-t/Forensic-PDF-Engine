"""Optional, independent text evaluation. See docs/production.zh-CN.md for the protocol."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter, sleep
from urllib.parse import quote
from urllib.request import urlopen

REV = "aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec"
BASE = f"https://huggingface.co/datasets/opendatalab/OmniDocBench/resolve/{REV}/"
LANGS = ("simplified_chinese", "english", "en_ch_mixed")
TYPES = {"title", "text_block", "header", "page_number", "footer", "page_footnote"}


def fetch(name, path):
    if path.is_file():
        return
    for attempt in range(3):
        try:
            with urlopen(BASE + quote(name), timeout=90) as response:
                data = response.read()
            if name.endswith(".png") and not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("expected PNG")
            path.write_bytes(data)
            return
        except OSError:
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def prepare(root, holdout):
    images = root / "images"
    images.mkdir(parents=True, exist_ok=True)
    labels = root / "OmniDocBench.json"
    fetch(labels.name, labels)
    if sha256(labels.read_bytes()).hexdigest() != "a45cd84b04ad8b793e775089640e6b681209abea33ead54c1828ddca35fae496":
        raise ValueError("unexpected annotation digest")
    pages = sorted(json.loads(labels.read_bytes()),
                   key=lambda p: sha256(p["page_info"]["image_path"].encode()).digest())
    rows = []
    for lang in LANGS:
        selected = 0
        for page in pages:
            info = page["page_info"]
            attrs = info["page_attribute"]
            if attrs["layout"] != "single_column" or attrs["language"] != lang:
                continue
            boxes = page["layout_dets"]
            if not boxes or not all(b["category_type"] in TYPES and b.get("text")
                                    and "$" not in b["text"] and b.get("order") is not None for b in boxes):
                continue
            rows.append(dict(id=f"page-{len(rows):02}", language=lang, image=info["image_path"],
                             text="\n".join(b["text"] for b in sorted(boxes, key=lambda b: b["order"]))))
            selected += 1
            if selected == 10:
                break
        if selected != 10:
            raise ValueError("not enough pages")
    if holdout:
        seen = {r["image"] for r in rows}
        rows = []
        for page in pages:
            info = page["page_info"]
            attrs = info["page_attribute"]
            boxes = page["layout_dets"]
            if info["image_path"] in seen or attrs["data_source"] == "PPT2PDF":
                continue
            if not boxes or not all(b["category_type"] in TYPES and b.get("text")
                                    and "$" not in b["text"] and b.get("order") is not None for b in boxes):
                continue
            rows.append(dict(id=f"held-{len(rows):02}", language=attrs["language"], image=info["image_path"],
                             text="\n".join(b["text"] for b in sorted(boxes, key=lambda b: b["order"]))))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda r: fetch("images/" + r["image"], images / (r["id"] + ".png")), rows))
    write_json(root / "references.json", rows)


def rapid(root, refs):
    from rapidocr import RapidOCR
    engine = RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads": 2,
                              "EngineConfig.onnxruntime.inter_op_num_threads": 1})
    predictions = {}
    for row in refs:
        key = row["id"]
        start = perf_counter()
        output = engine(str(root / "images" / (key + ".png")))
        predictions[key] = dict(text="\n".join(output.txts or []), ms=round((perf_counter()-start)*1000))
        print(key, predictions[key]["ms"], flush=True)
    write_json(root / "rapid.json", predictions)


def score(root, refs):
    from rapidfuzz.distance.Levenshtein import distance
    rapid_results = json.loads((root / "rapid.json").read_bytes())
    results = []
    diffusion = {m: dict(retries=0, changed=0, selected_changes=0, edits_delta=0,
                         pages_better=0, pages_worse=0) for m in ("tiny", "small")}
    for row in refs:
        key = row["id"]
        ref = "".join(row["text"].split())
        result = dict(image=row["image"], language=row["language"], chars=len(ref),
                      rapid_edits=distance(ref, "".join(rapid_results[key]["text"].split())),
                      rapid_ms=rapid_results[key]["ms"])
        digest = sha256((root / "images" / (key + ".png")).read_bytes()).hexdigest()
        for model in ("tiny", "small"):
            audit = json.loads((root / ("final-" + model) / key / "audit.json").read_bytes())
            if audit["source_sha256"] != digest or audit["model"] != "PP-OCRv6_" + model:
                raise ValueError("input or model mismatch")
            page = audit["pages"][0]
            pred = "".join(line["text"] for line in page["lines"])
            result[model + "_edits"] = distance(ref, "".join(pred.split()))
            result[model + "_ms"] = page["elapsed_ms"]
            result[model + "_lines"] = len(page["lines"])
            result[model + "_review"] = audit["review_count"]
            # Counterfactual only. The CLI never overwrites the raw reading.
            d = diffusion[model]
            candidate = []
            for line in page["lines"]:
                value = line["text"]
                alt = line.get("diffusion_candidate")
                if alt:
                    d["retries"] += 1
                    d["changed"] += alt["text"] != value
                    if alt["confidence"] > line["confidence"]:
                        d["selected_changes"] += alt["text"] != value
                        value = alt["text"]
                candidate.append(value)
            delta = distance(ref, "".join("".join(candidate).split())) - result[model + "_edits"]
            d["edits_delta"] += delta
            d["pages_better"] += delta < 0
            d["pages_worse"] += delta > 0
        results.append(result)
    summary = {}
    for lang in sorted({p["language"] for p in results}) + ["all"]:
        pages = [p for p in results if lang == "all" or p["language"] == lang]
        chars = sum(p["chars"] for p in pages)
        entry = dict(pages=len(pages), chars=chars)
        for engine in ("tiny", "small", "rapid"):
            entry[engine + "_cer"] = sum(p[engine + "_edits"] for p in pages) / chars
            entry[engine + "_median_cer"] = median(p[engine + "_edits"] / p["chars"] for p in pages)
            entry[engine + "_median_ms"] = median(p[engine + "_ms"] for p in pages)
            if engine != "rapid":
                delta = [p[engine + "_edits"] - p["rapid_edits"] for p in pages]
                entry[engine + "_wins_ties_losses"] = [sum(d < 0 for d in delta), delta.count(0),
                                                       sum(d > 0 for d in delta)]
                entry[engine + "_lines"] = sum(p[engine + "_lines"] for p in pages)
                entry[engine + "_review"] = sum(p[engine + "_review"] for p in pages)
        summary[lang] = entry
    print(json.dumps(summary, indent=2))
    write_json(root / "comparison.json", dict(revision=REV, summary=summary,
                                               diffusion_diagnostic=diffusion, pages=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "rapid", "score"])
    parser.add_argument("--root", type=Path, default=Path("artifacts/compare"))
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(args.root, args.holdout)
    else:
        references = json.loads((args.root / "references.json").read_bytes())
        {"rapid": rapid, "score": score}[args.step](args.root, references)
