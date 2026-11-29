"""
render_graph.py
Serotype-level 4D visualization of pneumococcal evolution.
"""
import colorsys
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.setrecursionlimit(10000)

# ---------------------------------------------------------------- config
folder       = Path(__file__).parent
MATRIX       = folder / "data/allele_matrix.tsv"
METADATA     = folder / "data/metadata.tsv"
TREEFILE     = folder / "data/core.treefile"
OUTPUT       = folder / "index.html"

# --- Set to True to use tree.file first, False to use allele.matrix first ---
PRIORITIZE_TREE = False

K_NEIGHBORS  = 3
JACCARD_MAX  = 0.70
EDGE_OPACITY = 0.28

METADATA_ID_KEYS = ("Public_name", "Sample_name", "ERR", "ERS")
GROUP_COLUMN     = "In_silico_serotype"
GPSC_COLUMN      = "GPSC"
TIME_COLUMN_KEYS = ("Year", "Month-Year", "Date")

METADATA_COLUMN_MAP = {
    "Continent": "continent", "Country": "country", "Region": "region",
    "City": "city", "Gender": "gender",
    "Age_years": "age_years", "Age_months": "age_months", "Age_days": "age_days",
    "Less_than_5_years_old": "under_5",
    "Clinical_manifestation": "clinical", "Source": "source",
    "Manifestation": "manifestation", "HIV_status": "hiv",
    "Underlying_conditions": "underlying",
    "Vaccine_period": "vaccine_period", "PCV_type": "pcv_type", "Study_name": "study_name",
    "Phenotypic_serotype": "phenotypic_serotype",
    "In_silico_ST": "mlst", "GPSC": "gpsc",
}

VT_SEROTYPES = {
    "1","3","4","5","6A","6B","7F","9V","14","18C","19A","19F","23F",
}

SEROTYPE_ALIASES = {
        "15B": "15B/15C",
        "15C": "15B/15C",
        "7B/7C":   "7B",
        "18B/18C": "18B",
        "19A(19A-I)":           "19A",
        "19A(19A-I/19A-II)":    "19A",
        "19A(19A-II)":          "19A",
        "19F(19F-II)":          "19F",
        "19F(19F-III)":         "19F",
        "19F(19F-IV)":          "19F",
        "6A(6A-I)":             "6A",
        "6A(6A-II)":            "6A",
        "6A(6A-V)":             "6A",
        "6E(6A)":               "6A",
        "possible 06AI but wciP gene might not be complete": "6A",
        "6B(6B-I)":             "6B",
        "6E(6B)": "6B",
        "NCC1_PSPK_NON_ENCAPSULATED":       "NT",
        "NCC2_ALIC_ALID_NON_ENCAPSULATED":  "NT",
        "UNTYPABLE":                        "NT",
        "NCC2_aliC_aliD_non_encapsulated":  "NT",
        "11A/11B/11C/11D/11E/11F/11F_LIKE": "11F",
        "11A(11F_LIKE)": "11F",
        "24B/24C/24F": "Serogroup 24",
        "SEROGROUP24": "Serogroup 24",
        "serogroup 24": "Serogroup 24",
        "33F(33F-1A)":  "33F",
        "33F(33F-1B)": "33F",
        "33A/33E/33F": "33A",
        "23B(23B1)": "23B",
        "18B/18C/18F": "18B",
}

_ABSENT_TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", ".", "#n/a"}
_INVALID_ID = {"_", "na", "n/a", "nan", "null", "none", "-", ".", "", "#n/a",
               "unk", "unknown", "not_assigned", "not assigned"}

# ---------------------------------------------------------------- matrix
def short_gene_name(header):
    parts = [p.strip() for p in header.split("|") if p.strip()]
    return parts[0] if parts else header.strip()

def _cell_to_int(v):
    s = v.strip()
    if not s or s.lower() in _ABSENT_TOKENS:
        return 0
    try:
        return int(float(s))
    except ValueError:
        m = re.match(r"-?\d+", s)
        return int(m.group()) if m else 0

def read_matrix(path):
    with path.open(encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        genes = [short_gene_name(h) for h in header[1:]]
        n_genes = len(genes)
        samples, rows = [], []
        na = 0
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            sample = parts[0].strip()
            if not sample:
                continue
            cells = parts[1:1 + n_genes]
            if len(cells) < n_genes:
                cells += [""] * (n_genes - len(cells))
            row = []
            for c in cells:
                s = c.strip()
                if s and s.lower() in _ABSENT_TOKENS:
                    na += 1
                row.append(_cell_to_int(s))
            samples.append(sample)
            rows.append(row)
    if not samples:
        raise SystemExit(f"No samples in {path}")
    msg = f"matrix           : {len(samples)} samples x {n_genes} genes"
    if na:
        msg += f" ({na} NA/empty -> absent)"
    print(msg)
    return samples, genes, np.asarray(rows, dtype=np.float32)

# ---------------------------------------------------------------- metadata
def parse_year(value):
    v = str(value).strip()
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        pass
    m = re.match(r"^(\d{4})[-/](\d{1,2})", v)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            return y + (mo - 0.5) / 12.0
    m = re.match(r"^(\d{4})", v)
    return float(m.group(1)) if m else None

def read_metadata(path):
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        header = [h.strip() for h in f.readline().rstrip("\n").split("\t")]
        idx = {h: i for i, h in enumerate(header)}
        by_public, by_sample, by_err, by_ers = {}, {}, {}, {}
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < len(header):
                parts += [""] * (len(header) - len(parts))
            row = {h: parts[i] for h, i in idx.items()}
            year = None
            for key in TIME_COLUMN_KEYS:
                if key in idx:
                    y = parse_year(row[key])
                    if y is not None:
                        year = y
                        break
            row["_year"]  = year
            row["_group"] = row.get(GROUP_COLUMN, "").strip()
            row["_gpsc"]  = row.get(GPSC_COLUMN, "").strip()
            row["_err"]    = row.get("ERR", "").strip()
            row["_ers"]    = row.get("ERS", "").strip()
            row["_public"] = row.get("Public_name", "").strip()
            row["_sample"] = row.get("Sample_name", "").strip()
            row["_meta"] = {}
            for src, dst in METADATA_COLUMN_MAP.items():
                v = row.get(src, "").strip()
                if v:
                    row["_meta"][dst] = v
            
            if row["_public"]: by_public.setdefault(row["_public"], row)
            if row["_sample"]: by_sample.setdefault(row["_sample"], row)
            if row["_err"]:    by_err.setdefault(row["_err"], row)
            if row["_ers"]:    by_ers.setdefault(row["_ers"], row)
    return {"by_public_name": by_public, "by_sample_name": by_sample,
            "by_err": by_err, "by_ers": by_ers}

def resolve_row(sample, meta):
    if meta is None:
        return None
    for col in ("by_public_name", "by_sample_name", "by_err", "by_ers"):
        row = meta[col].get(sample)
        if row:
            return row
    return None

def infer_years(samples):
    out, guessed = [], False
    for i, s in enumerate(samples):
        digits = "".join(c for c in s if c.isdigit())[:2]
        if len(digits) == 2 and int(digits) <= 30:
            out.append(2000.0 + int(digits))
            guessed = True
        else:
            out.append(float(i))
    return np.asarray(out, dtype=float), guessed

# ---------------------------------------------------------------- serotype
def canonicalize_serotype(s):
    if not s or not s.strip():
        return None
    t = re.sub(r"\s*\([^)]*\)", "", s.strip().upper())
    t = re.sub(r"\s+", "", t)
    if not t or t.lower() in _INVALID_ID:
        return None
    return SEROTYPE_ALIASES.get(t, t)

def serotype_color(ser):
    if ser is None:
        return "#666a72"
    return "#a78bfa" if ser in VT_SEROTYPES else "#f0a870"

# ---------------------------------------------------------------- Newick
_NEWICK_STRIP = re.compile(r"\[[^\]]*\]|\{[^}]*\}")

def parse_newick(text):
    text = _NEWICK_STRIP.sub("", text).strip()
    n = len(text); i = 0
    def skip_ws():
        nonlocal i
        while i < n and text[i] in " \t\n\r":
            i += 1
    def parse_node():
        nonlocal i
        skip_ws()
        node = {"name": None, "length": None, "children": []}
        if i < n and text[i] == "(":
            i += 1
            while True:
                node["children"].append(parse_node())
                skip_ws()
                if i < n and text[i] == ",":
                    i += 1; continue
                if i < n and text[i] == ")":
                    i += 1; break
                raise ValueError(f"Newick: unexpected at {i}")
            skip_ws()
        start = i
        if i < n and text[i] in "'\"":
            q = text[i]; i += 1
            s = i
            while i < n and text[i] != q:
                i += 1
            node["name"] = text[s:i]
            if i < n: i += 1
        else:
            while i < n and text[i] not in ":,();":
                i += 1
            if i > start:
                node["name"] = text[start:i].strip()
        skip_ws()
        if i < n and text[i] == ":":
            i += 1
            s = i
            while i < n and text[i] not in ",();":
                i += 1
            try:
                node["length"] = float(text[s:i])
            except ValueError:
                node["length"] = None
        return node
    return parse_node()

def patristic_distances(root):
    info, leaves = {}, []
    def walk(node, parent, level, depth):
        info[id(node)] = (parent, level, depth)
        if not node["children"]:
            if node["name"] is not None:
                leaves.append(node)
        else:
            for c in node["children"]:
                walk(c, node, level + 1, depth + (c["length"] or 0.0))
    walk(root, None, 0, 0.0)
    def lca_depth(a, b):
        _, la, _ = info[id(a)]
        _, lb, _ = info[id(b)]
        while la > lb: a = info[id(a)][0]; la -= 1
        while lb > la: b = info[id(b)][0]; lb -= 1
        while a is not b:
            a = info[id(a)][0]
            b = info[id(b)][0]
        return info[id(a)][2]
    L = len(leaves)
    depths = np.array([info[id(l)][2] for l in leaves])
    D = np.zeros((L, L))
    for i in range(L):
        for j in range(i + 1, L):
            d = depths[i] + depths[j] - 2.0 * lca_depth(leaves[i], leaves[j])
            D[i, j] = D[j, i] = d
    return [l["name"] for l in leaves], D

# ---------------------------------------------------------------- embeddings

def compute_smacof_js_style(D, n_components=3, max_iter=300, tol=1e-6, seed=42):
    n = D.shape[0]
    if n == 0:
        return np.zeros((0, 3))
    if n == 1:
        return np.zeros((1, 3))
    
    k = min(n_components, n - 1)

    # Exact replication of the LCG (Linear Congruential Generator) from JS
    class LCG:
        def __init__(self, s):
            self.s = s & 0xFFFFFFFF
        def rand(self):
            self.s = (self.s * 1664525 + 1013904223) & 0xFFFFFFFF
            return self.s / 4294967296.0

    lcg = LCG(seed)
    coords = np.array([[lcg.rand() * 2 - 1 for _ in range(k)] for _ in range(n)])

    for iteration in range(max_iter):
        # 1. Compute current embedding distances
        dist = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d = np.sqrt(np.sum((coords[i] - coords[j])**2))
                dist[i, j] = dist[j, i] = d

        # 2. Guttman transform
        nxt = np.zeros((n, k))
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                dij = max(dist[i, j], 1e-10)
                ratio = D[i, j] / dij
                nxt[i] += coords[j] + ratio * (coords[i] - coords[j])
            nxt[i] /= n

        # 3. Check convergence
        move = np.max(np.sqrt(np.sum((nxt - coords)**2, axis=1)))
        coords = nxt.copy()
        if move < tol:
            break

    # 4. Normalize to [-3, 3] like the JS version
    m = np.max(np.abs(coords))
    if m > 0:
        coords = (coords / m) * 3.0

    # 5. Pad to n_components
    if k < n_components:
        coords = np.pad(coords, ((0, 0), (0, n_components - k)), mode='constant')

    return coords


def mds3(D):
    n = D.shape[0]
    if n == 0: return np.zeros((0, 3))
    if n == 1: return np.zeros((1, 3))

    # If n > 1000, use the highly optimized C-backed sklearn implementation
    if n > 1000:
        print(f"  MDS: {n} nodes -> using sklearn (fast, n_init=10)")
        from sklearn.manifold import MDS
        mds = MDS(n_components=3, dissimilarity="precomputed",
                  metric=True, random_state=42, n_init=10, max_iter=300)
        coords = mds.fit_transform(D)
        
        # Apply the exact same [-3, 3] normalization as JS
        m = np.abs(coords).max()
        if m > 0:
            coords = coords / m * 3.0
            
        # Ensure exactly 3 columns
        if coords.shape[1] < 3:
            coords = np.hstack([coords, np.zeros((n, 3 - coords.shape[1]))])
            
        return coords

    # If n <= 1000, use the exact JS-replica SMACOF for perfect visual parity
    else:
        print(f"  MDS: {n} nodes -> using embedded SMACOF")
        return compute_smacof_js_style(D, n_components=3)

def jaccard_distance(P):
    inter = P @ P.T
    union = P.sum(axis=1)[:, None] + P.sum(axis=1)[None, :] - inter
    D = 1.0 - inter / np.maximum(union, 1.0)
    np.fill_diagonal(D, 0.0)
    return D

# ---------------------------------------------------------------- serotype aggregation
def aggregate_to_serotypes(kept, sample_rows, D):
    sers_per_kept = [canonicalize_serotype(
        sample_rows[old_i]["_group"] if sample_rows[old_i] else ""
    ) for old_i in kept]

    uniq_ser = sorted({s for s in sers_per_kept if s})
    K = len(uniq_ser)
    groups = {s: [] for s in uniq_ser}
    for i, s in enumerate(sers_per_kept):
        if s:
            groups[s].append(i)

    D_ser = np.zeros((K, K))
    for a in range(K):
        ia = np.array(groups[uniq_ser[a]])
        for b in range(a, K):
            ib = np.array(groups[uniq_ser[b]])
            sub = D[np.ix_(ia, ib)]
            D_ser[a, b] = sub.mean()
            D_ser[b, a] = D_ser[a, b]
    np.fill_diagonal(D_ser, 0.0)

    return uniq_ser, groups, sers_per_kept, D_ser

def gpsc_edges(kept, sample_rows, sers_per_kept):
    gpsc_to_sers = defaultdict(set)
    for i, s in enumerate(sers_per_kept):
        if not s:
            continue
        row = sample_rows[kept[i]]
        gpsc = (row["_gpsc"] if row else "").strip()
        if gpsc and gpsc.lower() not in _INVALID_ID:
            gpsc_to_sers[gpsc].add(s)
    pair_gpscs = defaultdict(set)
    for gpsc, sers in gpsc_to_sers.items():
        if len(sers) < 2:
            continue
        sl = sorted(sers)
        for i in range(len(sl)):
            for j in range(i + 1, len(sl)):
                pair_gpscs[(sl[i], sl[j])].add(gpsc)
    return pair_gpscs

# ---------------------------------------------------------------- main
def main():
    samples, genes, raw = read_matrix(MATRIX)
    P = (raw > 0).astype(np.float32)
    N = len(samples)

    meta = read_metadata(METADATA)
    sample_rows = [resolve_row(s, meta) for s in samples]
    n_meta = sum(1 for r in sample_rows if r is not None)
    if meta is not None:
        print(f"metadata         : {n_meta}/{N} samples matched")

    years = np.full(N, np.nan, dtype=float)
    for i, row in enumerate(sample_rows):
        if row is not None and row["_year"] is not None:
            years[i] = row["_year"]
    if np.isnan(years).all():
        years, _ = infer_years(samples)
    else:
        n_miss = int(np.isnan(years).sum())
        if n_miss:
            med = float(np.median(years[~np.isnan(years)]))
            years[np.isnan(years)] = med
            print(f"  warning: {n_miss} samples lacked a year, filled with {med:.2f}")

    # --- distance path ---
    D_isolate, kept, mode = None, list(range(N)), "Serotype-MDS(Jaccard)"

    if PRIORITIZE_TREE:
      if TREEFILE.exists():
          try:
              leaf_names, D_leaf = patristic_distances(parse_newick(TREEFILE.read_text(encoding="utf-8")))
              leaf_set, leaf_lower = set(leaf_names), {l.lower(): l for l in leaf_names}

              def find_leaf(row, sn):
                  cands = []
                  if row is not None:
                      for k in ("_err", "_ers", "_public", "_sample"):
                          v = row.get(k)
                          if v:
                              cands.append(v)
                  cands.append(sn)
                  for c in cands:
                      if c in leaf_set:
                          return c
                      if c.lower() in leaf_lower:
                          return leaf_lower[c.lower()]
                  return None

              matches = {}
              for i, s in enumerate(samples):
                  lf = find_leaf(sample_rows[i], s)
                  if lf:
                      matches[s] = lf
              if not matches:
                  raise ValueError("no matrix samples matched a tree leaf")

              leaf_index = {n: j for j, n in enumerate(leaf_names)}
              kept = [i for i, s in enumerate(samples) if s in matches]
              leaf_ids = [leaf_index[matches[samples[i]]] for i in kept]
              D_isolate = D_leaf[np.ix_(leaf_ids, leaf_ids)].copy()
              np.fill_diagonal(D_isolate, 0.0)
              mode = f"Serotype-MDS(patristic)  [{len(kept)}/{N} in tree]"
          except Exception as e:
              print(f"  treefile unusable ({e}); falling back to allele matrix")
              D_isolate = None
      else:
        print("  treefile not found; using allele matrix")

      # Fallback to matrix if tree was missing or failed
      if D_isolate is None:
          D_isolate = jaccard_distance(P)
          kept = list(range(N))
          mode = "Serotype-MDS(Jaccard)"

    else:
      # PRIORITIZE_TREE is False: use the matrix directly
      print("  prioritising allele matrix over tree")
      D_isolate = jaccard_distance(P)
      kept = list(range(N))
      mode = "Serotype-MDS(Jaccard) [Prioritized]"

    # --- serotype aggregation ---
    uniq_ser, ser_groups, sers_per_kept, D_ser = aggregate_to_serotypes(
        kept, sample_rows, D_isolate
    )
    n_sero = len(uniq_ser)
    print(f"serotypes        : {n_sero} distinct (after canonicalization)")

    if n_sero == 0:
        raise SystemExit("No samples have a valid serotype.")

    coords_ser = mds3(D_ser)

    # --- edges from GPSC sharing ---
    edge_weights = gpsc_edges(kept, sample_rows, sers_per_kept)
    s_id_rev = {s: i for i, s in enumerate(uniq_ser)}

    # Only keep GPSCs that appear on >3 edges (hub GPsCs)
    MIN_GPSC_EDGES = 2  # strict "> 3"
    # Count how many edges each GPSC participates in
    gpsc_degree = defaultdict(int)
    for gpscs in edge_weights.values():
        for g in gpscs:
            gpsc_degree[g] += 1

    links = [{
        "s": s_id_rev[a],
        "t": s_id_rev[b],
        "gpscs": sorted(gpscs),             # all, for tooltip/analytics
        "labelled_gpscs": sorted(           # only hub GPsCs, for display
            g for g in gpscs if gpsc_degree[g] > MIN_GPSC_EDGES
        ),
    }
    for (a, b), gpscs in edge_weights.items()
    if a in s_id_rev and b in s_id_rev]

    n_labelled = sum(1 for l in links if l["labelled_gpscs"])
    n_hubs = sum(1 for d in gpsc_degree.values() if d > MIN_GPSC_EDGES)
    print(f"GPSC edges       : {len(links)}  ({n_labelled} edges labelled)")
    print(f"hub GPsCs        : {n_hubs}  (appearing on >{MIN_GPSC_EDGES} edges)")

    # --- per-serotype year lists ---
    ser_years = defaultdict(list)
    for i, s in enumerate(sers_per_kept):
        if not s:
            continue
        yr = years[kept[i]]
        if not np.isnan(yr):
            ser_years[s].append(float(yr))
    for s in ser_years:
        ser_years[s].sort()

    nodes = []
    for i, s in enumerate(uniq_ser):
        ylist = ser_years[s]
        nodes.append({
            "id": s,
            "x":  round(float(coords_ser[i, 0]), 4),
            "y":  round(float(coords_ser[i, 1]), 4),
            "z":  round(float(coords_ser[i, 2]), 4),
            "years": [round(y, 3) for y in ylist],
            "total": len(ylist),
            "color": serotype_color(s),
        })

    t_min = float(min(years[i] for i in kept if not np.isnan(years[i])))
    t_max = float(max(years[i] for i in kept if not np.isnan(years[i])))

    # ── emit per-isolate records that carry their own IDs + metadata ──
    isolates = []
    for i, s in enumerate(sers_per_kept):
        if not s:
            continue
        orig = kept[i]
        row  = sample_rows[orig]
        yr   = years[orig]
        iso = {
            "serotype": s,
            "year": None if np.isnan(yr) else float(yr),
            "sample": samples[orig],
        }
        if row is not None:
            if row.get("_public"): iso["public_name"] = row["_public"]
            if row.get("_sample"): iso["sample_name"] = row["_sample"]
            if row.get("_err"):    iso["err"]         = row["_err"]
            if row.get("_ers"):    iso["ers"]         = row["_ers"]
            iso.update(row.get("_meta", {}))
        isolates.append(iso)

    print(f"isolates emitted : {len(isolates)}  (with IDs: "
        f"{sum(1 for i in isolates if any(i.get(k) for k in ('public_name','sample_name','err','ers')))}"
        f"  with country: {sum(1 for i in isolates if i.get('country'))}"
        f"  with age: {sum(1 for i in isolates if i.get('age_years') or i.get('age_months') or i.get('age_days'))})")

    payload = {
        "tMin": t_min, "tMax": t_max,
        "nodes": nodes, "links": links,
        "isolates": isolates,                # ← the missing piece
        "mode": mode,
        "legend": [
            {"label": "Vaccine Type (PCV13)", "color": "#a78bfa"},
            {"label": "Non-Vaccine Type",     "color": "#f0a870"},
        ],
    }

    assert "/*__DATA__*/" in HTML_TEMPLATE, \
        "HTML_TEMPLATE is missing /*__DATA__*/ — payload would be discarded silently"
    html = HTML_TEMPLATE.replace(
        "/*__DATA__*/",
        json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("</", "<\\/")
    )
    assert html != HTML_TEMPLATE, "Placeholder present but nothing was replaced"
    assert '"isolates":' in html, "Payload has no 'isolates' key — the isolates patch did not run"
    OUTPUT.write_text(html, encoding="utf-8")

    print(f"mode             : {mode}")
    print(f"genomes shown    : {len(kept)} / {N}")
    print(f"nodes            : {n_sero}")
    print(f"edges            : {len(links)}")
    print(f"time range       : {t_min:.2f} .. {t_max:.2f}")
    print(f"written          : {OUTPUT}")


HTML_TEMPLATE = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no, viewport-fit=cover">
<meta name="theme-color" content="#0b0f14">
<title>Serotype-level pneumococcal graph network - 4D</title>
<style>
  html, body { margin: 0; height: 100%; overflow: hidden; background: #0b0f14;
               font-family: system-ui, sans-serif; color: #cfd8e3;
               -webkit-tap-highlight-color: transparent; }
  canvas { display: block; touch-action: none; }

  #title { position: fixed; top: 12px; left: 50%; transform: translateX(-50%); z-index: 10;
    font-size: 20px; font-weight: 700; color: #e6edf3;
    text-shadow: 0 0 6px #000, 0 0 6px #000, 0 0 6px #000;
    text-align: center; pointer-events: none; white-space: nowrap; letter-spacing: .02em; }
  #label-layer { position: fixed; inset: 0; pointer-events: none; z-index: 5; }
  .node-label { position: absolute; left: 14px; top: 50%; transform: translateY(-50%);
    font-size: 11px; font-weight: 600; color: #e6edf3;
    text-shadow: 0 0 3px #000, 0 0 3px #000, 0 0 3px #000;
    white-space: nowrap; user-select: none; }
  .edge-label { font-size: 10px; color: #9cb3cc; background: rgba(11,15,20,.82);
    border: 1px solid rgba(139,164,189,.28); border-radius: 3px; padding: 1px 5px;
    white-space: nowrap; pointer-events: none; }
  /* Make color pickers circular */
  .legend-color-picker {
    -webkit-appearance: none;
    -moz-appearance: none;
    appearance: none;
    border: none;
    padding: 0;
    background: transparent;
    cursor: pointer;
    border-radius: 50%;
  }
  .legend-color-picker::-webkit-color-swatch-wrapper {
    padding: 0;
  }
  .legend-color-picker::-webkit-color-swatch {
    border: none;
    border-radius: 50%;
  }
  .legend-color-picker::-moz-color-swatch {
    border: none;
    border-radius: 50%;
  }

  /* ---------- UI BAR ---------- */
  #ui { position: fixed; left: 12px; bottom: 12px; right: 12px; z-index: 10;
    display: flex; gap: 12px; align-items: center; flex-wrap: wrap;
    background: rgba(15,21,28,.9); border: 1px solid #24303d;
    padding: 10px 14px; border-radius: 10px; font-size: 13px; }

  #main-controls { display: flex; gap: 12px; align-items: center; flex: 1 1 100%; }
  #advanced-controls { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; flex: 1 1 100%; }

  #ui input[type=range] { accent-color: #4fc3f7; }
  #time { flex: 1 1 300px; min-width: 200px; }
  #size, #speed { width: 100px; }
  #search { background: #1a222c; border: 1px solid #2f3f4f; color: #cfd8e3;
    padding: 4px 8px; border-radius: 6px; font-size: 12px; width: 140px; }
  button, .file-btn { background: #1f6feb; color: #fff; border: 0; padding: 6px 12px;
    border-radius: 6px; cursor: pointer; font-size: 13px; display: inline-block; white-space: nowrap; }
  button:hover, .file-btn:hover { background: #388bfd; }
  .file-btn input[type=file] { display: none; }
  #filter-btn.active, #rotate-btn.active { background: #2ea043; }
  #filter-btn.active:hover, #rotate-btn.active:hover { background: #3fb950; }
  #menu-toggle { display: none; }
  #tip { position: fixed; pointer-events: none; z-index: 20; display: none;
    background: rgba(15,21,28,.96); border: 1px solid #2f3f4f;
    padding: 6px 10px; border-radius: 6px; font-size: 12px; white-space: pre; }
  .sep { width: 1px; height: 22px; background: #24303d; }

  #mode { opacity: .7; font-size: 11px; }
  #ui label { display: flex; align-items: center; gap: 4px; }

  #panels { position: fixed; inset: 0; pointer-events: none; z-index: 9; }
  #legend, #size-legend { pointer-events: auto; }
  #legend { position: absolute; top: 64px; left: 12px; max-height: 70vh; overflow-y: auto;
    background: rgba(15,21,28,.9); border: 1px solid #24303d; padding: 10px 12px;
    border-radius: 10px; font-size: 12px; min-width: 200px; }
  #legend h3 { margin: 0 0 6px 0; font-size: 11px; font-weight: 600;
    text-transform: uppercase; letter-spacing: .06em; opacity: .7; }
  #legend .row { display: flex; align-items: center; gap: 8px; padding: 2px 0; }
  #legend .sw { width: 11px; height: 11px; border-radius: 50%; flex-shrink: 0; }
  #legend .count { margin-left: auto; font-size: 10px; opacity: .6; font-variant-numeric: tabular-nums; }
  #legend .filter-status { margin-top: 8px; padding-top: 8px; border-top: 1px solid #24303d;
    font-size: 11px; opacity: .85; line-height: 1.4; }
  #legend .filter-status .active { color: #2ea043; font-weight: 600; }
  #legend .filter-status .muted { opacity: .55; }

  #size-legend { position: absolute; top: 64px; right: 12px; max-height: 60vh; overflow-y: auto;
    background: rgba(15,21,28,.9); border: 1px solid #24303d; padding: 10px 14px;
    border-radius: 10px; font-size: 12px; }
  #size-legend h3 { margin: 0 0 8px 0; font-size: 11px; font-weight: 600;
    text-transform: uppercase; letter-spacing: .06em; opacity: .7; }
  #size-legend .row { display: flex; align-items: center; gap: 10px; padding: 3px 0; }
  #size-legend .dot { background: #a78bfa; border-radius: 50%; flex-shrink: 0;
    width: 6px; height: 6px; box-shadow: 0 0 3px rgba(167,139,250,.35);
    transition: width .12s ease, height .12s ease; }

  #filter-panel { position: fixed; top: 64px; left: 228px; z-index: 9;
    background: rgba(15,21,28,.95); border: 1px solid #24303d;
    padding: 12px 14px; border-radius: 10px; font-size: 12px;
    max-height: 78vh; overflow-y: auto; min-width: 250px; max-width: 340px;
    pointer-events: auto; display: none; }
  #filter-panel.open { display: block; }
  #filter-panel h3 { margin: 0 0 8px 0; font-size: 11px; font-weight: 600;
    text-transform: uppercase; letter-spacing: .06em; opacity: .7; }
  #filter-panel .cat { margin-bottom: 10px; border-bottom: 1px solid #1d2733; padding-bottom: 8px; }
  #filter-panel .cat:last-of-type { border-bottom: 0; }
  #filter-panel .cat-title { font-size: 10px; text-transform: uppercase;
    letter-spacing: .05em; opacity: .65; margin-bottom: 4px;
    display: flex; justify-content: space-between; align-items: center; cursor: pointer; user-select: none; }
  #filter-panel .cat-title .cnt { opacity: .55; font-variant-numeric: tabular-nums; }
  #filter-panel .cat-body { max-height: 180px; overflow-y: auto; }
  #filter-panel .cat.collapsed .cat-body { display: none; }
  #filter-panel label { display: flex; align-items: center; gap: 6px;
    padding: 1px 0; font-size: 11px; cursor: pointer; user-select: none; }
  #filter-panel input[type=checkbox] { accent-color: #4fc3f7; }
  #filter-panel input[type=number] { width: 60px; background: #1a222c;
    border: 1px solid #2f3f4f; color: #cfd8e3; padding: 2px 4px;
    border-radius: 4px; font-size: 11px; }
  #filter-panel .age-row { display: flex; align-items: center; gap: 6px; padding: 2px 0; }
  #filter-panel .note { font-size: 10px; color: #f0a870; opacity: .85;
    margin-top: 4px; line-height: 1.4; }
  #filter-panel .status-msg { font-size: 11px; color: #2ea043; margin-top: 8px;
    padding-top: 8px; border-top: 1px solid #24303d; line-height: 1.4; }
  #filter-panel .meta-status { font-size: 10px; color: #9cb3cc; margin-top: 8px;
    padding-top: 8px; border-top: 1px solid #1d2733; line-height: 1.5; word-break: break-word; }
  #filter-panel .meta-status.ok   { color: #2ea043; }
  #filter-panel .meta-status.warn { color: #f0a870; }
  #filter-panel .meta-status.err  { color: #f85149; }
  #filter-panel button { font-size: 11px; padding: 4px 10px; margin-top: 4px; }

  #scalebar { position: fixed; right: 16px; bottom: 90px; z-index: 9;
    display: flex; flex-direction: column; align-items: center; gap: 5px;
    pointer-events: none; user-select: none;
    background: rgba(15,21,28,.78); border: 1px solid rgba(36,48,61,.9);
    border-radius: 8px; padding: 7px 12px 6px; color: #cfd8e3;
    font-size: 11px; line-height: 1; 
    transition: bottom 0.18s ease, opacity 0.18s ease; }
  #scale-bar-line { position: relative; width: 120px; height: 2px;
    background: #cfd8e3; box-shadow: 0 0 4px #000, 0 0 4px #000; transition: width .08s linear; }
  #scale-bar-line::before, #scale-bar-line::after {
    content: ''; position: absolute; top: -4px; width: 2px; height: 10px;
    background: #cfd8e3; box-shadow: 0 0 3px #000; }
  #scale-bar-line::before { left: 0; }
  #scale-bar-line::after  { right: 0; }
  #scale-bar-label { font-variant-numeric: tabular-nums; letter-spacing: .02em;
    opacity: .92; white-space: nowrap; }

  #legend-toggle { display: none; }
  #hint { position: fixed; left: 50%; transform: translateX(-50%); top: 96px; z-index: 8;
    pointer-events: none; opacity: 0; transition: opacity .6s;
    background: rgba(15,21,28,.88); border: 1px solid #24303d;
    border-radius: 8px; padding: 5px 11px; font-size: 11px; color: #9cb3cc;
    text-align: center; max-width: 84vw; white-space: pre-line; line-height: 1.5; }
  #hint.show { opacity: 1; }
  #hint.error { color: #f85149; border-color: #6e2a2a; }

  /* ---------- Mobile Layout ---------- */
  @media (max-width: 760px) {
    #title { top: max(8px, env(safe-area-inset-top)); left: 10px; right: 10px;
             transform: none; font-size: 13px; line-height: 1.3; white-space: normal; }
    #ui { left: 6px; right: 6px; bottom: calc(6px + env(safe-area-inset-bottom));
          padding: 8px 10px; gap: 8px 10px; font-size: 12px; border-radius: 12px;
          flex-direction: column; align-items: stretch; }
    #main-controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; width: 100%; }
    #main-controls input[type=range] { flex: 1 1 100%; order: 3; margin-top: 4px; }
    #main-controls #tlabel { order: 4; margin: 0 auto; font-size: clamp(10px, 3vw, 12px); }
    #main-controls button {
      flex: 1 1 22%; /* Each takes ~25% of the width */
      font-size: clamp(11px, 3.6vw, 15px); /* Text scales with screen width */
      padding: clamp(8px, 2.5vw, 12px) 2px;
      min-height: clamp(36px, 10vw, 48px); /* Keeps touch targets large */
      display: flex;
      justify-content: center;
      align-items: center;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }

    /* === ADVANCED CONTROLS DROPDOWN === */
    #advanced-controls { display: none; flex-direction: row; flex-wrap: wrap; align-items: center; 
                         gap: 8px; border-top: 1px solid #24303d; padding-top: 10px; margin-top: 4px;
                         max-height: 45vh; overflow-y: auto; }
    #ui.advanced-open #advanced-controls { display: flex; }
    #advanced-controls .sep { display: none; }
    /* Make text inputs and slider labels full width */
    #advanced-controls > label:not(.file-btn),
    #advanced-controls > input[type="text"] {
      flex: 1 1 96%;
      justify-content: left;
    }
    #advanced-controls input[type="range"] {
      flex: 1;
      margin-left: 10px;
    }

    /* 1. Filter takes up the full width */
    #filter-btn {
      flex: 1 1 100%;
      order: 1;
      margin-bottom: 2px;
    }
    /* 2. Tree, Matrix, Meta take ~30% each and sit inline */
    #advanced-controls .file-btn {
      flex: 1 1 30%;
      order: 2;
      display: flex;
      justify-content: center;
      align-items: center;
      text-align: center;
      padding: 10px 2px;
      font-size: 12px;
    }
    /* =================================== */
    
    #ui .sep { display: none; }
    #ui button, .file-btn { padding: 9px 12px; font-size: 13px; min-height: 40px; }
    #ui label { font-size: 11px; }
    /* #time  { flex: 1 1 130px; min-width: 0; height: 30px; } */
    #size, #speed { width: 94%; height: 28px; }
    #search { width: 94%; min-height: 34px; font-size: 12px; }
    /* #tlabel { font-size: 11px; min-width: 60px; } */
    #mode { display: none; }

    #menu-toggle { display: inline-block; }
    #rotate-btn { display: inline-block; }
    #legend-toggle { display: inline-block; }

    #panels { display: none; }
    #panels.open { display: flex; flex-direction: column; gap: 8px;
      inset: auto; top: 74px; left: 8px; right: auto; bottom: auto; }
    #panels #legend, #panels #size-legend { position: static; font-size: 11px;
      padding: 8px 10px; max-height: 40vh; overflow-y: auto; min-width: 0; }
    #filter-panel { top: 74px; left: 8px; right: 8px; max-width: none; max-height: 65vh; }
    .node-label { font-size: 9px; text-shadow: 0 0 2px #000, 0 0 2px #000; }
    .edge-label { font-size: 9px; padding: 0 4px; }
    #hint { top: 66px; font-size: 10px; }
    #scalebar { right: 8px; bottom: 150px; padding: 6px 10px 5px; font-size: 10px; transition: bottom 0.18s ease, opacity 0.18s ease; }
  }
  @media (max-width: 380px) {
    #title { font-size: 12px; } /* #ui { gap: 6px 8px; } #size, #speed { width: 64px; } */
  }
  @media (prefers-reduced-motion: reduce) {
  #scalebar { transition: none; }
  }
</style>
</head>
<body>
<div id="title">Serotype Distribution of Invasive Pneumococcal Disease in The Gambia</div>
<div id="label-layer"></div>

<div id="panels">
  <div id="legend">
    <div id="legend-head">
      <h3>Colour nodes by</h3>
      <select id="colour-by">
        <option value="serotype">Serotype</option>
        <option value="vaccine">Vaccine / NVT</option>
        <option value="gpsc">GPSC</option>
        <option value="mlst">MLST</option>
        <option value="region">Region</option>
        <option value="study_name">Study</option>
      </select>
    </div>
    <div id="legend-rows"></div>
  </div>
  <div id="size-legend"></div>
</div>

<div id="filter-panel">
  <h3>Filter isolates</h3>
  <div id="filter-categories"></div>
  <div class="cat" id="filter-age-cat">
    <div class="cat-title">Age (years)</div>
    <div class="cat-body" id="filter-age-body"></div>
  </div>
  <button id="filter-reset">Reset filter</button>
  <div class="status-msg" id="filter-status-msg"></div>
  <div class="meta-status" id="metadata-status-msg"></div>
</div>

<div id="scalebar">
  <div id="scale-bar-line"></div>
  <div id="scale-bar-label">—</div>
</div>

<div id="hint"></div>

<div id="ui">
  <div id="main-controls">
    <button id="play">&#9654; Play</button>
    <input id="time" type="range" step="0.01">
    <span id="tlabel"></span>
    <button id="rotate-btn" title="Auto-rotate 360°">&#8635; Rotate</button>
    <button id="legend-toggle">&#9432; Info</button>
    <button id="menu-toggle" title="More options">&#9776; Menu</button>
  </div>

  <div id="advanced-controls">
    <label>size <input id="size" type="range" min="0.4" max="2.5" step="0.05" value="1"></label>
    <div class="sep"></div>
    <label>speed <input id="speed" type="range" min="0.1" max="5" step="0.1" value="1"></label>
    <div class="sep"></div>
    <label><input id="gpsc-toggle" type="checkbox"> GPSC labels</label>
    <label><input id="mds-toggle" type="checkbox" checked> SMACOF</label>
    <div class="sep"></div>
    <label title="Toggle between cumulative isolate count (n) and rolling-window frequency">
      <input id="freq-toggle" type="checkbox"> Frequency mode
    </label>
    <label id="window-label" style="display:none">
      window <input id="window" type="range" min="1" max="10" step="1" value="5">
      <span id="window-val">5y</span>
    </label>
    <div class="sep"></div>
    <label>colours
      <select id="color-scheme" style="background:#1a222c;border:1px solid #2f3f4f;color:#cfd8e3;padding:3px 6px;border-radius:6px;font-size:12px;">
        <option value="vaccine">Vaccine / NVT</option>
        <option value="categorical">Categorical</option>
        <option value="metadata">Metadata field</option>
      </select>
      <select id="meta-field" style="display:none;background:#1a222c;border:1px solid #2f3f4f;color:#cfd8e3;padding:3px 6px;border-radius:6px;font-size:12px;">
      </select>
    </label>
    <label style="display:none" id="pie-label">
      <input id="pie-toggle" type="checkbox"> Pie charts
    </label>
    <div class="sep"></div>
    <input id="search" type="text" placeholder="Search serotype...">
    <div class="sep"></div>
    <button id="filter-btn">&#9776; Filter</button>
    <label class="file-btn" title="Load a tree: JSON, Newick, Nexus, or .treefile">
      &#128193; Tree
      <input type="file" id="load-file" accept=".json,.js,.txt,.geojson,.nwk,.newick,.treefile,.tree,.tre,.nexus,.nex">
    </label>
    <label class="file-btn" title="Load distance or allele matrix (TSV/CSV)">
      &#129514; Matrix
      <input type="file" id="load-matrix" accept=".tsv,.tab,.csv,.txt,.Rtab">
    </label>
    <label class="file-btn" title="Load metadata (TSV/CSV) — auto-links by Public_name / Sample_name / ERR / ERS">
      &#128203; Meta
      <input type="file" id="load-metadata" accept=".tsv,.tab,.csv,.txt">
    </label>
  </div>
</div>
<div id="tip"></div>

<script type="importmap">
{
  "imports": {
    "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
    "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"
  }
}
</script>

<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

/* ============================================================
   EMBEDDED DATA
   ============================================================ */
const EMBEDDED_DATA = /*__DATA__*/;

/* ============================================================
   CONSTANTS
   ============================================================ */
const VT_SEROTYPES = new Set([
  "1","3","4","5","6A","6B","7F","9V","14","18C","19A","19F","23F"
]);

const VACCINE_SCHEMES = {
  'pcv13': {
    label: 'PCV13 / Non-vaccine',
    categories: [
      { name: 'PCV13', color: '#a78bfa', types: ["1","3","4","5","6A","6B","7F","9V","14","18C","19A","19F","23F"] },
      { name: 'Non-vaccine', color: '#f0a870', types: ['*'] }
    ]
  },
  'pcv7': {
    label: 'PCV7 / Non-vaccine',
    categories: [
      { name: 'PCV7', color: '#a78bfa', types: ["4","6B","9V","14","18C","19F","23F"] },
      { name: 'Non-vaccine', color: '#f0a870', types: ['*'] }
    ]
  },
  'pcv10': {
    label: 'PCV10 / Non-vaccine',
    categories: [
      { name: 'PCV10', color: '#a78bfa', types: ["1","4","5","6B","7F","9V","14","18C","19F","23F"] },
      { name: 'Non-vaccine', color: '#f0a870', types: ['*'] }
    ]
  },
  'pcv15': {
    label: 'PCV15 / Non-vaccine',
    categories: [
      { name: 'PCV15', color: '#a78bfa', types: ["1","3","4","5","6A","6B","7F","9V","14","18C","19A","19F","22F","23F","33F"] },
      { name: 'Non-vaccine', color: '#f0a870', types: ['*'] }
    ]
  },
  'pcv13_vs_pcv10': {
    label: 'PCV13 / PCV10 / Non-vaccine',
    categories: [
      { name: 'PCV13 unique', color: '#a78bfa', types: ["3","6A","19A"] },
      { name: 'PCV10', color: '#34d399', types: ["1","4","5","6B","7F","9V","14","18C","19F","23F"] },
      { name: 'Non-vaccine', color: '#f0a870', types: ['*'] }
    ]
  },
  'pcv15_vs_pcv13': {
    label: 'PCV15 / PCV13 / Non-vaccine',
    categories: [
      { name: 'PCV15 extra', color: '#60a5fa', types: ["22F","33F"] },
      { name: 'PCV13', color: '#a78bfa', types: ["1","3","4","5","6A","6B","7F","9V","14","18C","19A","19F","23F"] },
      { name: 'Non-vaccine', color: '#f0a870', types: ['*'] }
    ]
  },
  'pcv20_hierarchy': {
    label: 'PCV20 / 15 / 13 / 10 / Non',
    categories: [
      { name: 'PCV20 extra', color: '#f43f5e', types: ["8","10A","11A","12F","15B"] },
      { name: 'PCV15 extra', color: '#60a5fa', types: ["22F","33F"] },
      { name: 'PCV13 unique', color: '#a78bfa', types: ["3","6A","19A"] },
      { name: 'PCV10', color: '#34d399', types: ["1","4","5","6B","7F","9V","14","18C","19F","23F"] },
      { name: 'Non-vaccine', color: '#f0a870', types: ['*'] }
    ]
  },
  'pcv20_expanded': {
    label: 'PCV20 / PCV13 / Non-vaccine',
    categories: [
      { name: 'PCV20 extra', color: '#34d399', types: ["8","10A","11A","12F","15B","22F","33F"] },
      { name: 'PCV13', color: '#a78bfa', types: ["1","3","4","5","6A","6B","7F","9V","14","18C","19A","19F","23F"] },
      { name: 'Non-vaccine', color: '#f0a870', types: ['*'] }
    ]
  },
  'pcv13_vs_pcv7': {
    label: 'PCV13 unique / PCV7 / Non-vaccine',
    categories: [
      { name: 'PCV13 unique', color: '#a78bfa', types: ["1","3","5","6A","7F","19A"] },
      { name: 'PCV7', color: '#34d399', types: ["4","6B","9V","14","18C","19F","23F"] },
      { name: 'Non-vaccine', color: '#f0a870', types: ['*'] }
    ]
  }
};

// Ensure the default is set to pcv13
let vaccineScheme = 'pcv13'; // Default active scheme

const SEROTYPE_ALIASES = {
  "15B": "15B/15C", "15C": "15B/15C",
  "7B/7C": "7B", "7C": "7B",
  "18B/18C": "18B", "18C": "18B",
  "19A(19A-I)": "19A", "19A(19A-I/19A-II)": "19A", "19A(19A-II)": "19A",
  "19F(19F-II)": "19F", "19F(19F-III)": "19F", "19F(19F-IV)": "19F",
  "6A(6A-I)": "6A", "6A(6A-II)": "6A", "6A(6A-V)": "6A",
  "6E(6A)": "6A", "POSSIBLE06AIBUTWCIPGENEMIGHTNOTBECOMPLETE": "6A",
  "6B(6B-I)": "6B", "6E(6B)": "6B",
  "NCC1_PSPK_NON_ENCAPSULATED": "NT",
  "NCC2_ALIC_ALID_NON_ENCAPSULATED": "NT",
  "UNTYPABLE": "NT", "NCC2_ALIC_ALID_NON_ENCAPSULATED": "NT",
  "11A/11B/11C/11D/11E/11F/11F_LIKE": "11F", "11A(11F_LIKE)": "11F",
  "24B/24C/24F": "Serogroup 24", "SEROGROUP24": "Serogroup 24", "SEROGROUP 24": "Serogroup 24",
  "33F(33F-1A)": "33F", "33F(33F-1B)": "33F", "33A/33E/33F": "33A",
  "23B(23B1)": "23B", "18B/18C/18F": "18B",
};

const INVALID_METADATA_VALUES = new Set([
  '_', '', 'na', 'n/a', 'nan', 'null', 'none', '-', '.', '#n/a',
  'unk', 'unknown', 'not_assigned', 'not assigned', 'notapplicable',
]);

const FILTER_CATEGORIES = [
  { key: 'continent',      label: 'Continent' },
  { key: 'country',        label: 'Country' },
  { key: 'region',         label: 'Region' },
  { key: 'city',           label: 'City' },
  { key: 'gender',         label: 'Gender' },
  { key: 'source',         label: 'Source' },
  { key: 'clinical',       label: 'Clinical manifestation' },
  { key: 'vaccine_period', label: 'Vaccine period' },
  { key: 'pcv_type',       label: 'PCV type' },
  { key: 'phenotypic_serotype', label: 'Phenotypic serotype'},
  { key: 'mlst',           label: 'MLST' },
  { key: 'gpsc',           label: 'GPSC' },
  { key: 'study_name',     label: 'Study name' },
];

const COLUMN_TO_KEY = {
  'Continent': 'continent', 'Country': 'country', 'Region': 'region',
  'City': 'city', 'Gender': 'gender',
  'Age_years': 'age_years', 'Age_months': 'age_months', 'Age_days': 'age_days',
  'Less_than_5_years_old': 'under_5',
  'Clinical_manifestation': 'clinical', 'Source': 'source',
  'Manifestation': 'manifestation', 'HIV_status': 'hiv',
  'Underlying_conditions': 'underlying',
  'Vaccine_period': 'vaccine_period', 'PCV_type': 'pcv_type',
  'Public_name': 'public_name', 'Sample_name': 'sample_name',
  'ERR': 'err', 'ERS': 'ers', 'Study_name': 'study_name',
  "Phenotypic_serotype": "phenotypic_serotype",
  "In_silico_ST": "mlst", "GPSC": "gpsc",
};

const ID_COLUMN_CANDIDATES = {
  public_name: ['Public_name','public_name','PublicName','pubmlst_id','PubMLST_id',
                'isolate','Isolate','isolate_id','Isolate_id'],
  sample_name: ['Sample_name','sample_name','SampleName','sample','Sample',
                'sample_id','Sample_id','name','Name'],
  err:         ['ERR','err','Run_accession','run_accession','ENA_run','ena_run',
                'run','Run','run_id'],
  ers:         ['ERS','ers','Sample_accession','sample_accession',
                'ENA_sample','ena_sample','biosample','BioSample'],
};

const SEROTYPE_COL_CANDIDATES = [
  'In_silico_serotype', 'in_silico_serotype', 'Phenotypic_serotype',
  'SEROTYPE', 'Serotype', 'serotype', 'Serotype_final', 'Final_serotype',
];
const YEAR_COL_CANDIDATES = ['Year','year','Month-Year','Month_Year','Date','date',
                             'Collection_Year','Collection_year'];
const GPSC_COL_CANDIDATES = ['GPSC','gpsc','Global_GPSC','gpsc_id','GPSC_ID'];

/* ============================================================
   SCENE
   ============================================================ */
const isCoarse = window.matchMedia('(pointer: coarse)').matches;
const maxDpr = Math.min(window.devicePixelRatio || 1, 2);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0f14);
const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.05, 5000);
camera.position.set(6.5, 5.0, 8.5);

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(maxDpr);
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);

const labelRenderer = new CSS2DRenderer();
labelRenderer.setSize(innerWidth, innerHeight);
labelRenderer.domElement.style.position = 'fixed';
labelRenderer.domElement.style.top = '0';
labelRenderer.domElement.style.left = '0';
labelRenderer.domElement.style.pointerEvents = 'none';
document.getElementById('label-layer').appendChild(labelRenderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.rotateSpeed = 0.85;
controls.zoomSpeed = 0.9;
controls.touch = { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN };

const grid = new THREE.GridHelper(10, 10, 0x22303e, 0x17202a);
grid.position.y = -3.2;
scene.add(grid);

/* ============================================================
   STATE
   ============================================================ */
let D = null, N = 0;
let posArr, colArr, sizeArr, nodeGeom, nodeMat, points;
let labels = [], edgePairs = [], edgeGeom, edgeLines, edgeLabels = [];
let timeSpan = 1, cur = 0, playing = false;
let searchQuery = '', showGpscLabels = false, speedMultiplier = 1.0;
let lastVisKey = null;
let filter = { cats: {}, ageMin: 0, ageMax: 120 };
/* ---- display mode ---- */
let displayMode   = 'absolute';   // 'absolute' | 'frequency'
let rollingWindow = 5;            // years, only used when displayMode === 'frequency'
let colorScheme   = 'vaccine';    // 'vaccine' | 'categorical' | 'custom'
let customColors  = {};
let othersColor = '#666a72'; // Default gray for "Others"
let nodeStyle      = 'solid';   // 'solid' | 'pie'

let legendTopN = 18;   // how many categories get their own colour before "Others"
const PIE_K      = 8;    // max slices per pie (2 ≤ PIE_K ≤ 11)
const PIE_MIN_PX = 2;   // below this pixel size, pies fall back to flat colour
let pie          = null;   // slice data model (built by buildPieData)
let pieBuf       = null;   // Float32Array(N * 12) — interleaved per-node data
let pieIB        = null;   // THREE.InterleavedBuffer view into pieBuf
let pieDirty     = true;   // set true whenever filters / field change

const CATEGORICAL_PALETTE = [
  '#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd',
  '#8c564b','#e377c2','#7f7f7f','#bcbd22','#17becf',
  '#aec7e8','#ffbb78','#98df8a','#ff9896','#c5b0d5',
  '#c49c94','#f7b6d2','#c7c7c7','#dbdb8d','#9edae5',
  '#393b79','#637939','#8c6d31','#843c39','#7b4173',
];

let globalColorMap = {};

function rebuildColorMaps() {
  globalColorMap = {};
  if (!D) return;

  // Determine which field we're coloring by
  let field = 'serotype';
  if (colorScheme === 'metadata') field = metadataField;

  // Vaccine mode doesn't need a map
  if (colorScheme === 'vaccine') return;

  const counts = {};

  // Count frequencies
  for (const iso of D.isolates) {
    if (typeof passesFilter === 'function' && !passesFilter(iso)) continue;
    const v = iso[field];
    if (v == null || v === '') continue;
    const k = String(v);
    counts[k] = (counts[k] || 0) + 1;
  }

  // Sort descending, take top 18
  const sorted = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  const top18 = sorted.slice(0, legendTopN).map(x => x[0]);

  // Assign colors
  top18.forEach((val, i) => {
    if (customColors[field] && customColors[field][val]) {
      globalColorMap[val] = customColors[field][val];
    } else {
      globalColorMap[val] = CATEGORICAL_PALETTE[i % CATEGORICAL_PALETTE.length];
    }
  });
}

let metadataField  = 'region';   // any FILTER_CATEGORIES key
const META_PALETTE = [
  '#4e79a7','#f28e2b','#e15759','#76b7b2','#59a14f',
  '#edc949','#af7aa1','#ff9da7','#9c755f','#bab0ab',
  '#8cd17d','#86bcb6','#f1ce63','#d37295','#b07aa1',
];
const META_PALETTE_MAP = {};     // field -> {value -> color}
//function metaColorFor(field, value) {
//  const key = field + '::' + value;
//  if (customColors.metadata && customColors.metadata[key]) {
//    return customColors.metadata[key];
//  }
//  const map = META_PALETTE_MAP[field] || (META_PALETTE_MAP[field] = {});
//  if (map[value]) return map[value];
//  const idx = Object.keys(map).length % META_PALETTE.length;
//  return (map[value] = META_PALETTE[idx]);
//}

const FREQ_STOPS = [0.01, 0.05, 0.10, 0.25];
const ABS_STOPS  = [1, 10, 50, 100];
const FREQ_TO_N   = 400;                         // 25% freq ≡ 100n absolute
const ABS_SIZE    = (n) => 0.07 + 0.06 * Math.sqrt(n);
const FREQ_SIZE   = (f) => ABS_SIZE(FREQ_TO_N * f);

let cachedMetadata = null;       // { header, rows, idCols, sourceName }
let cachedTreeText  = null;      // last tree file text (for re-applying with new metadata)
let cachedMatrixText  = null;
let lastLinkStats   = null;

/* ============================================================
   HELPERS
   ============================================================ */
function ageInYears(iso) {
  if (iso.age_years  != null && iso.age_years  !== '') { const v = +iso.age_years;  if (Number.isFinite(v)) return v; }
  if (iso.age_months != null && iso.age_months !== '') { const v = +iso.age_months; if (Number.isFinite(v)) return v / 12; }
  if (iso.age_days   != null && iso.age_days   !== '') { const v = +iso.age_days;   if (Number.isFinite(v)) return v / 365.25; }
  return null;
}
function escHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function isInvalidMetadataValue(v) {
  if (v == null) return true;
  const s = String(v).trim().toLowerCase();
  return s === '' || INVALID_METADATA_VALUES.has(s);
}
function canonicalizeSerotype(s) {
  if (s == null) return null;
  let t = String(s).trim().toUpperCase();
  if (!t) return null;
  t = t.replace(/\s*\([^)]*\)/g, '');
  t = t.replace(/\s+/g, '');
  if (!t) return null;
  if (isInvalidMetadataValue(t)) return null;
  return SEROTYPE_ALIASES[t] || t;
}
function serotypeColor(serId) {
  if (!serId) return othersColor;
  return VT_SEROTYPES.has(serId) ? '#a78bfa' : '#f0a870';
}
function hashString(s) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h;
}
function colorForSerotype(serId) {
  const fallback = othersColor || '#666a72';
  if (!serId) return fallback;

  if (colorScheme === 'vaccine') {
    const scheme = VACCINE_SCHEMES[vaccineScheme] || VACCINE_SCHEMES['pcv13'];
    for (const cat of scheme.categories) {
      if (cat.types.includes(serId) || cat.types.includes('*')) return cat.color;
    }
    return fallback;
  }
  if (colorScheme === 'categorical') {
    return globalColorMap[serId] || fallback;
  }
  // metadata mode
  const node = D.nodes.find(n => n.id === serId);
  const dom = node ? node._dominantMeta : null;
  return dom ? (globalColorMap[dom] || fallback) : fallback;
}

function metaColorFor(field, value) {
  if (!value) return othersColor || '#666a72';
  return globalColorMap[value] || othersColor || '#666a72';
}
// Actually simpler — pass the index when you have it. See A3.
function updateNodeColors() {
  if (!D || !nodeGeom) return;
  
  // Refresh _displayColor based on the new map
  for (const node of D.nodes) {
    const field = document.getElementById('colour-by')?.value || 'serotype';
    if (field === 'serotype' || field === 'vaccine') {
      node._displayColor = colorForSerotype(node.id);
    } else {
      const best = node._dominantMeta;
      node._displayColor = best ? (globalColorMap[best] || othersColor) : othersColor;
    }
  }

  const q = searchQuery.toLowerCase();
  for (let i = 0; i < N; i++) {
    const c = new THREE.Color(D.nodes[i]._displayColor);
    if (q) {
      const match = D.nodes[i].id.toLowerCase().includes(q);
      if (match) c.setRGB(1, 1, 1); else c.multiplyScalar(0.15);
    } else {
      D.nodes[i].color = '#' + c.getHexString();
    }
    colArr[i*3] = c.r; colArr[i*3+1] = c.g; colArr[i*3+2] = c.b;
  }
  nodeGeom.attributes.color.needsUpdate = true;
  updateLegend();
}

function parseYear(v) {
  if (v == null) return null;
  const s = String(v).trim();
  if (!s) return null;
  let n = parseFloat(s);
  if (Number.isFinite(n) && n > 1900 && n < 2100) return n;
  const m1 = s.match(/^(\d{4})[-/](\d{1,2})/);
  if (m1) {
    const y = +m1[1], mo = +m1[2];
    if (mo >= 1 && mo <= 12) return y + (mo - 0.5) / 12;
  }
  const m2 = s.match(/(\d{4})/);
  if (m2) return +m2[1];
  return null;
}

/* ============================================================
   ID DETECTION / INDEX / LOOKUP
   ============================================================ */
function detectIdColumns(header) {
  const found = {};
  const norm = header.map(h => String(h).trim().toLowerCase());
  for (const [key, candidates] of Object.entries(ID_COLUMN_CANDIDATES)) {
    for (const cand of candidates) {
      const idx = norm.indexOf(cand.toLowerCase());
      if (idx >= 0) { found[key] = idx; break; }
    }
  }
  return found;
}

function buildMetadataIndex(rows, idCols) {
  const index = new Map();
  for (let r = 1; r < rows.length; r++) {
    const row = rows[r];
    for (const [key, colIdx] of Object.entries(idCols)) {
      const raw = row[colIdx];
      if (raw == null) continue;
      for (const v of variantsFor(String(raw))) {
        if (!v) continue;
        if (!index.has(v)) index.set(v, { row, key, raw: String(raw) });
      }
    }
  }
  return index;
}

function variantsFor(val) {
  const out = new Set();
  const v = String(val).trim();
  if (!v) return [];
  out.add(v.toLowerCase());

  const m1 = v.match(/^([A-Za-z]+)[\s_-]?(\d+)$/);
  if (m1) {
    out.add(m1[1].toLowerCase() + m1[2]);
    out.add(m1[2]);
  }

  if (/^\d+$/.test(v)) {
    out.add('err' + v);
    out.add('ers' + v);
    out.add('sam' + v);
  }

  const m2 = v.match(/^(.+?)[_.-](\d+|[A-Za-z])$/);
  if (m2) {
    out.add(m2[1].toLowerCase());
    const inner = m2[1].match(/^([A-Za-z]+)[\s_-]?(\d+)$/);
    if (inner) {
      out.add(inner[1].toLowerCase() + inner[2]);
      out.add(inner[2]);
    }
  }

  return Array.from(out).filter(Boolean);
}

function lookupValue(val, index) {
  if (!val) return null;
  for (const variant of variantsFor(val)) {
    if (index.has(variant)) {
      return { match: index.get(variant), via: variant, mode: 'exact' };
    }
  }
  const v = String(val).trim().toLowerCase();
  if (v.length < 6 || index.size > 20000) return null;
  let hit = null, multiple = false;
  for (const [k, entry] of index) {
    if (k.startsWith(v) || v.startsWith(k)) {
      if (hit) { multiple = true; break; }
      hit = { entry, k };
    }
  }
  if (hit && !multiple) {
    return { match: hit.entry, via: hit.k, mode: 'prefix' };
  }
  return null;
}

function lookupIsolate(iso, index) {
  const keys = ['public_name', 'sample_name', 'err', 'ers', 'sample'];
  for (const key of keys) {
    const v = iso[key];
    if (!v) continue;
    const res = lookupValue(v, index);
    if (res) return { ...res, sourceKey: key };
  }
  return null;
}

/* ============================================================
   MERGE METADATA INTO EXISTING ISOLATES
   ============================================================ */
function linkMetadataToIsolates() {
  const result = {
    matched: 0, fuzzy: 0, total: D ? D.isolates.length : 0,
    idCols: cachedMetadata ? cachedMetadata.idCols : null,
    indexSize: 0, sourceName: cachedMetadata ? cachedMetadata.sourceName : null,
    error: null, isolatesHadIds: false,
  };
  if (!D || !cachedMetadata) return result;

  result.isolatesHadIds = isolatesHaveIds();

  const index = buildMetadataIndex(cachedMetadata.rows, cachedMetadata.idCols);
  result.indexSize = index.size;
  if (index.size === 0) { result.error = 'empty-index'; return result; }

  const colIdx = {};
  for (const [col, outKey] of Object.entries(COLUMN_TO_KEY)) {
    let i = cachedMetadata.header.indexOf(col);
    if (i < 0) i = cachedMetadata.header.findIndex(h => h.toLowerCase() === col.toLowerCase());
    if (i >= 0) colIdx[outKey] = i;
  }

  let yearColIdx = -1;
  for (const c of YEAR_COL_CANDIDATES) {
    const i = cachedMetadata.header.indexOf(c);
    if (i >= 0) { yearColIdx = i; break; }
  }

  for (const iso of D.isolates) {
    const res = lookupIsolate(iso, index);
    if (!res) continue;
    const row = res.match.row;
    
    for (const [outKey, i] of Object.entries(colIdx)) {
      const raw = row[i];
      if (raw === '' || raw == null) continue;
      if (outKey.startsWith('age_')) {
        const n = +raw;
        iso[outKey] = Number.isFinite(n) ? n : raw;
      } else {
        iso[outKey] = raw;
      }
    }
    
    // Overwrite year if the metadata has a valid date for this isolate
    if (yearColIdx >= 0) {
      const y = parseYear(row[yearColIdx]);
      if (y !== null) iso.year = y;
    }

    result.matched++;
    if (res.mode !== 'exact') result.fuzzy++;
  }

  // Apply hierarchical imputation, update node years, and refresh slider
  imputeMissingYears(D.isolates);
  rebuildIsolateIndex(D);
  recalcTimeBounds();

  D._meta = computeMeta(D.isolates);
  D._hasMetadata = hasAnyMetadata(D._meta);
  lastLinkStats = result;
  return result;
}

/* ============================================================
   NEWICK / NEXUS / TREEFILE PARSING
   ============================================================ */
function looksLikeTree(text) {
  const t = text.trim();
  return t.startsWith('(') || /^#NEXUS/i.test(t) || /^\s*\(\s*[A-Za-z0-9_]/m.test(t);
}

function extractNewick(text) {
  if (/#NEXUS/i.test(text)) {
    const m = text.match(/\b(?:tree|utree)\s+[\S*]+\s*=\s*(?:\[[^\]]*\]\s*)?([^;]+);/i);
    if (!m) throw new Error('Nexus file contains no TREE statement');
    return m[1].trim();
  }
  return text.trim();
}

function parseNewick(text) {
  text = text.replace(/\[[^\]]*\]/g, '').replace(/\{[^}]*\}/g, '').trim();
  if (!text.endsWith(';')) text += ';';

  let i = 0;
  const n = text.length;
  const skipWs = () => { while (i < n && /\s/.test(text[i])) i++; };

  function parseNode() {
    skipWs();
    const node = { name: null, length: null, children: [] };

    if (i < n && text[i] === '(') {
      i++;
      while (true) {
        node.children.push(parseNode());
        skipWs();
        if (i < n && text[i] === ',') { i++; continue; }
        if (i < n && text[i] === ')') { i++; break; }
        throw new Error(`Newick: unexpected "${text[i]}" at ${i}`);
      }
      skipWs();
    }

    const nameStart = i;
    if (i < n && (text[i] === "'" || text[i] === '"')) {
      const q = text[i]; i++;
      const s = i;
      while (i < n && text[i] !== q) i++;
      node.name = text.slice(s, i);
      if (i < n) i++;
    } else {
      while (i < n && !/[:,();\s]/.test(text[i])) i++;
      if (i > nameStart) node.name = text.slice(nameStart, i).trim() || null;
    }

    skipWs();

    if (i < n && text[i] === ':') {
      i++;
      const s = i;
      while (i < n && !/[,();\s]/.test(text[i])) i++;
      const v = parseFloat(text.slice(s, i).trim());
      if (Number.isFinite(v)) node.length = v;
    }

    return node;
  }

  const root = parseNode();
  skipWs();
  if (i < n && text[i] === ';') i++;
  return root;
}

function patristicMatrix(root) {
  const leaves = [];
  const info = new Map();

  function walk(node, parent, level, depth) {
    info.set(node, { parent, level, depth });
    if (node.children.length === 0) {
      if (node.name) leaves.push(node);
    } else {
      for (const c of node.children) {
        walk(c, node, level + 1, depth + (c.length != null ? c.length : 1));
      }
    }
  }
  walk(root, null, 0, 0);

  const n = leaves.length;
  const names = leaves.map(l => l.name);
  const depths = leaves.map(l => info.get(l).depth);

  const ancestorPaths = leaves.map(leaf => {
    const path = [];
    let node = leaf;
    while (node) {
      path.push({ node, depth: info.get(node).depth });
      node = info.get(node).parent;
    }
    return path;
  });

  const D = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++) {
    const pathA = ancestorPaths[i];
    const setA = new Set(pathA.map(p => p.node));
    for (let j = i + 1; j < n; j++) {
      const pathB = ancestorPaths[j];
      let lcaDepth = 0;
      for (const p of pathB) {
        if (setA.has(p.node)) { lcaDepth = p.depth; break; }
      }
      const d = depths[i] + depths[j] - 2 * lcaDepth;
      D[i][j] = D[j][i] = d;
    }
  }
  return { names, D };
}

/* ============================================================
   MATRIX PARSING & JACCARD
   ============================================================ */
function parseMatrixGeneric(text) {
  const rows = parseDelimited(text).filter(r => r.length > 0);
  if (rows.length < 2) throw new Error('File has no data rows');

  const nDataRows = rows.length - 1;
  const headerLen = rows[0].length;

  // Case 1: Header has one less column than data rows (row labels are in col 0)
  if (headerLen === nDataRows) {
    const labels = rows.slice(1).map(r => r[0]);
    const matrix = rows.slice(1).map(r => r.slice(1).map(v => parseFloat(v) || 0));
    let isSym = true;
    for(let i=0; i<labels.length; i++) {
      if (Math.abs(matrix[i][i]) > 1e-5) { isSym = false; break; }
      for(let j=i+1; j<labels.length; j++) {
        if (Math.abs(matrix[i][j] - matrix[j][i]) > 1e-5) { isSym = false; break; }
      }
    }
    if (isSym) return { type: 'distance', labels, matrix };
  }
  
  // Case 2: Header has same number of columns as data rows (empty top-left cell)
  if (headerLen === nDataRows + 1 && (rows[0][0] === '' || rows[0][0] === undefined)) {
    const labels = rows[0].slice(1);
    const matrix = rows.slice(1).map(r => r.slice(1).map(v => parseFloat(v) || 0));
    let isSym = true;
    for(let i=0; i<labels.length; i++) {
      if (Math.abs(matrix[i][i]) > 1e-5) { isSym = false; break; }
      for(let j=i+1; j<labels.length; j++) {
        if (Math.abs(matrix[i][j] - matrix[j][i]) > 1e-5) { isSym = false; break; }
      }
    }
    if (isSym) return { type: 'distance', labels, matrix };
  }
  
  // Case 3: Otherwise, treat as allele matrix
  const labels = rows.slice(1).map(r => r[0]);
  const matrix = [];
  for (let i = 1; i < rows.length; i++) {
    const values = rows[i].slice(1).map(v => {
      if (v === '' || ['na','n/a','nan','null','none','-','.','_'].includes(v.toLowerCase())) return 0;
      const num = parseFloat(v);
      return isNaN(num) ? 0 : num;
    });
    while(values.length < headerLen - 1) values.push(0);
    matrix.push(values.slice(0, headerLen - 1));
  }
  return { type: 'allele', labels, matrix };
}

function jaccardDistance(labels, rawMatrix) {
  const n = labels.length;
  const D = Array.from({ length: n }, () => new Float64Array(n));
  
  // Binarize: > 0 becomes 1
  const P = rawMatrix.map(row => row.map(v => v > 0 ? 1 : 0));
  
  const rowSums = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let sum = 0;
    for (let j = 0; j < P[i].length; j++) sum += P[i][j];
    rowSums[i] = sum;
  }
  
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      let inter = 0;
      for (let k = 0; k < P[i].length; k++) {
        if (P[i][k] && P[j][k]) inter++;
      }
      const union = rowSums[i] + rowSums[j] - inter;
      D[i][j] = D[j][i] = 1.0 - inter / Math.max(union, 1.0);
    }
  }
  return D;
}


/* ============================================================
   BUILD GRAPH FROM DISTANCES + METADATA
   ============================================================ */

/* ============================================================
   SMACOF MDS — JS port of the Python mds3()
   Metric stress majorization with seeded random init.
   Deterministic, matches sklearn MDS(metric=True, random_state=42).
   ============================================================ */
function computeSMACOF(D, nComponents = 3, maxIter = 300, tol = 1e-6, seed = 42) {
  const n = D.length;
  if (n === 0) return [];
  if (n === 1) return [[0, 0, 0]];
  const k = Math.min(nComponents, n - 1);

  // Seeded LCG for reproducible init
  let s = seed >>> 0;
  const rand = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);

  let coords = Array.from({ length: n }, () =>
    Array.from({ length: k }, () => rand() * 2 - 1)
  );

  const dist = Array.from({ length: n }, () => new Float64Array(n));

  for (let iter = 0; iter < maxIter; iter++) {
    // Current embedding distances
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        let ss = 0;
        for (let d = 0; d < k; d++) {
          const diff = coords[i][d] - coords[j][d];
          ss += diff * diff;
        }
        dist[i][j] = dist[j][i] = Math.sqrt(ss);
      }
    }

    // Guttman transform
    const nxt = Array.from({ length: n }, () => new Float64Array(k));
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const dij = Math.max(dist[i][j], 1e-10);
        const ratio = D[i][j] / dij;
        for (let d = 0; d < k; d++) {
          nxt[i][d] += coords[j][d] + ratio * (coords[i][d] - coords[j][d]);
        }
      }
      for (let d = 0; d < k; d++) nxt[i][d] /= n;
    }

    // Convergence
    let move = 0;
    for (let i = 0; i < n; i++) {
      let ss = 0;
      for (let d = 0; d < k; d++) {
        const diff = nxt[i][d] - coords[i][d];
        ss += diff * diff;
      }
      move = Math.max(move, Math.sqrt(ss));
    }

    coords = nxt.map(c => Array.from(c));
    if (move < tol) break;
  }

  // Normalize to [-3, 3] like Python
  let m = 0;
  for (const c of coords) for (const v of c) m = Math.max(m, Math.abs(v));
  if (m > 0) for (const c of coords) for (let d = 0; d < k; d++) c[d] = (c[d] / m) * 3.0;

  // Pad to nComponents
  if (k < nComponents) for (const c of coords) while (c.length < nComponents) c.push(0);

  return coords;
}

// 1. Parse tree
function buildGraphFromTree(treeText, metaCache) {
  const newickText = extractNewick(treeText);
  const root = parseNewick(newickText);
  const { names: leafNames, D: leafDist } = patristicMatrix(root);
  if (!leafNames.length) throw new Error('Tree has no named leaves');
  return buildGraphFromDistances(leafNames, leafDist, metaCache, 'patristic');
  }

function buildGraphFromDistances(leafNames, leafDist, metaCache, modeName) {
  if (!metaCache) {
    throw new Error(
      'Distance matrix computed but no metadata. Upload a metadata TSV/CSV first (with serotype + year columns).'
    );
  }

  // 2. Resolve column positions
  const header = metaCache.header;
  const colIdx = {};
  for (const [col, outKey] of Object.entries(COLUMN_TO_KEY)) {
    let i = header.indexOf(col);
    if (i < 0) i = header.findIndex(h => h.toLowerCase() === col.toLowerCase());
    if (i >= 0) colIdx[outKey] = i;
  }

  let serotypeColIdx = -1;
  for (const c of SEROTYPE_COL_CANDIDATES) {
    const i = header.indexOf(c);
    if (i >= 0) { serotypeColIdx = i; break; }
  }
  if (serotypeColIdx < 0) {
    serotypeColIdx = header.findIndex(h =>
      /serotype/i.test(h) && !/method/i.test(h) && !/phenotypic_serotype_method/i.test(h));
  }
  if (serotypeColIdx < 0) {
    throw new Error(
      `Metadata has no serotype column. Looked for: ${SEROTYPE_COL_CANDIDATES.join(', ')}`
    );
  }

  let yearColIdx = -1;
  for (const c of YEAR_COL_CANDIDATES) {
    const i = header.indexOf(c);
    if (i >= 0) { yearColIdx = i; break; }
  }

  // 3. Look up each leaf in the metadata
  const metaIndex = buildMetadataIndex(metaCache.rows, metaCache.idCols);
  if (metaIndex.size === 0) {
    throw new Error('Metadata has no usable ID column (need Public_name / Sample_name / ERR / ERS).');
  }

  const leafInfo = [];
  for (let i = 0; i < leafNames.length; i++) {
    const leafName = leafNames[i];
    const res = lookupValue(leafName, metaIndex);
    if (!res) continue;
    const row = res.match.row;
    const serotypeRaw = row[serotypeColIdx];
    const serotype = canonicalizeSerotype(serotypeRaw);
    if (!serotype) continue;
    const year = yearColIdx >= 0 ? parseYear(row[yearColIdx]) : null;
    leafInfo.push({ leafName, leafIdx: i, serotype, year, row, via: res.mode });
  }

  if (!leafInfo.length) {
    const sample = leafNames.slice(0, 3).map(n => `"${n}"`).join(', ');
    throw new Error(
      `${leafNames.length} items, 0 matched a metadata row. ` +
      `First leaves are: ${sample}. ` +
      `Verify that leaf names match Public_name / Sample_name / ERR / ERS in the metadata.`
    );
  }

  // 4. Group by serotype
  const bySerotype = new Map();
  for (const li of leafInfo) {
    if (!bySerotype.has(li.serotype)) bySerotype.set(li.serotype, []);
    bySerotype.get(li.serotype).push(li);
  }

  // 5. Serotype-level distance = mean of pairwise leaf distances
  const uniqSer = Array.from(bySerotype.keys()).sort();
  const K = uniqSer.length;
  const D_ser = Array.from({ length: K }, () => new Float64Array(K));
  for (let a = 0; a < K; a++) {
    for (let b = a; b < K; b++) {
      const gA = bySerotype.get(uniqSer[a]);
      const gB = bySerotype.get(uniqSer[b]);
      let sum = 0, cnt = 0;
      for (const ia of gA) for (const ib of gB) {
        sum += leafDist[ia.leafIdx][ib.leafIdx];
        cnt++;
      }
      D_ser[a][b] = D_ser[b][a] = cnt > 0 ? sum / cnt : 0;
    }
  }

  // 6. MDS
  const coords = computeMDS(D_ser);

  // 7. Build nodes
  const nodes = uniqSer.map((ser, k) => {
    const grp = bySerotype.get(ser);
    const years = grp.map(g => g.year).filter(Number.isFinite).sort((a,b) => a-b);
    return {
      id: ser,
      x: Math.round(coords[k][0] * 10000) / 10000,
      y: Math.round(coords[k][1] * 10000) / 10000,
      z: Math.round(coords[k][2] * 10000) / 10000,
      years,
      total: years.length,
      color: serotypeColor(ser),
    };
  });

  // 8. Build isolates with metadata
  const isolates = [];
  for (const [ser, grp] of bySerotype) {
    for (const g of grp) {
      const row = g.row;
      const iso = {
        serotype: ser,
        year: g.year,
        public_name: colIdx.public_name != null ? row[colIdx.public_name] : '',
        sample_name: colIdx.sample_name != null ? row[colIdx.sample_name] : '',
        err: colIdx.err != null ? row[colIdx.err] : '',
        ers: colIdx.ers != null ? row[colIdx.ers] : '',
        // AFTER — reject "_", "NA", "na", "-", "." so the raw iso.gpsc is already clean
        gpsc: (() => {
        for (const c of GPSC_COL_CANDIDATES) {
            const i = header.indexOf(c);
            if (i < 0) continue;
            const v = row[i];
            if (v && !isInvalidMetadataValue(v)) return String(v).trim();
        }
        return '';
        })(),
      };
      for (const [outKey, i] of Object.entries(colIdx)) {
        if (['year','public_name','sample_name','err','ers'].includes(outKey)) continue;
        const v = row[i];
        if (v === '' || v == null) continue;
        if (outKey.startsWith('age_')) {
          const num = parseFloat(v);
          if (Number.isFinite(num)) iso[outKey] = num;
        } else {
          iso[outKey] = v;
        }
      }
      isolates.push(iso);
    }
  }

  // 9. GPSC edges
  const links = buildGpscLinks(isolates, uniqSer);

  // 9.5 Impute missing years
  imputeMissingYears(isolates);

  // 10. Time bounds
  const allYears = isolates.map(i => i.year).filter(Number.isFinite);
  const tMin = allYears.length ? Math.min(...allYears) : 1993;
  const tMax = allYears.length ? Math.max(...allYears) : 2023;

  return {
    tMin, tMax, nodes, links, isolates,
    mode: `Serotype-MDS(patristic) [${leafInfo.length}/${leafNames.length} in matrix]`,
    legend: [
      { label: 'Vaccine Type (PCV13)', color: '#a78bfa' },
      { label: 'Non-Vaccine Type', color: '#f0a870' },
    ],
    _treeStats: {
      leaves: leafNames.length,
      matched: leafInfo.length,
      serotypes: uniqSer.length,
    },
  };
}

function buildGpscLinks(isolates, uniqSer) {
  const gpscToSer = new Map();
  for (const iso of isolates) {
    const g = (iso.gpsc || '').trim();
    if (isInvalidMetadataValue(g)) continue;
    if (!gpscToSer.has(g)) gpscToSer.set(g, new Set());
    gpscToSer.get(g).add(iso.serotype);
  }
  const pairToGpscs = new Map();
  for (const [gpsc, set] of gpscToSer) {
    if (set.size < 2) continue;
    const arr = Array.from(set).sort();
    for (let i = 0; i < arr.length; i++) {
      for (let j = i + 1; j < arr.length; j++) {
        const key = arr[i] + '|' + arr[j];
        if (!pairToGpscs.has(key)) pairToGpscs.set(key, new Set());
        pairToGpscs.get(key).add(gpsc);
      }
    }
  }
  const idxOf = new Map(uniqSer.map((s, i) => [s, i]));
  const gpscDegree = new Map();
  for (const set of pairToGpscs.values()) {
    for (const g of set) gpscDegree.set(g, (gpscDegree.get(g) || 0) + 1);
  }
  const links = [];
  for (const [key, gpscs] of pairToGpscs) {
    const [a, b] = key.split('|');
    links.push({
      s: idxOf.get(a),
      t: idxOf.get(b),
      gpscs: Array.from(gpscs).sort(),
      labelled_gpscs: Array.from(gpscs).filter(g => (gpscDegree.get(g) || 0) > 2).sort(),
    });
  }
  return links;
}

/* ============================================================
   NORMALIZE
   ============================================================ */
function normalizeData(raw) {
  const d = JSON.parse(JSON.stringify(raw));
  if (!d.nodes || !d.nodes.length) throw new Error('Missing or empty "nodes" array');
  if (!d.links) d.links = [];
  if (typeof d.tMin !== 'number') d.tMin = 1993;
  if (typeof d.tMax !== 'number') d.tMax = 2023;

  if (!d.isolates || !d.isolates.length) {
    d.isolates = [];
    for (const node of d.nodes) {
      for (const y of (node.years || [])) {
        d.isolates.push({ serotype: node.id, year: y });
      }
    }
  } else {
    d.isolates = d.isolates.map(iso => ({
      ...iso,
      serotype: iso.serotype ?? iso.serotype_id ?? iso.id ?? iso.node ?? iso.node_id
    })).filter(iso => iso.serotype != null);
  }
  imputeMissingYears(d.isolates);
  rebuildIsolateIndex(d);
  d._meta = computeMeta(d.isolates);
  d._hasMetadata = hasAnyMetadata(d._meta);
  return d;
}

/* ============================================================
   DATE IMPUTATION & TIME BOUNDS
   ============================================================ */
function imputeMissingYears(isolates) {
  if (!isolates || !isolates.length) return;

  // Ensure all years are parsed to numbers
  for (const iso of isolates) {
    if (typeof iso.year === 'string') {
      iso.year = parseYear(iso.year);
    }
  }

  const getMedian = (arr) => {
    if (!arr || !arr.length) return null;
    const sorted = arr.slice().sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    return sorted.length % 2 !== 0 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  };

  const globalYears = isolates.map(i => i.year).filter(Number.isFinite);
  const globalMedian = globalYears.length ? getMedian(globalYears) : 2020;

  const yearsByStudy = new Map();
  const yearsByCity = new Map();
  const yearsByRegion = new Map();
  const yearsByCountry = new Map();
  const yearsByContinent = new Map();

  const add = (map, key, year) => {
    if (!key || !Number.isFinite(year)) return;
    const k = String(key).trim().toLowerCase();
    if (!k || isInvalidMetadataValue(k)) return;
    if (!map.has(k)) map.set(k, []);
    map.get(k).push(year);
  };

  // Populate lookups using only isolates that HAVE a year
  for (const iso of isolates) {
    if (!Number.isFinite(iso.year)) continue;
    add(yearsByStudy, iso.study_name, iso.year);
    add(yearsByCity, iso.city, iso.year);
    add(yearsByRegion, iso.region, iso.year);
    add(yearsByCountry, iso.country, iso.year);
    add(yearsByContinent, iso.continent, iso.year);
  }

  // Fill missing years in hierarchical order
  for (const iso of isolates) {
    if (Number.isFinite(iso.year)) continue;
    
    let imputed = null;
    const tryGet = (map, key) => {
      if (imputed !== null) return;
      if (!key) return;
      const k = String(key).trim().toLowerCase();
      if (isInvalidMetadataValue(k)) return;
      const arr = map.get(k);
      if (arr && arr.length) imputed = getMedian(arr);
    };

    tryGet(yearsByStudy, iso.study_name);
    tryGet(yearsByCity, iso.city);
    tryGet(yearsByRegion, iso.region);
    tryGet(yearsByCountry, iso.country);
    tryGet(yearsByContinent, iso.continent);
    
    if (imputed === null) imputed = globalMedian;
    iso.year = imputed;
  }
}

function recalcTimeBounds() {
  if (!D) return;
  const allYears = D.isolates.map(i => i.year).filter(Number.isFinite);
  if (allYears.length) {
    D.tMin = Math.min(...allYears);
    D.tMax = Math.max(...allYears);
    
    timeSpan = Math.max(D.tMax - D.tMin, 1e-9);
    if (cur < D.tMin) cur = D.tMin;
    if (cur > D.tMax) cur = D.tMax;
    
    if (typeof timeEl !== 'undefined' && timeEl) {
      timeEl.min = D.tMin;
      timeEl.max = D.tMax;
      timeEl.step = timeSpan / 500;
      timeEl.value = cur;
    }
  }
}

function rebuildIsolateIndex(d) {
  const bySerotype = new Map();
  for (const iso of d.isolates) {
    if (!bySerotype.has(iso.serotype)) bySerotype.set(iso.serotype, []);
    bySerotype.get(iso.serotype).push(iso);
  }
  for (const node of d.nodes) {
    const isos = bySerotype.get(node.id) || [];
    node._isolates = isos;
    node._allYears = isos.map(i => +i.year).filter(Number.isFinite).sort((a,b) => a-b);
    if (typeof node.total !== 'number') node.total = node._allYears.length;
    if (!node.color) node.color = serotypeColor(node.id);
  }
}

function computeMeta(isolates) {
  const uniqueByCategory = {};
  let hasAge = false, minAge = Infinity, maxAge = -Infinity;
  for (const cat of FILTER_CATEGORIES) uniqueByCategory[cat.key] = new Set();
  for (const iso of isolates) {
    for (const cat of FILTER_CATEGORIES) {
      const v = iso[cat.key];
      if (v != null && v !== '') uniqueByCategory[cat.key].add(String(v));
    }
    const a = ageInYears(iso);
    if (a != null) { hasAge = true; if (a < minAge) minAge = a; if (a > maxAge) maxAge = a; }
  }
  if (!Number.isFinite(minAge)) minAge = 0;
  if (!Number.isFinite(maxAge)) maxAge = 120;
  const sorted = {};
  for (const k in uniqueByCategory) sorted[k] = Array.from(uniqueByCategory[k]).sort();
  return {
    categories: sorted,
    hasAge,
    minAge: Math.floor(minAge * 10) / 10,
    maxAge: Math.ceil(maxAge * 10) / 10,
    totalIsolates: isolates.length,
  };
}

function hasAnyMetadata(meta) {
  if (meta.hasAge) return true;
  for (const cat of FILTER_CATEGORIES) {
    if (meta.categories[cat.key] && meta.categories[cat.key].length) return true;
  }
  return false;
}

function isolatesHaveIds() {
  if (!D || !D.isolates.length) return false;
  const step = Math.max(1, Math.floor(D.isolates.length / 20));
  for (let i = 0; i < D.isolates.length; i += step) {
    const iso = D.isolates[i];
    if (iso.public_name || iso.sample_name || iso.err || iso.ers || iso.sample) return true;
  }
  return false;
}

function diagnoseIsolates() {
  if (!D) return 'no data';
  const n = D.isolates.length;
  if (!n) return 'no isolates';
  const first = D.isolates[0];
  const keys = Object.keys(first);
  const idFields = ['public_name', 'sample_name', 'err', 'ers', 'sample'];
  const present = idFields.filter(k => first[k]);
  return {
    n, keys, present,
    sample: first.sample || '',
    public_name: first.public_name || '',
    hasIds: present.length > 0,
  };
}

/* ============================================================
   FILTER
   ============================================================ */
function isFilterActive() {
  if (!D) return false;
  for (const k in filter.cats) if (filter.cats[k] !== null && filter.cats[k] !== undefined) return true;
  if (D._meta.hasAge &&
      (filter.ageMin > D._meta.minAge || filter.ageMax < D._meta.maxAge)) return true;
  return false;
}

function applyFilter() {
  if (!D) return;
  const ageActive = D._meta.hasAge &&
    (filter.ageMin > D._meta.minAge || filter.ageMax < D._meta.maxAge);

  const bySerotype = new Map();
  for (const iso of D.isolates) {
    let pass = true;
    for (const cat of FILTER_CATEGORIES) {
      const sel = filter.cats[cat.key];
      if (sel !== null && sel !== undefined) {
        const v = iso[cat.key];
        if (v == null || !sel.has(String(v))) { pass = false; break; }
      }
    }
    if (!pass) continue;
    if (ageActive) {
      const a = ageInYears(iso);
      if (a == null || a < filter.ageMin || a > filter.ageMax) continue;
    }
    if (!bySerotype.has(iso.serotype)) bySerotype.set(iso.serotype, []);
    bySerotype.get(iso.serotype).push(+iso.year);
  }

  for (const node of D.nodes) {
    const yrs = (bySerotype.get(node.id) || []).sort((a,b) => a-b);
    node._filteredYears = yrs;
    node._filteredTotal = yrs.length;
  }

  // Precompute per-node dominant metadata value for the active field
  for (const node of D.nodes) {
    const isos = node._isolates || [];
    const counts = {};
    for (const iso of isos) {
      const v = iso[metadataField];
      if (v == null || v === '') continue;
      counts[String(v)] = (counts[String(v)] || 0) + 1;
    }
    // ALSO recompute from filtered years — but we don't have per-isolate filter
    // state, so we approximate from all isolates. If you want filter-accurate
    // distribution, iterate D.isolates with the filter predicate (slow but exact).
    let best = null, bestN = -1;
    for (const k in counts) if (counts[k] > bestN) { bestN = counts[k]; best = k; }
    node._dominantMeta = best;
    node._displayColor = best ? metaColorFor(metadataField, best) : (othersColor || '#666a72');
  }

  // Rebuild the top 18 mapping based on filtered isolates
  rebuildColorMaps();

  updateLegend();
  updateFilterStatus();
  lastVisKey = null;
  update();
  pieDirty = true;
}

/* ============================================================
   FREQUENCY HELPERS
   ============================================================ */
function lowerBound(arr, x) {
  let lo = 0, hi = arr.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] < x) lo = m + 1; else hi = m; }
  return lo;
}
function upperBound(arr, x) {
  let lo = 0, hi = arr.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] <= x) lo = m + 1; else hi = m; }
  return lo;
}

// Returns { counts[serotypeIndex], total, lo, hi } for window [cur-w, cur].
function computeWindow(cur, w) {
  const lo = Math.max(D.tMin, cur - w);
  const hi = cur;
  const counts = new Float32Array(N);
  let total = 0;
  for (let i = 0; i < N; i++) {
    const yrs = D.nodes[i]._filteredYears || D.nodes[i]._allYears;
    const a = lowerBound(yrs, lo);
    const b = upperBound(yrs, hi);
    counts[i] = b - a;
    total += counts[i];
  }
  return { counts, total, lo, hi };
}

/* ============================================================
   PREFERENCES (localStorage persistence)
   ============================================================ */
function savePrefs() {
  try {
    localStorage.setItem('serozoom.prefs', JSON.stringify({
      displayMode, rollingWindow, colorScheme, customColors, legendTopN, othersColor,
    }));
  } catch (e) {
    console.warn('[serozoom] savePrefs failed:', e);
  }
}

function loadPrefs() {
  try {
    const p = JSON.parse(localStorage.getItem('serozoom.prefs') || '{}');
    // if (['vaccine', 'categorical', 'metadata'].includes(p.colorScheme)) {
    //   colorScheme = p.colorScheme;
    // }
    if (Number.isFinite(p.rollingWindow)) {
      rollingWindow = Math.min(10, Math.max(1, p.rollingWindow));
    }
    if (Number.isFinite(p.legendTopN)) {
      legendTopN = Math.min(100, Math.max(2, Math.round(p.legendTopN)));
    }
    if (p.othersColor) {
      othersColor = p.othersColor;
    }
    if (p.customColors && typeof p.customColors === 'object') {
      customColors = p.customColors;
    } else {
      customColors = { categorical: {}, metadata: {} };
    }
  } catch (e) {
    console.warn('[serozoom] loadPrefs failed:', e);
  }
}

/* ============================================================
   UPDATE
   ============================================================ */
function update() {
  if (!D) return;
  const vis = new Uint8Array(N);

  let modeMeta = null;   // null in absolute mode
  if (displayMode === 'absolute') {
    
    // cumulative count up to cur (existing behaviour)
    for (let i = 0; i < N; i++) {
      const yrs = D.nodes[i]._filteredYears || D.nodes[i]._allYears;
      const count = upperBound(yrs, cur);
      vis[i] = count > 0 ? 1 : 0;
      sizeArr[i] = count > 0 ? (0.07 + 0.06 * Math.sqrt(count)) : 0.0;
      labels[i].visible = count > 0;
      }
    } else {
    
    // rolling-window frequency
      const { counts, total, lo, hi } = computeWindow(cur, rollingWindow);
      modeMeta = { lo, hi, total };
      for (let i = 0; i < N; i++) {
        const freq = total > 0 ? counts[i] / total : 0;
        vis[i] = counts[i] > 0 ? 1 : 0;
        sizeArr[i] = counts[i] > 0 ? FREQ_SIZE(freq) : 0.0;
        labels[i].visible = counts[i] > 0;
      }
    }
  nodeGeom.attributes.size.needsUpdate = true;

  // colours (search highlight preserved)
  const q = searchQuery.toLowerCase();
  for (let i = 0; i < N; i++) {
    const c = new THREE.Color(colorForSerotype(D.nodes[i].id));
  //  const c = new THREE.Color(D.nodes[i].color);
    if (q) {
      const match = D.nodes[i].id.toLowerCase().includes(q);
      if (match) c.setRGB(1, 1, 1); else c.multiplyScalar(0.15);
    }
    colArr[i*3] = c.r; colArr[i*3+1] = c.g; colArr[i*3+2] = c.b;
  }
  nodeGeom.attributes.color.needsUpdate = true;

  const key = vis.join('');
  if (key !== lastVisKey) {
    const buf = [];
    for (const [a, b] of edgePairs) {
      if (vis[a] && vis[b]) {
        buf.push(
          posArr[a*3], posArr[a*3+1], posArr[a*3+2],
          posArr[b*3], posArr[b*3+1], posArr[b*3+2]);
      }
    }
    edgeGeom.setAttribute('position', new THREE.Float32BufferAttribute(buf, 3));
    edgeGeom.computeBoundingSphere();
    lastVisKey = key;
  }

  for (const el of edgeLabels) {
    el.label.visible = showGpscLabels && vis[el.s] === 1 && vis[el.t] === 1;
  }

  // label
  if (modeMeta) {
    document.getElementById('tlabel').textContent =
      `Year = ${cur.toFixed(2)}  ·  [${modeMeta.lo.toFixed(0)}–${modeMeta.hi.toFixed(0)}] (${rollingWindow}y)` +
      `  ·  n=${modeMeta.total}`;
  } else {
    document.getElementById('tlabel').textContent = 'Year = ' + cur.toFixed(2);
  }
  updatePies();
}

/* ============================================================
   DYNAMIC PIE NODES  (GPU point-sprite pies that follow the time slider)
   ============================================================ */
/* ---- GPU point-sprite pies ---- */
function segUpper(Y, s, e, x) { while (s < e) { const m = (s + e) >> 1; if (Y[m] <= x) s = m + 1; else e = m; } return s; }
function segLower(Y, s, e, x) { while (s < e) { const m = (s + e) >> 1; if (Y[m] <  x) s = m + 1; else e = m; } return s; }

function buildPieData() {
  pieDirty = false; pie = null;
  if (!D) return;
  const field = metadataField;

  // 1. Global tallies for the color palette
  const globalTally = {};
  for (let i = 0; i < N; i++) {
    for (const iso of D.nodes[i]._isolates) {
      const v = iso[field];
      if (v != null && v !== '') globalTally[String(v)] = (globalTally[String(v)] || 0) + 1;
    }
  }
  const sortedGlobal = Object.keys(globalTally).sort((a, b) => globalTally[b] - globalTally[a]);
  const valToIdx = new Map();
  sortedGlobal.forEach((v, i) => { if (i < 256) valToIdx.set(v, i); });

  // 2. Build the Texture (up to 256 colors)
  const palData = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    if (i < sortedGlobal.length) {
      const v = sortedGlobal[i];
      const hex = (customColors[field] && customColors[field][v]) 
                ? customColors[field][v] 
                : (i < legendTopN ? CATEGORICAL_PALETTE[i % CATEGORICAL_PALETTE.length] : othersColor);
      const c = new THREE.Color(hex);
      palData[i*4] = Math.floor(c.r * 255); 
      palData[i*4+1] = Math.floor(c.g * 255); 
      palData[i*4+2] = Math.floor(c.b * 255); 
      palData[i*4+3] = 255;
    } else {
      // This is the "Others" color
      const c = new THREE.Color(othersColor);
      palData[i*4] = Math.floor(c.r * 255); 
      palData[i*4+1] = Math.floor(c.g * 255); 
      palData[i*4+2] = Math.floor(c.b * 255); 
      palData[i*4+3] = 255;
    }
  }
  
  if (!nodeMat.uniforms.uPaletteTex) {
    nodeMat.uniforms.uPaletteTex = { value: null };
  }
  
  if (!nodeMat.uniforms.uPaletteTex.value) {
    const tex = new THREE.DataTexture(palData, 256, 1, THREE.RGBAFormat, THREE.UnsignedByteType);
    tex.needsUpdate = true;
    nodeMat.uniforms.uPaletteTex.value = tex;
  } else {
    nodeMat.uniforms.uPaletteTex.value.image.data.set(palData);
    nodeMat.uniforms.uPaletteTex.value.needsUpdate = true;
  }

  // 3. Process per node (Top 7 + Other = 8 slices)
  const nodeSlices = [];
  for (let i = 0; i < N; i++) {
    const localTally = {};
    for (const iso of D.nodes[i]._isolates) {
      const v = iso[field];
      if (v != null && v !== '' && Number.isFinite(+iso.year) && passesFilter(iso)) {
        localTally[v] = (localTally[v] || 0) + 1;
      }
    }
    const localSorted = Object.keys(localTally).sort((a, b) => localTally[b] - localTally[a]);
    const topKeys = localSorted.slice(0, PIE_K - 1);
    const hasOther = localSorted.length > PIE_K - 1;
    
    const sliceMap = {};
    const nodeData = { globalIndices: [], Ys: [] };
    
    topKeys.forEach(k => {
      const gIdx = valToIdx.get(k) ?? 255;
      sliceMap[k] = nodeData.globalIndices.length;
      nodeData.globalIndices.push(gIdx);
      nodeData.Ys.push([]);
    });
    if (hasOther) {
      sliceMap['__other__'] = nodeData.globalIndices.length;
      nodeData.globalIndices.push(255);
      nodeData.Ys.push([]);
    }

    for (const iso of D.nodes[i]._isolates) {
      const v = iso[field];
      if (v == null || v === '' || !Number.isFinite(+iso.year) || !passesFilter(iso)) continue;
      const key = sliceMap[v] !== undefined ? v : '__other__';
      nodeData.Ys[sliceMap[key]].push(+iso.year);
    }
    
    // CRITICAL: Sort years for the binary search in updatePies
    for (let k = 0; k < nodeData.Ys.length; k++) {
      nodeData.Ys[k].sort((a, b) => a - b);
    }
    
    nodeSlices.push(nodeData);
  }

  pie = { nodeSlices, globalKeys: sortedGlobal, lastKey: null };
}

const _pc = new Int32Array(PIE_K);
function updatePies() {
  if (nodeStyle !== 'pie' || !D || !nodeMat) return;
  if (pieDirty || !pie) { buildPieData(); }
  if (!pie) return;

  const freq = displayMode === 'frequency';
  const hi = cur, lo = Math.max(D.tMin, cur - rollingWindow);
  const q = searchQuery.toLowerCase();
  const key = (freq ? lo : 0) + '|' + hi + '|' + q + '|' + displayMode;
  if (key === pie.lastKey) return;
  pie.lastKey = key;

  const buf = pieBuf;
  for (let i = 0; i < N; i++) {
    const o = i * 16;
    const ns = pie.nodeSlices[i];
    let tot = 0;
    const counts = new Float32Array(8);
    
    // Calculate counts in the current window
    for (let k = 0; k < ns.Ys.length; k++) {
      const Ys = ns.Ys[k];
      let c = segUpper(Ys, 0, Ys.length, hi) - (freq ? segLower(Ys, 0, Ys.length, lo) : 0);
      counts[k] = c;
      tot += c;
    }

    if (tot === 0) {
      buf[o + 15] = 0; // State = 0 (hidden)
      continue;
    }

    // Write boundaries (pie0.xyzw, pie1.xyzw)
    let run = 0;
    for (let k = 0; k < 8; k++) {
      if (k < ns.Ys.length) run += counts[k];
      // Boundary is 1.0 if it's the last slice or empty
      const val = (k >= ns.Ys.length - 1) ? 1.0 : run / tot;
      if (k < 4) buf[o + k] = val;
      else buf[o + 4 + (k - 4)] = val;
    }

    // Write color indices (pie2.xyzw, pie3.xyz)
    for (let k = 0; k < 8; k++) {
      const gIdx = (k < ns.globalIndices.length) ? ns.globalIndices[k] : 255;
      if (k < 4) buf[o + 8 + k] = gIdx;
      else if (k < 7) buf[o + 12 + (k - 4)] = gIdx;
    }
    
    // Write state (pie3.w)
    buf[o + 15] = q ? (D.nodes[i].id.toLowerCase().includes(q) ? 3 : 2) : 1;
  }
  pieIB.needsUpdate = true;
}

function pieTipLines(i) {
  if (nodeStyle !== 'pie' || !pie || !pie.nodeSlices) return '';
  const ns = pie.nodeSlices[i];
  if (!ns) return '';
  
  const freq = displayMode === 'frequency';
  const hi = cur, lo = Math.max(D.tMin, cur - rollingWindow);
  const rows = [];
  
  for (let k = 0; k < ns.Ys.length; k++) {
    const Ys = ns.Ys[k];
    // Count how many isolates are in the current window
    let c = segUpper(Ys, 0, Ys.length, hi) - (freq ? segLower(Ys, 0, Ys.length, lo) : 0);
    if (c > 0) {
      const gIdx = ns.globalIndices[k];
      const label = (gIdx === 255 || !pie.globalKeys || !pie.globalKeys[gIdx]) ? 'Others' : pie.globalKeys[gIdx];
      rows.push([label, c]);
    }
  }
  
  rows.sort((a, b) => b[1] - a[1]);
  return rows.slice(0, 6).map(([n, c]) => '\n' + n + ': ' + c).join('');
}

function maybeDisablePieForLargeData() {
  const lbl = document.getElementById('pie-label');
  if (lbl) lbl.style.display = (D && colorScheme === 'metadata') ? '' : 'none';
}

function setNodeStyle(style) {
  nodeStyle = style;
  if (style === 'pie' && colorScheme !== 'metadata') {
    colorScheme = 'metadata';
    document.getElementById('color-scheme').value = 'metadata';
    document.getElementById('meta-field').style.display = '';
    updateLegend();
  }
  if (nodeMat) nodeMat.uniforms.uPie.value = (style === 'pie') ? 1 : 0;
    if (style !== 'pie' && D) {
    for (const n of D.nodes) {
      n._displayColor = colorForSerotype(n.id);
    }
  }
  pieDirty = true;
  update();
  savePrefs();
}

/* rgbOf helper — used by refreshPiePalette above */
function rgbOf(hex) {
  const c = new THREE.Color(hex);
  return [c.r, c.g, c.b];
}

/* ============================================================
   LEGEND
   ============================================================ */
function updateLegend() {
  if (!D) return;
  const active = isFilterActive();

  let filteredTotal = 0, visibleSerotypes = 0;
  for (const node of D.nodes) {
    const c = node._filteredTotal || 0;
    filteredTotal += c;
    if (c > 0) visibleSerotypes++;
  }
  const total = D._meta.totalIsolates;

  let status = '<div class="filter-status">';
  if (active) {
    status += '<span class="active">Filter active</span> &middot; ' +
      filteredTotal.toLocaleString() + ' / ' + total.toLocaleString() + ' isolates<br>';
  } else {
    status += '<span class="muted">No filter</span> &middot; ' +
      total.toLocaleString() + ' isolates<br>';
  }
  status += visibleSerotypes + ' / ' + D.nodes.length + ' serotypes visible';
  if (D.mode) {
    status += '<br><span class="muted" style="font-size:10px">' + escHtml(D.mode) + '</span>';
  }
  status += '</div>';

  const legendEl = document.getElementById('legend');

  // --- VACCINE MODE ---
  if (colorScheme === 'vaccine') {
    const scheme = VACCINE_SCHEMES[vaccineScheme] || VACCINE_SCHEMES['pcv13'];
    const counts = {};
    scheme.categories.forEach(c => counts[c.name] = 0);

    for (const node of D.nodes) {
      const c = node._filteredTotal || 0;
      if (c === 0) continue;
      const ser = node.id;
      
      let matched = false;
      for (const cat of scheme.categories) {
        if (cat.types.includes(ser)) {
          counts[cat.name] += c;
          matched = true;
          break;
        }
      }
      if (!matched) counts['Non-vaccine'] += c;
    }

    let rows = '';
    for (const cat of scheme.categories) {
      rows += `<div class="row"><span class="sw" style="background:${cat.color}"></span>` +
        `<span>${cat.name}</span><span class="count">${counts[cat.name]}</span></div>`;
    }

    const header = '<h3>Vaccine scheme</h3>' +
      '<select id="vaccine-scheme-select" style="width:100%;margin-bottom:8px;background:#1a222c;color:#cfd8e3;border:1px solid #2f3f4f;padding:4px;border-radius:6px;">' +
      Object.entries(VACCINE_SCHEMES).map(([k, v]) => 
        `<option value="${k}" ${k === vaccineScheme ? 'selected' : ''}>${v.label}</option>`
      ).join('') + '</select>';

    legendEl.innerHTML = header + rows + status;

    document.getElementById('vaccine-scheme-select').addEventListener('change', e => {
      vaccineScheme = e.target.value;
      savePrefs();
      applyFilter();
    });
    return;
  }

  // --- CATEGORICAL / METADATA MODE (Top 18 + Others) ---
  const field = (colorScheme === 'metadata') ? metadataField : 'serotype';

  const counts = {};
  for (const node of D.nodes) {
    for (const iso of (node._isolates || [])) {
      if (typeof passesFilter === 'function' && !passesFilter(iso)) continue;
      const v = iso[field];
      if (v == null || v === '') continue;
      const k = String(v);
      counts[k] = (counts[k] || 0) + 1;
    }
  }

  const sorted = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  const top18 = sorted.slice(0, legendTopN);
  const othersCount = sorted.slice(legendTopN).reduce((sum, [, c]) => sum + c, 0);

  let rows = '';
  for (const [val, cnt] of top18) {
    const color = globalColorMap[val] || othersColor;
    const swatch = '<input type="color" class="legend-color-picker" data-field="' +
      escHtml(field) + '" data-val="' + escHtml(val) + '" value="' + color +
      '" style="width:16px;height:16px;border:0;padding:0;background:transparent;cursor:pointer;border-radius:3px;flex-shrink:0;">';
    rows += '<div class="row">' + swatch + '<span>' + escHtml(val) +
      '</span><span class="count">' + cnt + '</span></div>';
  }

  if (othersCount > 0) {
    const othersSwatch = '<input type="color" class="legend-color-picker" data-field="' +
      escHtml(field) + '" data-val="__other__" value="' + othersColor +
      '" style="width:16px;height:16px;flex-shrink:0;">';
    rows += '<div class="row">' + othersSwatch +
      '<span>Others</span><span class="count">' + othersCount + '</span></div>';
  }

  const header =
    '<h3 style="display:flex;align-items:center;gap:8px">' +
    (colorScheme === 'metadata' ? escHtml(metadataField) : 'Serotype') +
    ' <span style="font-size:10px;opacity:.6;font-weight:400">top</span>' +
    ' <input id="legend-top-n" type="number" min="2" max="100" step="1" value="' + legendTopN +
      '" style="width:52px;background:#1a222c;border:1px solid #2f3f4f;color:#cfd8e3;padding:1px 4px;border-radius:4px;font-size:11px;">' +
    '</h3>';

  legendEl.innerHTML = header + rows + status;

  // Wire up inline color pickers
  legendEl.querySelectorAll('.legend-color-picker').forEach(input => {
    input.addEventListener('input', e => {
      const val = e.target.dataset.val;
      const hex = e.target.value;
      
      if (val === '__other__') {
        othersColor = hex;
      } else {
        if (!customColors[field]) customColors[field] = {};
        customColors[field][val] = hex;
      }
      
      savePrefs();
      rebuildColorMaps();
      updateNodeColors();
      
      // If in pie mode, force a texture rebuild so the new "Other" color updates instantly
      if (nodeStyle === 'pie') {
        pieDirty = true; 
        update(); 
      }
    });
  });
  const topNInput = document.getElementById('legend-top-n');
  if (topNInput) {
    const applyTopN = () => {
      const v = parseInt(topNInput.value, 10);
      if (!Number.isFinite(v)) return;
      const newN = Math.min(100, Math.max(2, v));
      if (newN === legendTopN) return;
      
      legendTopN = newN;
      savePrefs();
      rebuildColorMaps();
      updateNodeColors();
      updateLegend();
      
      // Force pie charts to rebuild with the new color map
      if (nodeStyle === 'pie') { 
        pieDirty = true; 
        update(); 
      }
    };
    topNInput.addEventListener('change', applyTopN);
    topNInput.addEventListener('keydown', e => { if (e.key === 'Enter') applyTopN(); });
  }
}

/* ============================================================
   FILTER PANEL
   ============================================================ */
function populateFilterPanel() {
  const catsEl = document.getElementById('filter-categories');
  catsEl.innerHTML = '';
  filter = { cats: {}, ageMin: D._meta.minAge, ageMax: D._meta.maxAge };

  const mfEl = document.getElementById('meta-field');
  mfEl.innerHTML = FILTER_CATEGORIES
    .filter(c => (D._meta.categories[c.key] || []).length > 1)
    .map(c => '<option value="' + c.key + '">' + escHtml(c.label) + '</option>')
    .join('');
  mfEl.value = metadataField;
  // If the default 'region' field isn't available for this dataset,
  // fall back to the first available metadata field.
  if (mfEl.value !== metadataField) {
    metadataField = mfEl.options.length ? mfEl.options[0].value : metadataField;
    mfEl.value = metadataField;
  }

  for (const cat of FILTER_CATEGORIES) {
    const values = D._meta.categories[cat.key] || [];
    filter.cats[cat.key] = null;

    const el = document.createElement('div');
    el.className = 'cat collapsed';
    el.dataset.cat = cat.key;

    const cntNote = values.length === 0
      ? '<div class="note">No data for this field.</div>'
      : '';

    el.innerHTML =
      `<div class="cat-title">${escHtml(cat.label)} <span class="cnt">(${values.length})</span></div>` +
      `<div class="cat-body">${cntNote}` +
      (values.length === 0 ? '' :
        `<label><input type="checkbox" data-cat="${cat.key}" data-val="__all__" checked> <em>All</em></label>` +
        values.map(v =>
          `<label><input type="checkbox" data-cat="${cat.key}" data-val="${escHtml(v)}" checked> ${escHtml(v)}</label>`
        ).join('')
      ) +
      '</div>';

    catsEl.appendChild(el);
    el.querySelector('.cat-title').addEventListener('click', () => el.classList.toggle('collapsed'));
    el.querySelectorAll('input[type=checkbox]').forEach(cb => {
      cb.addEventListener('change', onCategoryChange);
    });
  }

  const ageBody = document.getElementById('filter-age-body');
  if (!D._meta.hasAge) {
    ageBody.innerHTML = '<div class="note">No age metadata in this dataset. Use the "Meta" button or reload the tree from a .treefile + metadata.</div>';
  } else {
    ageBody.innerHTML =
      `<div class="age-row">
         <input type="number" id="age-min" min="${D._meta.minAge}" max="${D._meta.maxAge}"
                step="0.1" value="${D._meta.minAge}"> –
         <input type="number" id="age-max" min="${D._meta.minAge}" max="${D._meta.maxAge}"
                step="0.1" value="${D._meta.maxAge}">
       </div>` +
      `<div class="note">Derived from Age_years, Age_months / 12, or Age_days / 365.25.</div>`;
    document.getElementById('age-min').addEventListener('input', onAgeChange);
    document.getElementById('age-max').addEventListener('input', onAgeChange);
  }

  document.getElementById('filter-age-cat').classList.remove('collapsed');
  updateMetadataStatus();
}

function onCategoryChange(e) {
  const cat = e.target.dataset.cat;
  const val = e.target.dataset.val;
  const catEl = document.querySelector(`[data-cat="${cat}"]`).closest('.cat');
  const allCb = catEl.querySelector(`input[data-cat="${cat}"][data-val="__all__"]`);
  const items = Array.from(catEl.querySelectorAll(`input[data-cat="${cat}"]:not([data-val="__all__"])`));

  if (val === '__all__') {
    const checked = e.target.checked;
    items.forEach(cb => { cb.checked = checked; cb.disabled = checked; });
    if (checked) { filter.cats[cat] = null; applyFilter(); return; }
  } else {
    allCb.checked = false;
  }

  const sel = new Set();
  let anyUnchecked = false;
  items.forEach(cb => {
    cb.disabled = false;
    if (cb.checked) sel.add(cb.dataset.val);
    else anyUnchecked = true;
  });
  filter.cats[cat] = anyUnchecked ? sel : null;
  if (!anyUnchecked) allCb.checked = true;
  applyFilter();
}

function onAgeChange() {
  const aMin = document.getElementById('age-min');
  const aMax = document.getElementById('age-max');
  if (!aMin || !aMax) return;
  let a = parseFloat(aMin.value); let b = parseFloat(aMax.value);
  if (!Number.isFinite(a)) a = D._meta.minAge;
  if (!Number.isFinite(b)) b = D._meta.maxAge;
  if (a > b) { const t = a; a = b; b = t; }
  filter.ageMin = a; filter.ageMax = b;
  applyFilter();
}

function updateFilterStatus() {
  const el  = document.getElementById('filter-status-msg');
  const btn = document.getElementById('filter-btn');
  if (!D) return;
  let filtered = 0;
  for (const node of D.nodes) filtered += node._filteredTotal || 0;
  if (isFilterActive()) {
    el.innerHTML = `<span style="color:#2ea043;font-weight:600">Filtered</span>: ` +
      `${filtered.toLocaleString()} / ${D._meta.totalIsolates.toLocaleString()} isolates remain.`;
    btn.classList.add('active');
    btn.textContent = `\u2630 Filter (${filtered.toLocaleString()})`;
  } else {
    el.textContent = '';
    btn.classList.remove('active');
    btn.textContent = '\u2630 Filter';
  }
}

function updateMetadataStatus() {
  const el = document.getElementById('metadata-status-msg');
  if (!D) { el.textContent = ''; el.className = 'meta-status'; return; }

  if (!cachedMetadata) {
    el.className = 'meta-status';
    el.innerHTML =
      'Metadata: <em>none loaded</em>.<br>' +
      'Use the <strong>&#128203; Meta</strong> button to attach (joins by Public_name / Sample_name / ERR / ERS).';
    return;
  }

  const idCols = Object.keys(cachedMetadata.idCols || {});
  const idColNote = idCols.length
    ? `ID cols: <strong>${idCols.join(', ')}</strong>`
    : '<em>no ID columns detected</em>';

  const s = lastLinkStats;
  if (!s) {
    el.className = 'meta-status warn';
    el.innerHTML =
      `Metadata cached: <em>${escHtml(cachedMetadata.sourceName)}</em><br>${idColNote}<br>` +
      `Load a tree to link.`;
    return;
  }

  if (s.matched === 0) {
    el.className = 'meta-status err';
    const diag = diagnoseIsolates();
    const diagHtml = `
        <details style="margin-top:6px">
        <summary style="cursor:pointer;font-size:10px;opacity:.7">diagnostic ▸</summary>
        <div style="font-size:10px;margin-top:4px;line-height:1.5">
            Isolate keys: <code>${escHtml((diag.keys || []).join(', ')) || '(none)'}</code><br>
            ID fields present: <code>${escHtml((diag.present || []).join(', ')) || 'NONE'}</code><br>
            First sample: <code>${escHtml(diag.sample || '(empty)')}</code><br>
            First public_name: <code>${escHtml(diag.public_name || '(empty)')}</code>
        </div>
        </details>`;
    if (!isolatesHaveIds()) {
        el.innerHTML =
        `Metadata: <em>${escHtml(s.sourceName || 'file')}</em><br>${idColNote}<br>` +
        `<strong>0/${s.total}</strong> linked.<br>` +
        `<strong>The current tree isolates have no ID fields.</strong><br>` +
        `Fix: re-run <code>render_graph.py</code> with the isolates patch, ` +
        `or load your <code>core.treefile</code> with the &#128193; <strong>Tree</strong> button.` +
        diagHtml;
    } else {
        el.innerHTML =
        `Metadata: <em>${escHtml(s.sourceName || 'file')}</em><br>${idColNote}<br>` +
        `<strong>0/${s.total}</strong> linked.<br>` +
        `Tree isolates have IDs but none matched — check format / column names.` +
        diagHtml;
    }
    return;
    }

  el.className = 'meta-status ok';
  el.innerHTML =
    `Metadata: <em>${escHtml(s.sourceName || 'file')}</em><br>` +
    `${idColNote}<br>` +
    `<strong>${s.matched}/${s.total}</strong> isolates linked` +
    (s.fuzzy ? ` · ${s.fuzzy} via fuzzy prefix` : '');
}

document.getElementById('filter-reset').addEventListener('click', () => {
  if (!D) return;
  populateFilterPanel();
  applyFilter();
});

/* ============================================================
   BUILD GRAPH
   ============================================================ */
function buildGraph(rawData) {
  if (points) { scene.remove(points); points.geometry.dispose(); points.material.dispose(); points = null; }
  for (const l of labels) scene.remove(l);
  labels = [];
  if (edgeLines) { scene.remove(edgeLines); edgeLines.geometry.dispose(); edgeLines.material.dispose(); edgeLines = null; }
  for (const el of edgeLabels) scene.remove(el.label);
  edgeLabels = [];

  D = normalizeData(rawData);
  N = D.nodes.length;

  if (cachedMetadata) {
    const stats = linkMetadataToIsolates();
    console.log('[metadata] auto-linked on tree load:', stats);
  } else {
    lastLinkStats = null;
  }

  posArr  = new Float32Array(N * 3);
  colArr  = new Float32Array(N * 3);
  sizeArr = new Float32Array(N);

  for (let i = 0; i < N; i++) {
    const n = D.nodes[i];
    posArr[i*3] = n.x; posArr[i*3+1] = n.y; posArr[i*3+2] = n.z;
    const c = new THREE.Color(colorForSerotype(n.id));
    colArr[i*3] = c.r; colArr[i*3+1] = c.g; colArr[i*3+2] = c.b;
  }

  nodeGeom = new THREE.BufferGeometry();
  nodeGeom.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
  nodeGeom.setAttribute('color',    new THREE.BufferAttribute(colArr, 3));
  nodeGeom.setAttribute('size',     new THREE.BufferAttribute(sizeArr, 1));

  nodeMat = new THREE.ShaderMaterial({
    uniforms: {
      uScale:     { value: innerHeight * 0.5 * maxDpr },
      uSizeBoost: { value: parseFloat(document.getElementById('size').value) },
      uPie:       { value: nodeStyle === 'pie' ? 1 : 0 },
      uPieMinPx:  { value: PIE_MIN_PX },
      uPaletteTex:{ value: null }
    },
    vertexShader: `
      attribute float size; attribute vec3 color;
      attribute vec4 pie0; attribute vec4 pie1; attribute vec4 pie2; attribute vec4 pie3;
      varying vec3 vColor; varying vec4 vP0; varying vec4 vP1; varying vec4 vP2; varying vec4 vP3; varying float vPx;
      uniform float uScale; uniform float uSizeBoost;
      void main() {
        vColor = color; vP0 = pie0; vP1 = pie1; vP2 = pie2; vP3 = pie3;
        if (size <= 0.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; vPx = 0.0; return; }
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        float ps = size * uSizeBoost * uScale / -mv.z;
        vPx = ps;
        gl_PointSize = ps;
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: `
      varying vec3 vColor; varying vec4 vP0; varying vec4 vP1; varying vec4 vP2; varying vec4 vP3; varying float vPx;
      uniform float uPie; uniform float uPieMinPx;
      uniform sampler2D uPaletteTex;
      void main() {
        vec2 c = 2.0 * gl_PointCoord - 1.0;
        float r2 = dot(c, c);
        if (r2 > 1.0) discard;
        float a = 1.0 - smoothstep(0.82, 1.0, r2);
        vec3 col = vColor;
        
        if (uPie > 0.5 && vP3.w > 0.5 && vPx >= uPieMinPx) {
          float t = fract(atan(c.x, -c.y) / 6.28318530718);
          float idx = step(vP0.x, t) + step(vP0.y, t) + step(vP0.z, t) + step(vP0.w, t)
                    + step(vP1.x, t) + step(vP1.y, t) + step(vP1.z, t) + step(vP1.w, t);
          
          float colIdx = 255.0;
          if (idx == 0.0) colIdx = vP2.x;
          else if (idx == 1.0) colIdx = vP2.y;
          else if (idx == 2.0) colIdx = vP2.z;
          else if (idx == 3.0) colIdx = vP2.w;
          else if (idx == 4.0) colIdx = vP3.x;
          else if (idx == 5.0) colIdx = vP3.y;
          else if (idx == 6.0) colIdx = vP3.z;
          // idx == 7 implicitly falls through to 255.0 (Others)
          
          // Lookup color from the 256-pixel texture
          col = texture2D(uPaletteTex, vec2((colIdx + 0.5) / 256.0, 0.5)).rgb;
          
          if (vP3.w > 2.5) col = vec3(1.0);
          else if (vP3.w > 1.5) col *= 0.15;
        }
        gl_FragColor = vec4(col, a);
        #include <colorspace_fragment>
      }`,
    transparent: true, depthWrite: false,
  });
  points = new THREE.Points(nodeGeom, nodeMat);
  scene.add(points);

  // In buildGraph(), change the buffer size from N * 12 to N * 16 (4 vec4s instead of 3)
  pieBuf = new Float32Array(N * 16);
  pieIB  = new THREE.InterleavedBuffer(pieBuf, 16);
  nodeGeom.setAttribute('pie0', new THREE.InterleavedBufferAttribute(pieIB, 4, 0, false));
  nodeGeom.setAttribute('pie1', new THREE.InterleavedBufferAttribute(pieIB, 4, 4, false));
  nodeGeom.setAttribute('pie2', new THREE.InterleavedBufferAttribute(pieIB, 4, 8, false));
  nodeGeom.setAttribute('pie3', new THREE.InterleavedBufferAttribute(pieIB, 4, 12, false));

  for (let i = 0; i < N; i++) {
    const spanEl = document.createElement('span');
    spanEl.className = 'node-label';
    spanEl.textContent = D.nodes[i].id;
    const wrap = document.createElement('div');
    wrap.style.cssText = 'position:relative;width:0;height:0;pointer-events:none;';
    wrap.appendChild(spanEl);
    const label = new CSS2DObject(wrap);
    label.position.set(D.nodes[i].x, D.nodes[i].y, D.nodes[i].z);
    label.center.set(0, 0.5);
    scene.add(label);
    labels[i] = label;
  }

  edgePairs = D.links.map(l => [l.s, l.t]);
  edgeGeom = new THREE.BufferGeometry();
  edgeGeom.setAttribute('position', new THREE.Float32BufferAttribute([], 3));
  edgeLines = new THREE.LineSegments(edgeGeom, new THREE.LineBasicMaterial({
    color: 0x8aa0b5, transparent: true, opacity: 0.28
  }));
  scene.add(edgeLines);

  for (let e = 0; e < D.links.length; e++) {
    const link = D.links[e];
    const hub = link.labelled_gpscs || [];
    if (hub.length === 0) continue;
    const txt = 'GPSC' + hub.join(',');
    const a = D.nodes[link.s], b = D.nodes[link.t];
    if (!a || !b) continue;
    const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2, mz = (a.z + b.z) / 2;
    const spanEl = document.createElement('span');
    spanEl.className = 'edge-label';
    spanEl.textContent = txt;
    const wrap = document.createElement('div');
    wrap.style.cssText = 'position:relative;width:0;height:0;pointer-events:none;';
    wrap.appendChild(spanEl);
    const label = new CSS2DObject(wrap);
    label.position.set(mx, my, mz);
    label.center.set(0.5, 0.5);
    scene.add(label);
    edgeLabels.push({ label, s: link.s, t: link.t });
  }

  fitCameraToBounds();

  timeSpan = Math.max(D.tMax - D.tMin, 1e-9);
  renderSizeLegend();
  cur = D.tMax;
  playing = false;
  playBtn.innerHTML = '\u25B6 Play';
  timeEl.min = D.tMin; timeEl.max = D.tMax; timeEl.step = timeSpan / 500; timeEl.value = cur;

  populateFilterPanel();
  applyFilter();

  // (the node guard already lives inside maybeDisablePieForLargeData)
  maybeDisablePieForLargeData();

  // document.getElementById('mode').textContent = D.mode || '';
  update();
  updateScaleBar();
  updateSizeLegend();
  maybeDisablePieForLargeData();
}

/* ============================================================
   PIE NODES
   Requires from elsewhere:
     D, N, sizeArr, points, scene, filter, FILTER_CATEGORIES,
     ageInYears, metadataField, colorScheme, CATEGORICAL_PALETTE,
     hashString, VT_SEROTYPES, savePrefs, update, showHint
   ============================================================ */

/* ---- shared filter predicate (used by applyFilter AND buildPieGeometry) ---- */
function passesFilter(iso) {
  if (!D) return true;
  // Categories
  for (let c = 0; c < FILTER_CATEGORIES.length; c++) {
    const cat = FILTER_CATEGORIES[c];
    const sel = filter.cats[cat.key];
    if (sel !== null && sel !== undefined) {
      const v = iso[cat.key];
      if (v == null || !sel.has(String(v))) return false;
    }
  }
  // Age
  if (D._meta && D._meta.hasAge) {
    const active = (filter.ageMin > D._meta.minAge) || (filter.ageMax < D._meta.maxAge);
    if (active) {
      const a = ageInYears(iso);
      if (a == null || a < filter.ageMin || a > filter.ageMax) return false;
    }
  }
  return true;
}

/* ---- categories across all nodes (deterministic slice order) ---- */
function pieCategoriesFor(field) {
  const all = new Set();
  for (let ni = 0; ni < D.nodes.length; ni++) {
    const isos = D.nodes[ni]._isolates || [];
    for (let ii = 0; ii < isos.length; ii++) {
      const v = isos[ii][field];
      if (v != null && v !== '') all.add(String(v));
    }
  }
  return Array.from(all).sort();
}

const _v = new THREE.Vector3();
function updateLabelLOD() {
  for (let i = 0; i < N; i++) {
    _v.set(D.nodes[i].x, D.nodes[i].y, D.nodes[i].z).project(camera);
    // Calculate node size in pixels
    const px = Math.abs(_v.z) < 1 ? (sizeArr[i] * nodeMat.uniforms.uSizeBoost.value *
                                      (innerHeight * 0.5 * maxDpr)) / _v.z : 0;
    // Hide label if the node is small or if it has no isolates in the current window
    labels[i].visible = (px >= 18) && (sizeArr[i] > 0);
  }
}

function fitCameraToBounds() {
  if (!D || !D.nodes.length) return;
  const box = new THREE.Box3();
  for (const n of D.nodes) box.expandByPoint(new THREE.Vector3(n.x, n.y, n.z));
  if (box.isEmpty()) return;
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const maxDim = Math.max(size.x, size.y, size.z, 1);
  const dist = maxDim * 2.2;
  camera.position.set(center.x + dist * 0.6, center.y + dist * 0.5, center.z + dist * 0.8);
  controls.target.copy(center);
  controls.update();
}

function refreshPositions() {
  for (let i = 0; i < N; i++) {
    const n = D.nodes[i];
    posArr[i*3]   = n.x;
    posArr[i*3+1] = n.y;
    posArr[i*3+2] = n.z;
    labels[i].position.set(n.x, n.y, n.z);
  }
  nodeGeom.attributes.position.needsUpdate = true;
  nodeGeom.computeBoundingSphere();
  for (const el of edgeLabels) {
    const a = D.nodes[el.s], b = D.nodes[el.t];
    el.label.position.set((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2);
  }
  lastVisKey = null;
  update();
}

/* ============================================================
   DOM REFS
   ============================================================ */
const timeEl     = document.getElementById('time');
const sizeEl     = document.getElementById('size');
const speedEl    = document.getElementById('speed');
const searchEl   = document.getElementById('search');
const gpscToggle = document.getElementById('gpsc-toggle');
const playBtn    = document.getElementById('play');
const tip        = document.getElementById('tip');
const panelsEl   = document.getElementById('panels');
const hintEl     = document.getElementById('hint');
const uiEl       = document.getElementById('ui');
const filterPanelEl = document.getElementById('filter-panel');
const scaleBarEl = document.getElementById('scalebar');
const scaleLineEl = document.getElementById('scale-bar-line');
const scaleLabelEl = document.getElementById('scale-bar-label');
const menuToggleBtn = document.getElementById('menu-toggle');
const rotateBtn = document.getElementById('rotate-btn');

// Apply saved preferences to state + UI
loadPrefs();
document.getElementById('freq-toggle').addEventListener('change', e => {
  displayMode = e.target.checked ? 'frequency' : 'absolute';
  document.getElementById('window-label').style.display = e.target.checked ? '' : 'none';
  renderSizeLegend();
  update();
  savePrefs();
});

document.getElementById('window-label').style.display = (displayMode === 'frequency') ? '' : 'none';
document.getElementById('window').value         = rollingWindow;
document.getElementById('window-val').textContent = rollingWindow + 'y';
document.getElementById('window').addEventListener('input', e => {
  rollingWindow = Math.min(10, Math.max(1, parseInt(e.target.value, 10) || 1));
  document.getElementById('window-val').textContent = rollingWindow + 'y';
  if (displayMode === 'frequency') update();
  savePrefs();
});
document.getElementById('pie-toggle').addEventListener('change', e => {
  setNodeStyle(e.target.checked ? 'pie' : 'solid');
});

document.getElementById('color-scheme').addEventListener('change', e => {
  colorScheme = e.target.value;

  // show/hide the metadata-field dropdown
  document.getElementById('meta-field').style.display =
    (colorScheme === 'metadata') ? '' : 'none';

  // show/hide the pie-chart checkbox (depends on colorScheme too)
  maybeDisablePieForLargeData();

  // leaving metadata mode must drop out of pie rendering
  if (colorScheme !== 'metadata' && nodeStyle === 'pie') {
    setNodeStyle('solid');
    const pt = document.getElementById('pie-toggle');
    if (pt) pt.checked = false;
  }
  rebuildColorMaps();
  applyFilter();
  savePrefs();
});

document.getElementById('meta-field').addEventListener('change', e => {
  metadataField = e.target.value;
  Object.keys(META_PALETTE_MAP).forEach(k => delete META_PALETTE_MAP[k]);
  rebuildColorMaps();
  applyFilter();      // recomputes _dominantMeta and _displayColor
  savePrefs();
});

// Wrap the attachment in a null check
const colorMapElement = document.getElementById('colour-by');
if (colorMapElement) {
    colorMapElement.addEventListener('change', rebuildColorMaps);
} else {
    console.warn("Element 'colour-by' not found at runtime.");
}


/* ============================================================
   DYNAMIC SIZE LEGEND
   ============================================================ */

const sizeLegendEl = document.getElementById('size-legend');
let sizeDots = [];
let _legendDepth = 0, _legendBoost = 0;

function renderSizeLegend() {
  const isFreq = displayMode === 'frequency';
  const stops = isFreq ? FREQ_STOPS : ABS_STOPS;
  const title = isFreq ? 'Frequency' : 'Isolates (n)';
  sizeLegendEl.innerHTML =
    `<h3>${title}</h3>` +
    stops.map(v => {
      const label = isFreq ? (v * 100).toFixed(0) + '%' : String(v);
      return `<div class="row"><span class="dot" data-count="${v}"></span><span>${label}</span></div>`;
    }).join('');
  sizeDots = Array.from(sizeLegendEl.querySelectorAll('.dot'));
  _legendDepth = -1; _legendBoost = -1;    // force refresh
  updateSizeLegend();
}


function updateSizeLegend() {
  if (!nodeMat) return;
  const depth = camera.position.distanceTo(controls.target);
  if (depth <= 0) return;
  const boost = nodeMat.uniforms.uSizeBoost.value;
  if (Math.abs(depth - _legendDepth) < 0.01 &&
      Math.abs(boost - _legendBoost) < 0.001) return;
  _legendDepth = depth;
  _legendBoost = boost;
  const pxPerWorld = (innerHeight * 0.5) / depth;
  const isFreq = displayMode === 'frequency';
  for (const dot of sizeDots) {
    const v = parseFloat(dot.dataset.count);
    const size = isFreq
      ? FREQ_SIZE(v) : ABS_SIZE(v);
    let px = size * boost * pxPerWorld;
    px = Math.max(3, Math.min(100, px));
    dot.style.width  = px.toFixed(1) + 'px';
    dot.style.height = px.toFixed(1) + 'px';
  }
}

/* ============================================================
   DYNAMIC SCALE BAR
   ============================================================ */
function updateScaleBar() {
  const depth = camera.position.distanceTo(controls.target);
  if (depth <= 0) return;
  const worldPerPx = (2 * depth * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5))) / innerHeight;
  const targetPx = Math.min(160, Math.max(90, innerWidth * 0.18));
  const raw = targetPx * worldPerPx;
  const pow = Math.pow(10, Math.floor(Math.log10(raw)));
  const candidates = [1, 2, 5, 10].map(m => m * pow);
  let nice = candidates[0], bestScore = Infinity;
  for (const c of candidates) {
    const w = c / worldPerPx;
    const score = Math.abs(w - targetPx);
    if (score < bestScore) { bestScore = score; nice = c; }
  }
  const px = nice / worldPerPx;
  scaleLineEl.style.width = px.toFixed(1) + 'px';
  const decimals = nice >= 10 ? 0 : nice >= 1 ? 1 : 2;
  scaleLabelEl.textContent = nice.toFixed(decimals) + ' MDS units';
}
let _scaleBarRaf = 0;
function positionScaleBar() {
  if (_scaleBarRaf) return;
  _scaleBarRaf = requestAnimationFrame(() => {
    _scaleBarRaf = 0;
    const r = uiEl.getBoundingClientRect();
    const gap = innerHeight - r.top + 14;
    scaleBarEl.style.bottom = Math.max(14, Math.round(gap)) + 'px';
    // On mobile, if the UI now covers >45% of the viewport,
    // fade the scale bar so it doesn't dominate
    const uiH = r.height;
    scaleBarEl.style.opacity = (uiH > innerHeight * 0.45) ? '0.35' : '';
  });
}

/* ============================================================
   UI EVENTS
   ============================================================ */
document.getElementById('legend-toggle').addEventListener('click', () => {
  panelsEl.classList.toggle('open');
  positionScaleBar();
});
document.getElementById('filter-btn').addEventListener('click', () => {
  filterPanelEl.classList.toggle('open');
  positionScaleBar();
});

// Mobile menu toggle
menuToggleBtn.addEventListener('click', () => {
  uiEl.classList.toggle('advanced-open');
  positionScaleBar();
});

// Auto-rotate toggle
rotateBtn.addEventListener('click', () => {
  controls.autoRotate = !controls.autoRotate;
  controls.autoRotateSpeed = 2.0;
  rotateBtn.classList.toggle('active', controls.autoRotate);
  rotateBtn.innerHTML = controls.autoRotate ? '&#9208; Stop' : '&#8635; Rotate';
});

timeEl.addEventListener('input', e => { cur = parseFloat(e.target.value); update(); });
sizeEl.addEventListener('input', e => {
  const boost = parseFloat(e.target.value);
  if (nodeMat) nodeMat.uniforms.uSizeBoost.value = boost;
  _legendBoost = -1;
  updateSizeLegend();
});
speedEl.addEventListener('input', e => { speedMultiplier = parseFloat(e.target.value); });
searchEl.addEventListener('input', e => { searchQuery = e.target.value.trim(); update(); });
gpscToggle.addEventListener('change', e => { showGpscLabels = e.target.checked; update(); });
document.getElementById('mds-toggle').addEventListener('change', e => {
  MDS_METHOD = e.target.checked ? 'smacof' : 'classical';
  if (D && cachedTreeText) {
    try { buildGraph(buildGraphFromTree(cachedTreeText, cachedMetadata)); }
    catch (err) { showHint('MDS switch failed:\n' + err.message, true); }
  }
});
playBtn.addEventListener('click', () => {
  if (!D) return;
  if (!playing && cur >= D.tMax - 1e-9) cur = D.tMin;
  playing = !playing;
  playBtn.innerHTML = playing ? '&#10074;&#10074; Pause' : '&#9654; Play';
});

/* ============================================================
   FILE HELPERS
   ============================================================ */
function parseDelimited(text) {
  const firstLine = text.split(/\r?\n/)[0] || '';
  const delim = firstLine.includes('\t') ? '\t' : ',';
  return text.split(/\r?\n/).filter(l => l.trim())
    .map(line => line.split(delim).map(cell => cell.trim()));
}

function tryParseJson(text) {
  try { return JSON.parse(text); } catch {}
  const start = text.indexOf('{');
  const end   = text.lastIndexOf('}');
  if (start < 0 || end <= start) throw new Error('No JSON object found in file');
  return JSON.parse(text.slice(start, end + 1));
}

/* ============================================================
   LOAD TREE — accepts JSON, Newick, Nexus, .treefile
   ============================================================ */
document.getElementById('load-file').addEventListener('change', async e => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  try {
    const text = await file.text();
    let result;
    let isTree = false;

    // Try JSON first
    if (/^\s*\{/.test(text) || text.indexOf('"nodes"') >= 0) {
      try {
        const raw = tryParseJson(text);
        buildGraph(raw);
        result = { mode: 'json' };
        if (D && D.isolates && D.isolates.length && !isolatesHaveIds()) {
            const diag = diagnoseIsolates();
            console.warn('[load] JSON payload isolates lack IDs. First isolate:', diag);
            showHint(
                `Loaded ${file.name} — ${diag.n} isolates.\n` +
                `⚠ Payload has no ID fields (keys: ${diag.keys.join(', ')}).\n\n` +
                `The Python script did not embed the isolates array.\n` +
                `Either (a) fix HTML_TEMPLATE's data placeholder and regenerate, or\n` +
                `(b) upload metadata, then upload your core.treefile (📁 Tree).`,
                true
            );
            }
        } catch (jsonErr) {
            isTree = true;
            }
        } else {
        isTree = true;
        }

    if (isTree) {
      if (!looksLikeTree(text)) {
        throw new Error(
          'Unrecognized file. Expected JSON ({...,"nodes":[...]}), Newick ((...);), Nexus (#NEXUS ...), or a .treefile.'
        );
      }
      const payload = buildGraphFromTree(text, cachedMetadata);
      cachedTreeText = text;
      cachedMatrixText = null;
      buildGraph(payload);
      result = { mode: 'tree', stats: payload._treeStats };
    }

    // Composed status hint
    let msg = `Loaded: ${file.name}`;
    if (isTree && result.stats) {
      msg += `\nTree: ${result.stats.leaves} leaves · ${result.stats.matched} matched metadata · ${result.stats.serotypes} serotypes`;
    }
    if (cachedMetadata) {
      const s = lastLinkStats;
      if (s && s.matched > 0 && result.mode === 'json') {
        msg += `\nMetadata linked: ${s.matched}/${s.total} isolates` + (s.fuzzy ? ` (${s.fuzzy} fuzzy)` : '');
      }
    }
    showHint(msg, false);
  } catch (err) {
    console.error(err);
    showHint('Could not load tree:\n' + err.message, true);
  }
  e.target.value = '';
});

/* ============================================================
   LOAD MATRIX (auto-detects distance vs allele)
   ============================================================ */
document.getElementById('load-matrix').addEventListener('change', async e => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  try {
    const text = await file.text();
    const parsed = parseMatrixGeneric(text);
    const { labels, type } = parsed;

    // Check if matrix is already at the node/serotype level
    let isNodeLevel = false;
    if (D && D.nodes.length > 0) {
      const nodeIds = new Set(D.nodes.map(n => n.id));
      const matchCount = labels.filter(l => nodeIds.has(l)).length;
      if (matchCount > labels.length * 0.5) {
        isNodeLevel = true;
      }
    }

    if (isNodeLevel) {
      // Apply directly to nodes
      const nodeIndex = new Map(D.nodes.map((n, i) => [n.id, i]));
      const keepIdx = [], keepNodes = [];
      for (let i = 0; i < labels.length; i++) {
        if (nodeIndex.has(labels[i])) {
          keepIdx.push(i);
          keepNodes.push(nodeIndex.get(labels[i]));
        }
      }
      if (keepNodes.length < 2) throw new Error(`Only ${keepNodes.length} labels matched existing serotypes.`);

      let distMat = parsed.matrix;
      if (type === 'allele') {
         distMat = jaccardDistance(parsed.labels, parsed.matrix);
      }

      const n = keepNodes.length;
      const sub = Array.from({ length: n }, (_, i) =>
        Array.from({ length: n }, (_, j) => distMat[keepIdx[i]][keepIdx[j]]));
      const coords = computeMDS(sub);
      for (let k = 0; k < n; k++) {
        const ni = keepNodes[k];
        D.nodes[ni].x = coords[k][0];
        D.nodes[ni].y = coords[k][1];
        D.nodes[ni].z = coords[k][2];
      }
      refreshPositions();
      fitCameraToBounds();
      showHint(`Matrix applied directly to existing nodes (${n}/${labels.length} matched): ${file.name}`, false);
    } else {
      // Treat as sample-level matrix, needs metadata
      if (!cachedMetadata) {
        throw new Error('Matrix appears to be at the sample level (labels do not match serotypes). Please upload metadata first.');
        }

      let leafDist;
      let modeName = '';
      if (type === 'distance') {
        leafDist = parsed.matrix;
        modeName = 'distance';
      } else {
        leafDist = jaccardDistance(labels, parsed.matrix);
        modeName = 'jaccard';
      }
      const payload = buildGraphFromDistances(labels, leafDist, cachedMetadata, modeName);
      buildGraph(payload);
      
      cachedMatrixText = text;
      cachedTreeText = null;
      
      showHint(`Matrix loaded (${type}): ${labels.length} samples · ${payload._treeStats.matched} matched metadata · ${payload._treeStats.serotypes} serotypes`, false);
    }
  } catch (err) {
    showHint('Could not load matrix:\n' + err.message, true);
  }
  e.target.value = '';
});

/* ============================================================
   LOAD METADATA
   ============================================================ */
document.getElementById('load-metadata').addEventListener('change', async e => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  try {
    const text = await file.text();
    const rows = parseDelimited(text);
    if (rows.length < 2) throw new Error('Metadata file has no data rows');
    const header = rows[0];
    const idCols = detectIdColumns(header);
    if (Object.keys(idCols).length === 0) {
      throw new Error(
        'No ID columns detected. Looked for: Public_name / Sample_name / ERR / ERS ' +
        '(and aliases like Isolate, sample, Run_accession, BioSample).'
      );
    }

    cachedMetadata = { header, rows, idCols, sourceName: file.name };

    // If a tree was previously loaded from a .treefile, re-build from tree+metadata
    if (cachedTreeText) {
      try {
        const payload = buildGraphFromTree(cachedTreeText, cachedMetadata);
        buildGraph(payload);
        showHint(
          `Metadata applied to tree.\n` +
          `${payload._treeStats.matched}/${payload._treeStats.leaves} leaves matched · ` +
          `${payload._treeStats.serotypes} serotypes`,
          false
        );
      } catch (err) {
        showHint('Metadata cached, but tree rebuild failed:\n' + err.message, true);
        updateMetadataStatus();
      }
    } else if (cachedMatrixText) {
      try {
        const parsed = parseMatrixGeneric(cachedMatrixText);
        const { labels, type } = parsed;

        let isNodeLevel = false;
        if (D && D.nodes.length > 0) {
          const nodeIds = new Set(D.nodes.map(n => n.id));
          if (labels.filter(l => nodeIds.has(l)).length > labels.length * 0.5) {
             isNodeLevel = true;
          }
        }

        if (isNodeLevel) {
          showHint('Matrix was already applied directly to nodes. Metadata updated for filtering.', false);
          populateFilterPanel();
          applyFilter();
        } else {
          let leafDist = type === 'distance' ? parsed.matrix : jaccardDistance(labels, parsed.matrix);
          let modeName = type === 'distance' ? 'distance' : 'jaccard';
          const payload = buildGraphFromDistances(labels, leafDist, cachedMetadata, modeName);
          buildGraph(payload);
          showHint(
            `Metadata applied to matrix.\n` +
            `${payload._treeStats.matched}/${payload._treeStats.leaves} samples matched · ` +
            `${payload._treeStats.serotypes} serotypes`,
            false
          );
        }
      } catch (err) {
        showHint('Metadata cached, but matrix rebuild failed:\n' + err.message, true);
        updateMetadataStatus();
      }
    } else if (D) {
      const stats = linkMetadataToIsolates();
      populateFilterPanel();
      applyFilter();

      if (stats.matched === 0) {
        if (!isolatesHaveIds()) {
          showHint(
            `Metadata cached (${file.name}).\n` +
            `${Object.keys(idCols).length} ID columns found: ${Object.keys(idCols).join(', ')}\n\n` +
            `However, the current tree isolates have no ID fields.\n` +
            `Load your .treefile / .newick / .nexus (&#128193; Tree button) to rebuild the graph with full metadata linking.`,
            true
          );
        } else {
          showHint(
            `Metadata cached. ${stats.matched}/${stats.total} isolates matched.\n` +
            `ID columns: ${Object.keys(idCols).join(', ')}`,
            true
          );
        }
      } else {
        showHint(
          `Linked ${stats.matched}/${stats.total} isolates${stats.fuzzy ? ` (${stats.fuzzy} fuzzy)` : ''} from ${file.name}\n` +
          `ID columns: ${Object.keys(idCols).join(', ')}`,
          false
        );
      }
    } else {
      showHint(
        `Metadata cached (${file.name}) with ${Object.keys(idCols).length} ID columns.\n` +
        `Load a tree or matrix to apply.`,
        false
      );
      updateMetadataStatus();
    }
  } catch (err) {
    showHint('Could not load metadata:\n' + err.message, true);
  }
  e.target.value = '';
});

/* ============================================================
   Classical MDS (Jacobi) - Fixed
   ============================================================ */
function computeClassicalMDS(Dmat, nComp = 3) {
  const n = Dmat.length;
  if (n < 2) return Array.from({ length: n }, () => [0, 0, 0]);
  if (n === 2) { const d = Dmat[0][1] / 2; return [[-d, 0, 0], [d, 0, 0]]; }

  const D2 = [];
  let grandSum = 0;
  for (let i = 0; i < n; i++) {
    D2[i] = new Float64Array(n);
    for (let j = 0; j < n; j++) { const v = Dmat[i][j] ** 2; D2[i][j] = v; grandSum += v; }
  }
  const grandMean = grandSum / (n * n);
  const rowMeans = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0; for (let j = 0; j < n; j++) s += D2[i][j];
    rowMeans[i] = s / n;
  }
  const B = [];
  for (let i = 0; i < n; i++) {
    B[i] = new Float64Array(n);
    for (let j = 0; j < n; j++) B[i][j] = -0.5 * (D2[i][j] - rowMeans[i] - rowMeans[j] + grandMean);
  }
  const { values, vectors } = jacobiEigen(B);
  
  // Sort eigenvalues descending by actual value (not absolute value!)
  const order = Array.from({ length: n }, (_, i) => i)
    .sort((a, b) => values[b] - values[a]);

  // Canonical signs: force the largest absolute component of each eigenvector to be positive.
  // This prevents the graph from flipping or rotating randomly between runs.
  const signs = new Array(nComp).fill(1);
  for (let k = 0; k < nComp; k++) {
    const e = order[k];
    if (values[e] > 0) {
      let maxVal = 0;
      for (let i = 0; i < n; i++) {
        if (Math.abs(vectors[i][e]) > Math.abs(maxVal)) maxVal = vectors[i][e];
      }
      signs[k] = maxVal >= 0 ? 1 : -1;
    } else {
      signs[k] = 0;
    }
  }

  const coords = [];
  for (let i = 0; i < n; i++) {
    const row = new Array(nComp).fill(0);
    for (let k = 0; k < nComp && k < n; k++) {
      const e = order[k];
      if (values[e] > 0) {
        row[k] = vectors[i][e] * Math.sqrt(values[e]) * signs[k];
      }
    }
    coords.push(row);
  }
  let maxAbs = 0;
  for (const c of coords) for (const v of c) maxAbs = Math.max(maxAbs, Math.abs(v));
  if (maxAbs > 0) for (const c of coords) for (let k = 0; k < c.length; k++) c[k] = c[k] / maxAbs * 3;
  for (const c of coords) while (c.length < 3) c.push(0);
  return coords;
}

function jacobiEigen(A, maxSweeps = 60, tol = 1e-10) {
  const n = A.length;
  const a = A.map(row => Float64Array.from(row));
  const V = [];
  for (let i = 0; i < n; i++) { V[i] = new Float64Array(n); V[i][i] = 1; }
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++)
      for (let j = i + 1; j < n; j++) off += a[i][j] * a[i][j];
    if (Math.sqrt(off) < tol) break;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-14) continue;
        const app = a[p][p], aqq = a[q][q], apq = a[p][q];
        const theta = (aqq - app) / (2 * apq);
        const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        a[p][p] = app - t * apq; a[q][q] = aqq + t * apq;
        a[p][q] = 0; a[q][p] = 0;
        for (let k = 0; k < n; k++) {
          if (k === p || k === q) continue;
          const akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq; a[p][k] = a[k][p];
          a[k][q] = s * akp + c * akq; a[q][k] = a[k][q];
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  return { values: Array.from({ length: n }, (_, i) => a[i][i]), vectors: V };
}

/* ============================================================
   MDS dispatcher
   - 'smacof'    : iterative stress majorization (matches Python / sklearn)
   - 'classical' : PCoA via Jacobi eigendecomposition (deterministic, exact)
   ============================================================ */
let MDS_METHOD = 'smacof';   // change to 'classical' to switch globally
function computeMDS(Dmat, nComp = 3) {
  return MDS_METHOD === 'smacof'
    ? computeSMACOF(Dmat, nComp)
    : computeClassicalMDS(Dmat, nComp);
}

/* ============================================================
   HINT
   ============================================================ */
let hintTimer = null;
function showHint(msg, isError) {
  hintEl.textContent = msg;
  hintEl.classList.toggle('error', !!isError);
  hintEl.classList.add('show');
  clearTimeout(hintTimer);
  hintTimer = setTimeout(() => hintEl.classList.remove('show'), isError ? 10000 : 6000);
}

/* ============================================================
   HOVER
   ============================================================ */
const ray = new THREE.Raycaster();
ray.params.Points.threshold = isCoarse ? 0.38 : 0.30;
const ndc = new THREE.Vector2(-2, -2);
let pointerX = 0, pointerY = 0, tipTimer = null;

function setNdcFromEvent(e) {
  pointerX = e.clientX; pointerY = e.clientY;
  ndc.x =  (e.clientX / innerWidth)  * 2 - 1;
  ndc.y = -(e.clientY / innerHeight) * 2 + 1;
}
function placeTip() {
  const pad = 10, tw = 190, th = 90;
  let lx = pointerX + 14, ly = pointerY + 14;
  if (lx + tw > innerWidth  - pad) lx = pointerX - tw - 14;
  if (ly + th > innerHeight - pad) ly = pointerY - th - 14;
  tip.style.left = Math.max(pad, lx) + 'px';
  tip.style.top  = Math.max(pad, ly) + 'px';
}
addEventListener('pointermove', e => {
  if (e.pointerType !== 'mouse') return;
  setNdcFromEvent(e); placeTip();
});
addEventListener('pointerdown', e => {
  if (e.pointerType === 'mouse') return;
  setNdcFromEvent(e); placeTip();
  clearTimeout(tipTimer);
  tipTimer = setTimeout(() => {
    ndc.x = -2; ndc.y = -2; tip.style.display = 'none';
  }, 4000);
});

function hover() {
  if (!points || ndc.x < -1) { tip.style.display = 'none'; return; }
  ray.setFromCamera(ndc, camera);
  const hit = ray.intersectObject(points, false)[0];
  if (hit && sizeArr[hit.index] > 0) {
    const i = hit.index;
    const node = D.nodes[i];
    const yrs = node._filteredYears || node._allYears;
    let lo = 0, hi = yrs.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (yrs[m] <= cur) lo = m + 1; else hi = m; }
    const first = yrs[0], last = yrs[yrs.length - 1];
    const filteredTotal = node._filteredTotal || 0;
    const ofTotal = (filteredTotal !== node.total) ? ` (of ${node.total})` : '';
    
    let txt = `${node.id}\n` +
              `${lo} / ${filteredTotal} isolates${ofTotal}\n` +
              (Number.isFinite(first) ? `${first.toFixed(0)}\u2013${last.toFixed(0)}` : '');
              
    // Add pie chart details if active
    if (nodeStyle === 'pie') {
      const pieLines = pieTipLines(i);
      if (pieLines) txt += '\n\n' + pieLines.trim();
    }
    
    tip.textContent = txt;
    tip.style.display = 'block';
  } else {
    tip.style.display = 'none';
  }
}

/* ============================================================
   ANIMATION LOOP
   ============================================================ */
let lastT = performance.now();
let _frame = 0;
function animate() {
  requestAnimationFrame(animate);
  const now = performance.now();
  // Cap dt to 0.1s to prevent huge jumps if the tab was backgrounded
  const dt = Math.min((now - lastT) / 1000, 0.1); 
  lastT = now;

  if (playing && D) {
    // Move the time forward (slower base speed)
    cur += dt * speedMultiplier * (timeSpan / 20);
    
    // LOOP: If we hit the end, go back to the start
    if (cur > D.tMax) {
      cur = D.tMin;
    }
    timeEl.value = cur;
    update();
  }

  controls.update();
  
  if (typeof updateLabelLOD === 'function') updateLabelLOD();
  if (typeof updateSizeLegend === 'function') updateSizeLegend();
  renderer.render(scene, camera);
  
  // Throttle labels to every 3rd frame
  if ((_frame++ & 2) === 0) {
    labelRenderer.render(scene, camera);
  }
  
  if (typeof updateScaleBar === 'function') updateScaleBar();
  hover();
}

/* ============================================================
   RESIZE
   ============================================================ */
function onResize() {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
  labelRenderer.setSize(innerWidth, innerHeight);
  if (nodeMat) nodeMat.uniforms.uScale.value = innerHeight * 0.5 * maxDpr;
  positionScaleBar();
  updateScaleBar();
  _legendDepth = -1;
  updateSizeLegend();
}
addEventListener('resize', onResize);
addEventListener('orientationchange', () => setTimeout(onResize, 250));
if (window.visualViewport) {
  window.visualViewport.addEventListener('resize', () => setTimeout(onResize, 120));
}
// Auto-reposition whenever the bottom bar changes size
if (window.ResizeObserver) {
  new ResizeObserver(() => positionScaleBar()).observe(uiEl);
}
window.addEventListener('resize', positionScaleBar);

/* ============================================================
   BOOT
   ============================================================ */
if (isCoarse) {
  hintEl.textContent = 'Drag to rotate \u00B7 Pinch to zoom \u00B7 Tap a node for details';
  hintEl.classList.add('show');
  setTimeout(() => hintEl.classList.remove('show'), 6000);
}

/* ---- debug surface (safe in production; delete before shipping if preferred) ---- */
window.SeroZoom = {
  get D()        { return D; },
  get N()        { return N; },
  get pie()         { return pie; },
  get pieBuf()      { return pieBuf; },
  get pieDirty()    { return pieDirty; },
  get nodeStyle(){ return nodeStyle; },
  get colorScheme(){ return colorScheme; },
  get metadataField(){ return metadataField; },
  get sizeArr()  { return sizeArr; },
  get legendTopN()  { return legendTopN; },
  rebuildPies: () => buildPieGeometry(),
  dump: () => {
    return {
      nodeStyle, colorScheme, metadataField,
      vertexCount:  c,
      sizeAttrHead: sz,
      sizeAttrMax:  szMax,
      sizesArrMax:  sizeArr ? Math.max.apply(null, Array.from(sizeArr)) : 0,
      isolateSample: D && D.isolates && D.isolates[0]
        ? Object.keys(D.isolates[0]) : null,
      firstIsoHasGpsc: D && D.isolates && D.isolates[0]
        ? D.isolates[0].gpsc : null,
    };
  },
};

buildGraph(EMBEDDED_DATA);

// ---- sanity check: warn if the payload looks synthesized ----
(function checkPayload() {
  if (!D || !D.isolates || !D.isolates.length) return;
  const first = D.isolates[0];
  const keys = Object.keys(first);
  const hasIds = keys.some(k => ['public_name','sample_name','err','ers'].includes(k) && first[k]);
  const looksSynthesised = !hasIds && keys.length <= 2;   // {serotype, year} only
  if (looksSynthesised) {
    console.warn(
      '[boot] Payload appears SYNTHESISED (only serotype+year).\n' +
      'The Python script did not embed the isolates array.\n' +
      'First isolate:', first
    );
    document.getElementById('hint').textContent =
      'Loaded embedded data (' + D.isolates.length + ' isolates) but they have no ID fields.\n' +
      'The Python payload is missing — check the browser console.';
    document.getElementById('hint').classList.add('show', 'error');
  } else {
    console.info(
      '[boot] Payload OK ·', D.isolates.length, 'isolates ·',
      'ID fields:', keys.filter(k => ['public_name','sample_name','err','ers'].includes(k)).join(', ')
    );
  }
})();
positionScaleBar();
animate();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()