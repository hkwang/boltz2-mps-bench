"""Compare two boltz prediction directories (same inputs) and optionally score vs a crystal structure.

usage: compare_preds.py <ref_pred_dir> <test_pred_dir>
Prints, per target/model: atom-matched coordinate max|d| and RMSD (no superposition, then after
Kabsch superposition), Ca-RMSD, and confidence-JSON deltas.
"""
import json
import sys
from pathlib import Path

import gemmi
import numpy as np


def atoms(path):
    st = gemmi.read_structure(str(path))
    out = {}
    for ch in st[0]:
        for r in ch:
            for a in r:
                out[(ch.name, r.seqid.num, r.name, a.name)] = np.array(a.pos.tolist())
    return out


def kabsch_rmsd(P, Q):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, S, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return float(np.sqrt(((Pc @ R - Qc) ** 2).sum(1).mean()))


def compare(ref_dir, test_dir):
    ref_dir, test_dir = Path(ref_dir), Path(test_dir)
    rows = []
    for rc in sorted(ref_dir.rglob("*_model_*.cif")):
        tc = test_dir / rc.relative_to(ref_dir)
        if not tc.exists():
            # predictions/<name>/... may live under a different top dir
            cands = list(test_dir.rglob(rc.name))
            if not cands:
                rows.append((rc.name, "MISSING"))
                continue
            tc = cands[0]
        A, B = atoms(rc), atoms(tc)
        keys = sorted(set(A) & set(B))
        P = np.stack([A[k] for k in keys]); Q = np.stack([B[k] for k in keys])
        d = np.linalg.norm(P - Q, axis=1)
        ca = [i for i, k in enumerate(keys) if k[3] == "CA"]
        res = dict(model=rc.name, n_atoms=len(keys), n_only_ref=len(set(A) - set(B)), n_only_test=len(set(B) - set(A)),
                   max_abs=float(d.max()), rmsd_raw=float(np.sqrt((d ** 2).mean())), rmsd_sup=kabsch_rmsd(P, Q),
                   ca_rmsd_sup=kabsch_rmsd(P[ca], Q[ca]) if len(ca) > 2 else None)
        rj = rc.with_name(rc.name.replace("_model_", "_model_").replace(".cif", ".json").replace(rc.stem.split("_model_")[0] + "_model_", "confidence_" + rc.stem.split("_model_")[0] + "_model_"))
        tj = tc.with_name(rj.name)
        if rj.exists() and tj.exists():
            a, b = json.load(open(rj)), json.load(open(tj))
            res["conf_delta"] = {k: round(b[k] - a[k], 4) for k in ("confidence_score", "ptm", "iptm", "ligand_iptm", "complex_plddt")
                                 if isinstance(a.get(k), (int, float)) and isinstance(b.get(k), (int, float))}
            res["conf_ref"] = {k: round(a[k], 4) for k in res["conf_delta"]}
        rows.append(res)
    return rows


if __name__ == "__main__":
    for r in compare(sys.argv[1], sys.argv[2]):
        print(json.dumps(r))
