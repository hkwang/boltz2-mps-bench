"""Score a Boltz prediction against an experimental structure.

usage: score_vs_crystal.py <crystal.pdb|cif> <pred_model.cif> <TARGET_ID>
Prints one JSON line: global Ca RMSD (Kabsch), per-chain Ca RMSD after superposing on chain A,
ligand heavy-atom RMSD after pocket (Ca within 10 A of the crystal ligand) superposition,
with symmetry-aware atom matching.
"""
import json
import sys

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

# Ligands to score per target, in the order they were added to the YAML (after the polymers).
LIGANDS = {"1RDV": ["FE"], "6F7R": ["NAP"], "5M13": [], "2FZI": ["NDP", "DH3"], "3K8Y": ["GNP", "MG"]}


def kabsch(P, Q):
    """Return R, t minimizing |(P @ R + t) - Q|."""
    pc, qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1, 1, d]) @ Vt
    return R, qc - pc @ R


def rmsd(A, B):
    return float(np.sqrt(((A - B) ** 2).sum(1).mean()))


def polymer_ca(st):
    """{(poly_index, label_seq): CA coord} and per-polymer lists, ordered by polymer entity."""
    st.setup_entities()
    st.assign_label_seq_id(force=False)
    out = {}
    ent_order = [e.name for e in st.entities if e.entity_type == gemmi.EntityType.Polymer]
    for ch in st[0]:
        poly = ch.get_polymer()
        if len(poly) == 0:
            continue
        sub = poly.subchain_id()
        ent = st.get_entity_of(poly)
        idx = ent_order.index(ent.name) if ent else 0
        for r in poly:
            ca = r.find_atom("CA", "*")
            if ca and r.label_seq is not None:
                out.setdefault((idx, r.label_seq), np.array(ca.pos.tolist()))
    return out


def pred_ca(st):
    out = {}
    polys = [ch for ch in st[0] if len(ch.get_polymer()) > 0]
    for idx, ch in enumerate(polys):
        for i, r in enumerate(ch.get_polymer()):
            ca = r.find_atom("CA", "*")
            if ca:
                seq = r.label_seq if r.label_seq is not None else r.seqid.num
                out[(idx, seq)] = np.array(ca.pos.tolist())
    return out


def ligand_atoms_crystal(st, name, near=None):
    cands = []
    for ch in st[0]:
        for r in ch:
            if r.name == name:
                xyz = np.array([a.pos.tolist() for a in r if a.element.name != "H"])
                cands.append((r, xyz))
    if not cands:
        return None
    if near is not None and len(cands) > 1:
        cands.sort(key=lambda c: np.min(np.linalg.norm(c[1][:, None] - near[None], axis=-1)))
    r, xyz = cands[0]
    return [a.element.name for a in r if a.element.name != "H"], xyz


def ligand_atoms_pred(st, k):
    """k-th non-polymer residue in the prediction (order of the YAML ligands)."""
    res = []
    for ch in st[0]:
        if len(ch.get_polymer()) == 0:
            for r in ch:
                res.append(r)
    if k >= len(res):
        return None
    r = res[k]
    return [a.element.name for a in r if a.element.name != "H"], np.array([a.pos.tolist() for a in r if a.element.name != "H"])


def graph(elems, xyz):
    rw = Chem.RWMol()
    for e in elems:
        a = Chem.Atom(e.capitalize() if len(e) > 1 else e)
        a.SetNoImplicit(True)
        rw.AddAtom(a)
    conf = Chem.Conformer(len(elems))
    for i, p in enumerate(xyz):
        conf.SetAtomPosition(i, p.tolist())
    m = rw.GetMol()
    m.AddConformer(conf)
    if len(elems) > 1:
        try:
            rdDetermineBonds.DetermineConnectivity(m, useHueckel=False)
        except Exception:
            pass
    return m


def sym_rmsd(ce, cx, pe, px):
    if len(ce) == 1 and len(pe) == 1:
        return float(np.linalg.norm(cx[0] - px[0])), "single-atom"
    gc, gp = graph(ce, cx), graph(pe, px)
    if gc.GetNumAtoms() != gp.GetNumAtoms():
        return None, f"atom count {gc.GetNumAtoms()} vs {gp.GetNumAtoms()}"
    q = Chem.RemoveHs(gc, sanitize=False)
    matches = gp.GetSubstructMatches(gc, uniquify=False, useChirality=False, maxMatches=5000)
    if not matches:
        # fall back to element-wise Hungarian assignment
        from scipy.optimize import linear_sum_assignment
        D = np.linalg.norm(cx[:, None] - px[None], axis=-1)
        D[np.array(ce)[:, None] != np.array(pe)[None]] = 1e6
        i, j = linear_sum_assignment(D)
        return rmsd(cx[i], px[j]), "hungarian"
    best = min(rmsd(cx, px[list(m)]) for m in matches)
    return best, f"graph({len(matches)})"


def main(xtal, pred, tid):
    X = gemmi.read_structure(xtal)
    Pst = gemmi.read_structure(pred)
    Pst.setup_entities()
    xc, pc = polymer_ca(X), pred_ca(Pst)
    keys = sorted(set(xc) & set(pc))
    A = np.stack([pc[k] for k in keys]); B = np.stack([xc[k] for k in keys])
    R, t = kabsch(A, B)
    res = {"target": tid, "pred": pred, "n_ca": len(keys), "ca_rmsd": rmsd(A @ R + t, B)}
    chains = sorted({k[0] for k in keys})
    if len(chains) > 1:
        ka = [k for k in keys if k[0] == 0]
        Aa = np.stack([pc[k] for k in ka]); Ba = np.stack([xc[k] for k in ka])
        R0, t0 = kabsch(Aa, Ba)
        res["chain0_ca_rmsd"] = rmsd(Aa @ R0 + t0, Ba)
        for c in chains[1:]:
            kc = [k for k in keys if k[0] == c]
            Ac, Bc = np.stack([pc[k] for k in kc]), np.stack([xc[k] for k in kc])
            res[f"chain{c}_ca_rmsd_after_chain0_fit"] = rmsd(Ac @ R0 + t0, Bc)
            Rc, tc = kabsch(Ac, Bc)
            res[f"chain{c}_ca_rmsd"] = rmsd(Ac @ Rc + tc, Bc)
    # ligands
    prev = None
    for li, name in enumerate(LIGANDS.get(tid, [])):
        cl = ligand_atoms_crystal(X, name, near=prev)
        pl = ligand_atoms_pred(Pst, li)
        if cl is None or pl is None:
            res[f"lig_{name}"] = None
            continue
        ce, cx = cl; pe, px = pl
        prev = cx
        # pocket superposition: crystal CA within 10 A of the crystal ligand
        kp = [k for k in keys if np.min(np.linalg.norm(cx - xc[k], axis=1)) < 10.0]
        if len(kp) >= 3:
            Rp, tp = kabsch(np.stack([pc[k] for k in kp]), np.stack([xc[k] for k in kp]))
        else:
            Rp, tp = R, t
        val, how = sym_rmsd(ce, cx, pe, px @ Rp + tp)
        res[f"lig_{name}_rmsd"] = val
        res[f"lig_{name}_match"] = how
        res[f"lig_{name}_pocket_n"] = len(kp)
    print(json.dumps(res))


if __name__ == "__main__":
    main(*sys.argv[1:4])
