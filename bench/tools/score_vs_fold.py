"""Score a prediction against a reference model (e.g. the user's A100 Boltz-2 fold).

usage: score_vs_fold.py <ref.pdb|cif> <pred.cif>
Prints protein Ca RMSD after Kabsch superposition on all protein Ca, then, in that frame,
per-ligand centroid displacement and heavy-atom RMSD (atoms matched by name).
"""
import json, sys
import gemmi, numpy as np

def load(p):
    st = gemmi.read_structure(p); st.setup_entities(); st.remove_hydrogens(); st.remove_waters()
    ca, lig = {}, {}
    for ch in st[0]:
        for r in ch:
            if gemmi.find_tabulated_residue(r.name) is not None and gemmi.find_tabulated_residue(r.name).is_amino_acid():
                a = r.find_atom("CA", "*")
                if a: ca[(ch.name, r.seqid.num)] = np.array(a.pos.tolist())
            else:
                for a in r: lig.setdefault(ch.name, {})[a.name] = np.array(a.pos.tolist())
    return ca, lig

def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0); H = (P - pc).T @ (Q - qc); U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)); D = np.diag([1, 1, d]); R = Vt.T @ D @ U.T
    return lambda X: (X - pc) @ R.T + qc

rca, rlig = load(sys.argv[1]); pca, plig = load(sys.argv[2])
keys = sorted(set(rca) & set(pca)); P = np.array([pca[k] for k in keys]); Q = np.array([rca[k] for k in keys])
f = kabsch(P, Q); out = {"n_ca": len(keys), "ca_rmsd": float(np.sqrt(((f(P) - Q) ** 2).sum(1).mean()))}
for c in sorted(set(rlig) & set(plig)):
    names = sorted(set(rlig[c]) & set(plig[c]))
    if not names: continue
    A = f(np.array([plig[c][n] for n in names])); B = np.array([rlig[c][n] for n in names])
    out[f"lig_{c}_centroid_d"] = float(np.linalg.norm(A.mean(0) - B.mean(0)))
    out[f"lig_{c}_rmsd"] = float(np.sqrt(((A - B) ** 2).sum(1).mean())); out[f"lig_{c}_n"] = len(names)
print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in out.items()}))
