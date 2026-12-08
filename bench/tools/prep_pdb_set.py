"""Build MSA-backed YAMLs for the crystal-structure accuracy set (fetches MSAs once via boltz's compute_msa)."""
import sys
from pathlib import Path
import gemmi
from boltz.main import compute_msa

ROOT = Path(__file__).resolve().parents[2]
NADP = "O=C(N)c1ccc[n+](c1)[C@H]2[C@H](O)[C@H](O)[C@H](O2)COP([O-])(=O)OP(=O)(O)OC[C@H]3O[C@@H](n4cnc5c4ncnc5N)[C@@H]([C@@H]3O)OP(=O)(O)O"
TARGETS = {
    "1RDV": ("1RDV.pdb", [("ccd", "FE")]),
    "6F7R": ("6F7R.pdb", [("smiles", NADP)]),
    "5M13": ("5M13.cif", []),
    "2FZI": ("2FZI.pdb", [("ccd", "NDP"), ("ccd", "DH3")]),
    "3K8Y": ("3K8Y.pdb", [("ccd", "GNP"), ("ccd", "MG")]),
}
msa_dir = ROOT / "bench/msas"
for tid, (fn, ligs) in TARGETS.items():
    st = gemmi.read_structure(str(ROOT / "folds" / fn)); st.setup_entities()
    seqs = []
    for e in st.entities:
        if e.entity_type == gemmi.EntityType.Polymer:
            seqs.append(gemmi.one_letter_code(e.full_sequence))
    chain_ids = [chr(ord("A") + i) for i in range(len(seqs) + len(ligs))]
    data = {f"{tid.lower()}_{i}": s for i, s in enumerate(seqs)}
    if not all((msa_dir / f"{k}.csv").exists() for k in data):
        compute_msa(data, tid.lower(), msa_dir, "https://api.colabfold.com", "greedy")
    y = ["version: 1", "sequences:"]
    for i, s in enumerate(seqs):
        y += ["  - protein:", f"      id: {chain_ids[i]}", f"      sequence: {s}", f"      msa: {(msa_dir / f'{tid.lower()}_{i}.csv').relative_to(ROOT)}"]
    for j, (kind, val) in enumerate(ligs):
        y += ["  - ligand:", f"      id: {chain_ids[len(seqs) + j]}", f"      {kind}: '{val}'"]
    (ROOT / "bench/inputs_pdb" / f"{tid}.yaml").write_text("\n".join(y) + "\n")
    print(tid, [len(s) for s in seqs], ligs and ligs[0][0])
