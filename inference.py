import argparse
import os
import sys
import glob
import random
import numpy as np
import warnings
import torch

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger

from model import ViroShieldGenerator

# Suppress RDKit warnings for a clean terminal output
RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

# --- CONFIGURATION ---
DEVICE = torch.device("mps") if (torch.backends.mps.is_available()) else torch.device("cpu")
MODEL_PATH = "viroshield_final_v6.pth"
FEAT_DIM = 128
NUM_ATOMS_TO_GENERATE_DEFAULT = 35
BATCH_SIZE_DEFAULT = 1000


def get_atom_features(mol):
    mapping = {6: 0, 7: 1, 8: 2, 16: 3, 15: 4}
    atom_types = [mapping.get(atom.GetAtomicNum(), 5) for atom in mol.GetAtoms()]
    return torch.tensor(atom_types, dtype=torch.long).view(-1, 1)


def orchestrate_and_relax(coords, atom_types):
    """
    The Agentic Workflow: Smart Valence Filter + Fragment Extractor + MMFF94 Relaxation
    """
    idx_to_elem = {0: "C", 1: "N", 2: "O", 3: "S", 4: "P", 5: "F"}
    max_valences = {"C": 4, "N": 3, "O": 2, "S": 6, "P": 5, "F": 1}

    mol = Chem.RWMol()
    conf = Chem.Conformer(len(coords))
    bond_counts = {i: 0 for i in range(len(coords))}

    # 1. Build Atoms
    for i, t in enumerate(atom_types):
        elem = idx_to_elem.get(int(t), "C")
        idx = mol.AddAtom(Chem.Atom(elem))
        conf.SetAtomPosition(idx, [float(coords[i][0]), float(coords[i][1]), float(coords[i][2])])
    mol.AddConformer(conf)

    # 2. Smart Valence Bonds
    dist_matrix = np.linalg.norm(coords[:, None] - coords, axis=2)
    possible_bonds = []
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            if 0.4 < dist_matrix[i, j] < 1.9:
                possible_bonds.append((dist_matrix[i, j], i, j))

    possible_bonds.sort(key=lambda x: x[0])

    for dist, i, j in possible_bonds:
        elem_i = idx_to_elem.get(int(atom_types[i]), "C")
        elem_j = idx_to_elem.get(int(atom_types[j]), "C")
        if bond_counts[i] < max_valences[elem_i] and bond_counts[j] < max_valences[elem_j]:
            try:
                mol.AddBond(i, j, Chem.rdchem.BondType.SINGLE)
                bond_counts[i] += 1
                bond_counts[j] += 1
            except:
                pass

    try:
        # 3. Largest Fragment Extractor
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
        if not frags:
            return None
        largest_frag = max(frags, key=lambda m: m.GetNumAtoms())
        if largest_frag.GetNumAtoms() < 12:
            return None

        # 4. Energy Minimization
        Chem.SanitizeMol(largest_frag)
        if AllChem.MMFFHasAllMoleculeParams(largest_frag):
            AllChem.MMFFOptimizeMolecule(largest_frag, maxIters=1000)
        else:
            AllChem.UFFOptimizeMolecule(largest_frag, maxIters=1000)

        # 5. Final Clash Check AFTER relaxation
        new_coords = largest_frag.GetConformer().GetPositions()
        for i in range(len(new_coords)):
            for j in range(i + 1, len(new_coords)):
                if np.linalg.norm(new_coords[i] - new_coords[j]) < 0.7:
                    return None
        return largest_frag
    except:
        return None


def resolve_target_path(target_arg: str) -> str:
    """
    Accepts:
      - full path: processed_pockets/1hsg.pdb
      - filename: 1hsg.pdb
    and resolves it against ./processed_pockets if needed.
    Also handles case-insensitive match (e.g., 1HSG.pdb vs 1hsg.pdb).
    """
    target_arg = target_arg.strip()

    # If user passed a direct existing path, use it.
    if os.path.exists(target_arg) and target_arg.lower().endswith(".pdb"):
        return target_arg

    # Otherwise search in processed_pockets case-insensitively
    pocket_dir = "./processed_pockets"
    if not os.path.isdir(pocket_dir):
        raise FileNotFoundError("processed_pockets directory not found")

    # Ensure it ends with .pdb
    if not target_arg.lower().endswith(".pdb"):
        target_arg += ".pdb"

    wanted = target_arg.lower()
    for f in glob.glob(os.path.join(pocket_dir, "*.pdb")):
        if os.path.basename(f).lower() == wanted:
            return f

    raise FileNotFoundError(f"Target not found in processed_pockets: {target_arg}")


def generate_perfect_antidote(target_path: str, out_path: str, batch_size: int, num_atoms: int):
    print(f"🧠 Starting Agentic AI Inference (Batch: {batch_size})...")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    # Ensure output directory exists
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    model = ViroShieldGenerator(feat_dim=FEAT_DIM).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    print(f"🎯 Target: {os.path.basename(target_path)}")

    p_mol = Chem.MolFromPDBFile(target_path, removeHs=True)
    if p_mol is None or p_mol.GetNumAtoms() == 0:
        raise ValueError(f"Failed to read pocket PDB: {target_path}")

    p_pos = torch.tensor(p_mol.GetConformer().GetPositions(), dtype=torch.float)
    center_mass = p_pos.mean(dim=0, keepdim=True)
    p_pos_centered = (p_pos - center_mass) / 10.0

    x = get_atom_features(p_mol).to(DEVICE)
    pocket_pos = p_pos_centered.to(DEVICE)
    dist_matrix = torch.cdist(pocket_pos, pocket_pos)
    edge_index = torch.nonzero((dist_matrix < 0.45) & (dist_matrix > 0)).t().contiguous().long().to(DEVICE)

    best_score = -9999
    best_mol = None
    valid_count = 0

    print("🧬 Mining for the perfect candidate using Probabilistic HTVS & Lipinski Rules...")

    for i in range(batch_size):
        ligand_seed = torch.randn(num_atoms, FEAT_DIM).to(DEVICE)

        with torch.no_grad():
            pred_coords, pred_types_logits = model(x, edge_index, ligand_seed)

        # --- PROBABILISTIC SAMPLING ---
        probs = torch.softmax(pred_types_logits, dim=1)
        probs[:, 0] *= 3.0  # favor Carbon
        probs = probs / probs.sum(dim=1, keepdim=True)

        raw_types = torch.multinomial(probs, 1).squeeze().cpu().numpy()
        raw_coords = (pred_coords.cpu().numpy() * 10.0) + center_mass.numpy()

        final_mol = orchestrate_and_relax(raw_coords, raw_types)

        if final_mol is not None:
            valid_count += 1
            total_atoms = final_mol.GetNumAtoms()
            atoms = [atom.GetAtomicNum() for atom in final_mol.GetAtoms()]
            num_C = atoms.count(6)
            num_N = atoms.count(7)
            num_O = atoms.count(8)
            num_polar = num_N + num_O

            polar_ratio = num_polar / max(1, total_atoms)
            score = total_atoms

            # Reward Lipinski-like ratios
            if 0.15 <= polar_ratio <= 0.30 and num_polar <= 10:
                score += 50
            if num_C >= (total_atoms * 0.40):
                score += 50

            if score > best_score:
                best_score = score
                best_mol = final_mol
                print(f"   ✨ New Best! Candidate {i+1}: Score {score} (Size: {total_atoms} | C: {num_C} | Polar: {num_polar})")

    print(f"\n📊 Pipeline Stats: {valid_count} out of {batch_size} candidates successfully passed RDKit 3D physics relaxation.")

    if best_mol is None:
        raise RuntimeError("No valid candidates found.")

    # Write PDB in a format validate.py expects
    with open(out_path, "w") as f:
        coords = best_mol.GetConformer().GetPositions()
        for i, atom in enumerate(best_mol.GetAtoms()):
            x, y, z = coords[i]
            element = atom.GetSymbol()
            f.write(
                f"ATOM  {i+1:>5}  {element:<3} LIG A   1    "
                f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00           {element}\n"
            )

    print(f"🏆 VICTORY: Saved Chemically Balanced Drug to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True, help="Target pocket PDB path or filename (e.g., 1hsg.pdb)")
    parser.add_argument("--out", required=True, help="Output PDB path (e.g., outputs/1hsg_antidote.pdb)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE_DEFAULT)
    parser.add_argument("--num-atoms", type=int, default=NUM_ATOMS_TO_GENERATE_DEFAULT)
    args = parser.parse_args()

    try:
        target_path = resolve_target_path(args.target)
        generate_perfect_antidote(
            target_path=target_path,
            out_path=args.out,
            batch_size=args.batch_size,
            num_atoms=args.num_atoms,
        )
        sys.exit(0)
    except Exception as e:
        print(f"❌ ERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()