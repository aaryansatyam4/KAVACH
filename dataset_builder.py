import os
import glob
import gzip
import shutil
import numpy as np
from rdkit import Chem
from tqdm import tqdm
from scipy.spatial import KDTree 
from concurrent.futures import ProcessPoolExecutor

# --- CONFIGURATION ---
INPUT_DIR = "./data/crossdocked"
OUTPUT_DIR = "./processed_pockets"
NUM_WORKERS = 10   
RADIUS = 10.0     # Relaxed slightly to ensure we catch the pocket walls
MIN_ATOMS = 10    # Minimum atoms to consider it a valid pocket

def get_mol_from_sdf(path):
    """Reliably handles compressed and standard SDF files."""
    try:
        if path.endswith(".gz"):
            with gzip.open(path, 'rb') as f:
                block = f.read()
                return Chem.MolFromMolBlock(block, sanitize=True)
        return Chem.MolFromMolFile(path, sanitize=True)
    except:
        return None

def process_single_pocket(folder_path):
    """File-Agnostic logic with error reporting."""
    try:
        folder_name = os.path.basename(folder_path)
        
        # 1. Broad File Identification (Finds ANY PDB and ANY SDF)
        pdb_files = glob.glob(os.path.join(folder_path, "*.pdb"))
        sdf_files = glob.glob(os.path.join(folder_path, "*.sdf*"))

        if not pdb_files or not sdf_files:
            return "Missing Files"

        # 2. Loading with 'Partial' Sanitization (Prevents total rejection of messy data)
        prot = Chem.MolFromPDBFile(pdb_files[0], removeHs=True, sanitize=False)
        if prot:
            try: Chem.SanitizeMol(prot)
            except: pass # Keep going even if sanitization is imperfect
            
        lig = get_mol_from_sdf(sdf_files[0])

        if prot is None or lig is None:
            return "Load Error"

        # 3. SPHERICAL RADIUS SEARCH
        prot_coords = prot.GetConformer().GetPositions()
        lig_coords = lig.GetConformer().GetPositions()
        
        tree = KDTree(prot_coords)
        indices_to_keep = set()
        for l_coord in lig_coords:
            hits = tree.query_ball_point(l_coord, RADIUS)
            indices_to_keep.update(hits)

        # 4. Filter and Validate
        if len(indices_to_keep) < MIN_ATOMS:
            return "Too Small"

        # 5. Atomic Reconstruction
        emol = Chem.EditableMol(prot)
        all_indices = set(range(prot.GetNumAtoms()))
        to_delete = sorted(list(all_indices - indices_to_keep), reverse=True)
        
        for idx in to_delete:
            emol.RemoveAtom(idx)
        
        pocket_mol = emol.GetMol()

        # 6. Final Save
        prefix = f"{folder_name}"
        Chem.MolToPDBFile(pocket_mol, os.path.join(OUTPUT_DIR, f"{prefix}_pocket.pdb"))
        Chem.MolToPDBFile(lig, os.path.join(OUTPUT_DIR, f"{prefix}_ligand.pdb"))
        
        return "Success"

    except Exception as e:
        return f"Exception: {str(e)}"

def main():
    if not os.path.exists(INPUT_DIR):
        print(f"❌ Error: Input path {INPUT_DIR} not found.")
        return

    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR)

    all_folders = [f for f in glob.glob(os.path.join(INPUT_DIR, "*")) if os.path.isdir(f)]
    print(f"--- ViroShield AI: Advanced Feature Extraction ---")
    print(f"Analyzing {len(all_folders)} complexes...")

    stats = {"Success": 0, "Missing Files": 0, "Load Error": 0, "Too Small": 0}

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        results = list(tqdm(executor.map(process_single_pocket, all_folders), total=len(all_folders)))

    for r in results:
        if r in stats: stats[r] += 1
        elif "Exception" in r: stats["Load Error"] += 1

    print(f"\n✅ Extraction Summary:")
    for key, val in stats.items():
        print(f"  - {key}: {val}")
    print(f"\nOutput: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()