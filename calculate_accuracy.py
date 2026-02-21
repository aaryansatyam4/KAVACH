import torch
import os
import glob
import numpy as np
import networkx as nx
from rdkit import Chem
from model import ViroShieldGenerator

# --- CONFIGURATION ---
DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
MODEL_PATH = "viroshield_final_v6.pth" 
FEAT_DIM = 128
NUM_ATOMS_TO_GENERATE = 50 
NUM_TESTS_PER_POCKET = 50  # 50 per pocket keeps it fast but statistically significant

def get_atom_features(mol):
    mapping = {6: 0, 7: 1, 8: 2, 16: 3, 15: 4}
    atom_types = [mapping.get(atom.GetAtomicNum(), 5) for atom in mol.GetAtoms()]
    return torch.tensor(atom_types, dtype=torch.long).view(-1, 1)

def evaluate_molecule(coords):
    """Checks if a raw generated molecule passes strict physics tests."""
    num_atoms = len(coords)
    
    # Test 1: Clashes (Atoms closer than 0.7 A)
    has_clash = False
    for i in range(num_atoms):
        for j in range(i + 1, num_atoms):
            if np.linalg.norm(coords[i] - coords[j]) < 0.7:
                has_clash = True
                break
        if has_clash: break

    # Test 2: Connectivity (Is it one solid piece?)
    dist_matrix = np.linalg.norm(coords[:, None] - coords, axis=2)
    G = nx.Graph()
    G.add_nodes_from(range(num_atoms))
    rows, cols = np.where((dist_matrix > 0.7) & (dist_matrix < 2.0))
    G.add_edges_from(zip(rows, cols))
    
    num_components = nx.number_connected_components(G)
    is_connected = (num_components == 1)
    
    return not has_clash, is_connected

def run_global_accuracy_benchmark():
    print(f"🔬 Booting up KAVACH Global Benchmark Suite...")
    
    all_pockets = glob.glob("./processed_pockets/*_pocket.pdb")
    if not all_pockets:
        print("❌ No pockets found in ./processed_pockets/")
        return
        
    print(f"📂 Found {len(all_pockets)} pockets to test. Generating {NUM_TESTS_PER_POCKET} candidates per pocket...\n")
    
    model = ViroShieldGenerator(feat_dim=FEAT_DIM).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval() 
    
    # Global Scoreboards
    total_clash_free = 0
    total_connected = 0
    total_perfect = 0
    total_generated = len(all_pockets) * NUM_TESTS_PER_POCKET
    
    for idx, pocket_path in enumerate(all_pockets):
        pocket_name = os.path.basename(pocket_path)
        print(f"[{idx+1}/{len(all_pockets)}] Testing Pocket: {pocket_name}...")
        
        try:
            p_mol = Chem.MolFromPDBFile(pocket_path, removeHs=True)
            if p_mol is None:
                print(f"   ⚠️ Could not read {pocket_name}, skipping...")
                total_generated -= NUM_TESTS_PER_POCKET
                continue
                
            p_pos = torch.tensor(p_mol.GetConformer().GetPositions(), dtype=torch.float)
            center_mass = p_pos.mean(dim=0, keepdim=True)
            p_pos_centered = (p_pos - center_mass) / 10.0
            x = get_atom_features(p_mol).to(DEVICE)
            pocket_pos = p_pos_centered.to(DEVICE)
            dist_matrix = torch.cdist(pocket_pos, pocket_pos)
            edge_index = torch.nonzero((dist_matrix < 0.45) & (dist_matrix > 0)).t().contiguous().long().to(DEVICE)
        except Exception as e:
            print(f"   ⚠️ Error processing {pocket_name}: {e}")
            total_generated -= NUM_TESTS_PER_POCKET
            continue

        pocket_perfect = 0
        
        # Generate Batch
        for i in range(NUM_TESTS_PER_POCKET):
            ligand_seed = torch.randn(NUM_ATOMS_TO_GENERATE, FEAT_DIM).to(DEVICE)
            
            with torch.no_grad():
                pred_coords, _ = model(x, edge_index, ligand_seed)
            
            raw_coords = (pred_coords.cpu().numpy() * 10.0) + center_mass.numpy()
            
            # Evaluate
            no_clashes, is_connected = evaluate_molecule(raw_coords)
            
            if no_clashes: total_clash_free += 1
            if is_connected: total_connected += 1
            if no_clashes and is_connected: 
                total_perfect += 1
                pocket_perfect += 1
                
        print(f"   ✓ Pocket Specific Validity: {(pocket_perfect/NUM_TESTS_PER_POCKET)*100:.1f}%")

    if total_generated == 0:
        print("❌ No valid pockets were processed.")
        return

    # --- CALCULATE GLOBAL PERCENTAGES ---
    clash_free_pct = (total_clash_free / total_generated) * 100
    connected_pct = (total_connected / total_generated) * 100
    overall_accuracy = (total_perfect / total_generated) * 100

    print("\n" + "=" * 50)
    print("📊 KAVACH V5 GLOBAL ACCURACY REPORT (ALL POCKETS)")
    print("=" * 50)
    print(f"Total Targets Tested:                {len(all_pockets)}")
    print(f"Total Molecules Generated:           {total_generated}")
    print("-" * 50)
    print(f"✅ Global Geometric Accuracy (Clash-Free):  {clash_free_pct:.1f}%")
    print(f"✅ Global Structural Accuracy (Connected):  {connected_pct:.1f}%")
    print(f"🏆 GLOBAL OVERALL RAW VALIDITY:             {overall_accuracy:.1f}%")
    print("=" * 50)
    print("Note: In De Novo Drug Design, a raw validity above 30% prior to heuristic filtering is considered state-of-the-art.")

if __name__ == "__main__":
    run_global_accuracy_benchmark()