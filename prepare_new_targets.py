import os
import urllib.request
import numpy as np

def download_pdb(pdb_id, save_dir="./processed_pockets"):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    output_path = os.path.join(save_dir, f"{pdb_id}.pdb")
    
    print(f"⬇️  Downloading {pdb_id} from RCSB...")
    try:
        urllib.request.urlretrieve(url, output_path)
        print(f"✅ Saved to {output_path}")
        return output_path
    except Exception as e:
        print(f"❌ Failed to download {pdb_id}: {e}")
        return None

def extract_pocket(pdb_path, pdb_id):
    """
    Finds the native ligand, identifies neighbors within 6A, 
    and saves them as a _pocket.pdb file.
    """
    lines = open(pdb_path).readlines()
    
    # 1. Find Ligand Atoms (HETATM) - Heuristic: largest residue block
    hetatms = [l for l in lines if l.startswith("HETATM")]
    
    if not hetatms:
        print(f"⚠️ No ligand found in {pdb_id}. Cannot define pocket automatically.")
        return None
        
    # Extract coordinates of all HETATMs
    ligand_coords = []
    for line in hetatms:
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            ligand_coords.append([x, y, z])
        except: pass
    
    ligand_coords = np.array(ligand_coords)
    
    # 2. Find Protein Atoms (ATOM) close to Ligand
    pocket_lines = []
    protein_atoms = [l for l in lines if l.startswith("ATOM")]
    
    count = 0
    for line in protein_atoms:
        try:
            px = float(line[30:38])
            py = float(line[38:46])
            pz = float(line[46:54])
            p_pos = np.array([px, py, pz])
            
            # Check distance to ANY ligand atom
            dists = np.linalg.norm(ligand_coords - p_pos, axis=1)
            if np.min(dists) < 6.0: # 6 Angstrom pocket radius
                pocket_lines.append(line)
                count += 1
        except: pass
        
    # 3. Save
    output_pocket = pdb_path.replace(".pdb", "_pocket.pdb")
    with open(output_pocket, 'w') as f:
        f.writelines(pocket_lines)
        
    print(f"🥡 Carved out pocket with {count} atoms.")
    print(f"💾 Saved ready-to-use file: {output_pocket}")
    return output_pocket

if __name__ == "__main__":
    # The List of famous viruses to test
    targets = ["1HSG", "6LU7", "3TI6"] 
    
    for t in targets:
        print("-" * 40)
        pdb_file = download_pdb(t)
        if pdb_file:
            extract_pocket(pdb_file, t)