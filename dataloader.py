import os
import torch
import glob
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from rdkit import Chem
from rdkit import RDLogger

# Suppress RDKit warnings
RDLogger.DisableLog('rdApp.*')

class ViroShieldDataset(Dataset):
    def __init__(self, root_dir):
        super().__init__()
        self.root_dir = root_dir
        # Only collect the pocket files; the ligand files will be paired by name
        pocket_files = glob.glob(os.path.join(root_dir, "*_pocket.pdb"))
        self.base_ids = [os.path.basename(f).replace("_pocket.pdb", "") for f in pocket_files]
        print(f"🧬 Elite Dataset Initialized: {len(self.base_ids)} pairs found.")

    def len(self):
        return len(self.base_ids)

    def get_atom_features(self, mol):
        """Map atoms to integers: 0=C, 1=N, 2=O, 3=S, 4=P, 5=Other"""
        mapping = {6: 0, 7: 1, 8: 2, 16: 3, 15: 4}
        atom_types = [mapping.get(atom.GetAtomicNum(), 5) for atom in mol.GetAtoms()]
        return torch.tensor(atom_types, dtype=torch.long).view(-1, 1)

    def get(self, idx):
        base_id = self.base_ids[idx]
        pocket_path = os.path.join(self.root_dir, f"{base_id}_pocket.pdb")
        ligand_path = os.path.join(self.root_dir, f"{base_id}_ligand.pdb")

        try:
            p_mol = Chem.MolFromPDBFile(pocket_path, removeHs=True)
            l_mol = Chem.MolFromPDBFile(ligand_path, removeHs=True)

            if p_mol is None or l_mol is None: return self._empty_data()

            # Extract Coordinates
            p_pos = torch.tensor(p_mol.GetConformer().GetPositions(), dtype=torch.float)
            l_pos = torch.tensor(l_mol.GetConformer().GetPositions(), dtype=torch.float)

            # Sparse Radius Graph (Memory Safe)
            dist_matrix = torch.cdist(p_pos, p_pos)
            edge_index = torch.nonzero((dist_matrix < 4.5) & (dist_matrix > 0)).t().contiguous().long()

            # Center and Scale
            center_mass = p_pos.mean(dim=0, keepdim=True)
            p_pos_centered = (p_pos - center_mass) / 10.0 
            l_pos_centered = (l_pos - center_mass) / 10.0 

            # Features
            x = self.get_atom_features(p_mol) 
            y_type = self.get_atom_features(l_mol) # The Chemical Labels

            return Data(
                x=x, 
                pos=p_pos_centered, 
                y=l_pos_centered, 
                y_type=y_type, 
                edge_index=edge_index
            )

        except Exception:
            return self._empty_data()

    def _empty_data(self):
        return Data(
            x=torch.zeros((0, 1), dtype=torch.long), 
            pos=torch.zeros((0, 3), dtype=torch.float), 
            y=torch.zeros((0, 3), dtype=torch.float),
            y_type=torch.zeros((0, 1), dtype=torch.long),
            edge_index=torch.empty((2, 0), dtype=torch.long)
        )

def get_data_loader(folder_path, batch_size=1):
    dataset = ViroShieldDataset(folder_path)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)