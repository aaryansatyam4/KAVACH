import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import time
import os
import random

from dataloader import get_data_loader
from model import ViroShieldGenerator

# --- CONFIGURATION ---
DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
EPOCHS = 100 
BATCH_SIZE = 1       
LEARNING_RATE = 1e-4
FEAT_DIM = 128       
PATIENCE = 15         
SAVE_PATH = "viroshield_final_v6.pth" # UPGRADED TO V6

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.01)

# --- V6 PHYSICS ENGINE (Mac Compatible) ---
def physics_loss(coords):
    """
    Calculates both Repulsion (preventing clashes) and Bond Connectivity (preventing floating dust).
    """
    coords_cpu = coords.cpu()
    dist = torch.cdist(coords_cpu, coords_cpu)
    num_atoms = coords.shape[0]
    
    # Ignore self-distance (diagonal)
    eye = torch.eye(num_atoms) * 10.0
    dist_no_self = dist + eye
    
    # 1. REPULSION: Atoms closer than 1.2 A get heavily penalized
    repel_penalty = torch.relu(1.2 - dist_no_self)
    loss_repulsion = torch.mean(repel_penalty).to(coords.device) * 20.0 # Doubled the weight from V5
    
    # 2. BONDING: Every atom MUST have a neighbor closer than 1.9 A
    min_dists, _ = torch.min(dist_no_self, dim=1)
    bond_penalty = torch.relu(min_dists - 1.9)
    loss_bond = torch.mean(bond_penalty).to(coords.device) * 15.0 # New heavy penalty
    
    return loss_repulsion, loss_bond

def get_ai_thought(loss_repel, loss_chem, loss_bond):
    """Upgraded AI thoughts to include bond awareness."""
    if loss_repel > 1.5: return "💥 Atoms are crashing! Spreading them out..."
    elif loss_bond > 1.5: return "🌌 Fragments floating away! Pulling them into bonds..."
    elif loss_chem > 2.0: return "🧪 Confused about Chemistry... Guessing Carbon too much."
    elif loss_repel < 0.2 and loss_bond < 0.2 and loss_chem < 1.5: return "✨ I see a beautifully bonded structure forming!"
    else: return "🤔 Thinking... Refining the physical bonds."

def train_viroshield():
    print(f"🚀 ViroShield V6: Strict Physics-Aware Engine (Mac Optimized)")
    print(f"⚙️  Settings: Epochs={EPOCHS} | Device={DEVICE}")
    
    loader = get_data_loader("./processed_pockets", batch_size=BATCH_SIZE)
    model = ViroShieldGenerator(feat_dim=FEAT_DIM).to(DEVICE)
    model.apply(init_weights)
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Class Weights
    class_weights = torch.tensor([1.0, 2.5, 2.5, 4.0, 4.0, 1.0]).to(DEVICE)
    
    criterion_coord = nn.MSELoss()
    criterion_type = nn.CrossEntropyLoss(weight=class_weights)
    
    best_loss = float('inf')
    epochs_no_improve = 0
    
    # Element Mapping for Logging
    element_map = {0: "C", 1: "N", 2: "O", 3: "S", 4: "P", 5: "X"}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, count = 0, 0
        avg_repel, avg_chem, avg_bond = 0, 0, 0
        studied_compounds = [] 
        
        # Track Elements encountered this epoch
        element_counts = {0:0, 1:0, 2:0, 3:0, 4:0, 5:0}
        total_atoms_seen = 0
        
        start_time = time.time()
        
        pbar = tqdm(loader, desc=f"Epoch {epoch:02d}", leave=False)
        
        for batch in pbar:
            batch = batch.to(DEVICE)
            if batch.x.shape[0] == 0: continue

            # Log Compound ID
            if hasattr(batch, 'base_id'):
                current_id = batch.base_id[0] if isinstance(batch.base_id, list) else batch.base_id
                studied_compounds.append(current_id)

            # Log Elements (Ground Truth)
            unique, counts = torch.unique(batch.y_type, return_counts=True)
            for u, c in zip(unique, counts):
                idx = u.item()
                if idx in element_counts:
                    element_counts[idx] += c.item()
                    total_atoms_seen += c.item()

            optimizer.zero_grad()
            
            num_ligand_atoms = batch.y.size(0)
            ligand_seed = torch.randn(num_ligand_atoms, FEAT_DIM).to(DEVICE)
            
            pred_coords, pred_types = model(
                pocket_x=batch.x, 
                pocket_edge_index=batch.edge_index,
                ligand_seed=ligand_seed
            )
            
            loss_coord = criterion_coord(pred_coords, batch.y)
            true_types = batch.y_type.squeeze(1) 
            loss_type = criterion_type(pred_types, true_types)
            
            # --- APPLY V6 PHYSICS ---
            loss_repulsion, loss_bond = physics_loss(pred_coords * 10.0) 
            
            # New composite loss with strict bonding
            loss = (5.0 * loss_coord) + loss_type + loss_repulsion + loss_bond
            
            if not torch.isfinite(loss): continue
            
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            avg_repel += loss_repulsion.item()
            avg_bond += loss_bond.item()
            avg_chem += loss_type.item()
            count += 1
            
            pbar.set_postfix({
                "XYZ": f"{loss_coord.item():.2f}", 
                "Chem": f"{loss_type.item():.2f}", 
                "Repel": f"{loss_repulsion.item():.2f}",
                "Bond": f"{loss_bond.item():.2f}"
            })

        if torch.backends.mps.is_available(): torch.mps.empty_cache()

        if count == 0: continue 
        
        final_loss = total_loss / count
        final_repel = avg_repel / count
        final_bond = avg_bond / count
        final_chem = avg_chem / count
        
        thought = get_ai_thought(final_repel, final_chem, final_bond)
        duration = time.time() - start_time
        
        # --- PRETTY PRINT LOGS ---
        print(f"✅ Epoch {epoch:02d} | Loss: {final_loss:.4f} | {thought}")
        
        if len(studied_compounds) > 0:
            sample_size = min(3, len(studied_compounds))
            sample_ids = random.sample(studied_compounds, sample_size)
            print(f"   📚 Studied {len(studied_compounds)} compounds (e.g., {', '.join(sample_ids)})")
            
        if total_atoms_seen > 0:
            stats = []
            for k, v in element_counts.items():
                if v > 0:
                    pct = (v / total_atoms_seen) * 100
                    stats.append(f"{element_map[k]}: {pct:.1f}%")
            print(f"   🧪 Elements Seen: {', '.join(stats)}")
            
        if final_loss < best_loss:
            best_loss = final_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"⭐ New Best Model Saved (V6 Engine)!")
        else:
            epochs_no_improve += 1
            
        scheduler.step(final_loss)
        
        if epochs_no_improve >= PATIENCE:
            print(f"\n🛑 EARLY STOPPING.")
            break
            
    print("\n🏆 ViroShield V6 Training Complete.")

if __name__ == "__main__":
    train_viroshield()