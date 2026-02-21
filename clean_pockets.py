import os
import glob

# Define the directory
DATA_DIR = "./processed_pockets"

def clean_dataset():
    print(f"🧹 Scanning {DATA_DIR} for empty or corrupted files...")
    
    files = glob.glob(os.path.join(DATA_DIR, "*.pdb"))
    deleted_count = 0
    
    for f in files:
        # Check file size in bytes
        size = os.path.getsize(f)
        
        # If file is smaller than 100 bytes (too small to be a valid PDB), delete it
        if size < 100:
            try:
                os.remove(f)
                print(f"❌ Deleted Corrupt File (Size {size}b): {os.path.basename(f)}")
                deleted_count += 1
            except OSError as e:
                print(f"Error deleting {f}: {e}")
                
    print("-" * 30)
    print(f"✨ Cleanup Complete.")
    print(f"🗑️  Total files removed: {deleted_count}")
    print(f"✅ Remaining valid files: {len(glob.glob(os.path.join(DATA_DIR, '*.pdb')))}")

if __name__ == "__main__":
    if os.path.exists(DATA_DIR):
        clean_dataset()
    else:
        print(f"Error: Directory {DATA_DIR} does not exist.")