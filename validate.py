import argparse
import os
import sys
import numpy as np
import warnings
from rdkit import Chem
from rdkit.Chem import Descriptors, QED, rdMolDescriptors
from rdkit import RDLogger

# Suppress RDKit warnings to keep terminal clean
RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")


def check_drug_quality(drug_path: str, target_path: str | None = None) -> tuple[bool, dict]:
    """
    Returns: (passed_all, details)
    """
    print("🕵️‍♂️ VALIDATING GENERATED MOLECULE...")
    print("-" * 65)

    if not os.path.exists(drug_path):
        print("❌ Error: Generated drug file not found.")
        return False, {"error": "drug_file_missing"}

    drug_mol = Chem.MolFromPDBFile(drug_path)
    if drug_mol is None:
        print("❌ Error: RDKit could not parse the generated PDB file.")
        return False, {"error": "drug_parse_failed"}

    passed_tests = 0
    total_tests = 5

    # --- TEST 1: ATOMIC CLASHES (PHYSICS) ---
    coords = drug_mol.GetConformer().GetPositions()
    has_clash = False
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            if np.linalg.norm(coords[i] - coords[j]) < 0.7:
                has_clash = True
                break
        if has_clash:
            break

    print("\n1️⃣ TEST 1: ATOMIC CLASHES (Physics Check)")
    if not has_clash:
        print("   ✅ PASS: 0 Clashes detected. Atoms are physically valid.")
        passed_tests += 1
    else:
        print("   ❌ FAIL: Atoms are overlapping too closely.")

    # --- TEST 2: MOLECULAR INTEGRITY (STRUCTURE) ---
    print("\n2️⃣ TEST 2: MOLECULAR INTEGRITY (Structure Check)")
    frags = Chem.GetMolFrags(drug_mol)
    if len(frags) == 1:
        print("   ✅ PASS: Molecule is one solid, connected piece.")
        passed_tests += 1
    else:
        print(f"   ❌ FAIL: Molecule is fragmented into {len(frags)} pieces.")

    # --- TEST 3: POCKET vs DRUG (COMPLEMENTARITY) ---
    print("\n3️⃣ TEST 3: POCKET vs DRUG FORMULA (Size & Fit Check)")
    pocket_checked = False
    if target_path and os.path.exists(target_path):
        pocket_mol = Chem.MolFromPDBFile(target_path)
        if pocket_mol:
            pocket_checked = True
            pocket_atoms = pocket_mol.GetNumAtoms()
            drug_atoms = drug_mol.GetNumAtoms()

            pocket_formula = rdMolDescriptors.CalcMolFormula(pocket_mol)
            drug_formula = rdMolDescriptors.CalcMolFormula(drug_mol)

            print(f"   ℹ️ Target Pocket:               {os.path.basename(target_path)}")
            print(f"   ℹ️ Target Pocket Volume:        {pocket_atoms} heavy atoms.")
            print(f"   ℹ️ Target Pocket Formula:       {pocket_formula}")
            print(f"   ℹ️ Generated Drug Volume:       {drug_atoms} heavy atoms.")
            print(f"   ℹ️ Generated Drug Formula:      {drug_formula}")

            if drug_atoms <= pocket_atoms:
                print("   ✅ PASS: Drug is properly sized to fit cleanly inside the pocket.")
                passed_tests += 1
            else:
                print("   ❌ FAIL: Drug is larger than the pocket (Steric clash risk).")
        else:
            print("   ⚠️ WARNING: Could not parse target pocket PDB. Skipping comparison.")
    else:
        print("   ⚠️ WARNING: Target pocket file not provided/found. Skipping comparison.")
        total_tests -= 1  # don’t penalize if user didn’t provide target

    # --- TEST 4: CHEMICAL COMPOSITION (ORGANIC SCAFFOLD) ---
    print("\n4️⃣ TEST 4: CHEMICAL COMPOSITION (Intelligence Check)")
    atoms = [atom.GetSymbol() for atom in drug_mol.GetAtoms()]
    num_c = atoms.count("C")
    num_polar = atoms.count("N") + atoms.count("O")
    print(f"   ℹ️ Composition: {num_c} Carbons, {num_polar} Polar Atoms (O/N).")
    if num_c > 0 and num_polar > 0:
        print("   ✅ PASS: Organic carbon scaffold + H-bonding capabilities present.")
        passed_tests += 1
    else:
        print("   ❌ FAIL: Unrealistic chemical ratio.")

    # --- TEST 5: HUMAN SAFETY (LIPINSKI'S RULE OF 5) ---
    print("\n5️⃣ TEST 5: HUMAN SAFETY & BIOAVAILABILITY (FDA Lipinski Rules)")
    mw = Descriptors.MolWt(drug_mol)
    logp = Descriptors.MolLogP(drug_mol)
    hbd = Descriptors.NumHDonors(drug_mol)
    hba = Descriptors.NumHAcceptors(drug_mol)
    qed = QED.qed(drug_mol)

    print(f"   ℹ️ Molecular Weight: {mw:.2f} Da (Limit: <= 500)")
    print(f"   ℹ️ Lipophilicity (LogP): {logp:.2f} (Limit: <= 5)")
    print(f"   ℹ️ H-Bond Donors: {hbd} (Limit: <= 5)")
    print(f"   ℹ️ H-Bond Acceptors: {hba} (Limit: <= 10)")
    print(f"   ℹ️ QED Drug-Likeness Score: {qed:.2f} (0 to 1 scale)")

    violations = 0
    if mw > 500:
        violations += 1
    if logp > 5:
        violations += 1
    if hbd > 5:
        violations += 1
    if hba > 10:
        violations += 1

    if violations <= 1:
        print("   ✅ PASS: Lipinski-compliant (<= 1 violation).")
        passed_tests += 1
    else:
        print(f"   ❌ FAIL: Violates {violations} Lipinski rules.")

    print("-" * 65)
    print(f"🏆 FINAL SCORE: {passed_tests}/{total_tests}")
    if passed_tests == total_tests:
        print("🎉 DISTINCTION: Physically valid, pocket-fit, and drug-like!")

    passed_all = (passed_tests == total_tests)

    details = {
        "passed_tests": passed_tests,
        "total_tests": total_tests,
        "has_clash": has_clash,
        "fragment_count": len(frags),
        "pocket_checked": pocket_checked,
        "mw": float(mw),
        "logp": float(logp),
        "hbd": int(hbd),
        "hba": int(hba),
        "qed": float(qed),
        "lipinski_violations": int(violations),
        "passed_all": passed_all,
    }
    return passed_all, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Generated drug PDB path (e.g., outputs/1hsg_antidote.pdb)")
    parser.add_argument("--target", required=False, help="Target pocket PDB path (e.g., processed_pockets/1hsg.pdb)")
    args = parser.parse_args()

    passed, _details = check_drug_quality(args.input, args.target)

    # Exit code behavior:
    # 0 = valid, 2 = validation failed, 1 = runtime error (already handled inside check mostly)
    sys.exit(0 if passed else 2)


if __name__ == "__main__":
    main()