# main.py
import re
import subprocess
from pathlib import Path
from typing import Tuple, List

from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


# -----------------------------
# Paths / Config
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent

POCKET_DIR = BASE_DIR / "processed_pockets"
OUTPUT_DIR = BASE_DIR / "outputs"
CLEAN_DIR = BASE_DIR / "cleaned_targets"

POCKET_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
CLEAN_DIR.mkdir(exist_ok=True)

INFERENCE_SCRIPT = BASE_DIR / "inference.py"
VALIDATE_SCRIPT = BASE_DIR / "validate.py"

# Water residue names commonly found in PDBs
WATER_RESN = {
    "HOH", "WAT", "H2O", "DOD", "SOL", "TIP", "TIP3", "TIP3P", "SPC", "SPCE"
}

# If you ever want to keep some cofactors, put them here.
# Right now you said remove "45 other hetatoms", so we REMOVE ALL HETATM.
KEEP_HET_RESN = set()  # e.g. {"ZN", "MG"} if later needed


# -----------------------------
# App
# -----------------------------
app = FastAPI(title="ViroShield API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # set your Vite URL in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve only specific folders (safe)
app.mount("/targets", StaticFiles(directory=str(POCKET_DIR)), name="targets")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


# -----------------------------
# Schemas
# -----------------------------
class GenerateRequest(BaseModel):
    target: str  # e.g. "1hsg.pdb" (case-insensitive)


# -----------------------------
# Helpers
# -----------------------------
def normalize_target_name(target: str) -> str:
    t = (target or "").strip()
    if not t:
        raise ValueError("Empty target")
    if not t.lower().endswith(".pdb"):
        t += ".pdb"
    return t.lower()


def safe_stem_from_pdb(filename: str) -> str:
    stem = Path(filename).stem.lower()
    stem = re.sub(r"[^a-z0-9_\-]", "_", stem)
    return stem or "target"


def safe_pdb_filename(original: str) -> str:
    """
    Sanitize upload filenames:
    - strip any path
    - allow only letters/numbers/_/-
    - enforce .pdb
    """
    original = (original or "").strip()
    original = original.replace("\\", "/").split("/")[-1]  # drop any path
    stem = Path(original).stem.lower()
    stem = re.sub(r"[^a-z0-9_\-]", "_", stem)
    if not stem:
        stem = "uploaded_target"
    return f"{stem}.pdb"


def resolve_target_path(target_arg: str) -> Path:
    """
    Accept:
      - filename: 1hsg.pdb
      - path: processed_pockets/1hsg.pdb
    Resolve case-insensitively inside processed_pockets.
    """
    target_arg = (target_arg or "").strip()
    if not target_arg:
        raise FileNotFoundError("Target not provided")

    p = Path(target_arg)
    if p.exists() and p.is_file() and p.suffix.lower() == ".pdb":
        try:
            p.resolve().relative_to(POCKET_DIR.resolve())
            return p.resolve()
        except Exception:
            raise HTTPException(status_code=400, detail="Target path must be inside processed_pockets")

    name = normalize_target_name(target_arg)
    for f in POCKET_DIR.glob("*.pdb"):
        if f.name.lower() == name:
            return f.resolve()

    raise FileNotFoundError(f"Target not found in processed_pockets: {name}")


def run_cmd(cmd: List[str], cwd: Path) -> Tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def _resname_from_pdb_line(line: str) -> str:
    """
    PDB format: residue name is cols 18-20 (1-indexed).
    In Python slicing (0-index): [17:20]
    """
    if len(line) < 20:
        return ""
    return line[17:20].strip().upper()


def clean_pdb_text(pdb_text: str) -> Tuple[str, dict]:
    """
    Removes:
      - All water molecules (HOH/WAT/...)
      - All HETATM records (unless in KEEP_HET_RESN)
    Keeps:
      - ATOM records (protein)
      - TER / END / MODEL / ENDMDL (structure integrity)

    Returns: (cleaned_text, stats)
    """
    kept = []
    removed_water = 0
    removed_het = 0
    kept_atom = 0
    kept_het = 0

    for line in pdb_text.splitlines(True):  # keep line endings
        rec = line[:6].strip().upper()

        if rec in {"ATOM", "HETATM"}:
            resn = _resname_from_pdb_line(line)

            # water can appear as ATOM or HETATM depending on source
            if resn in WATER_RESN:
                removed_water += 1
                continue

            if rec == "HETATM":
                # remove all hetatoms (you requested that)
                if resn in KEEP_HET_RESN:
                    kept.append(line)
                    kept_het += 1
                else:
                    removed_het += 1
                continue

            # ATOM (protein)
            kept.append(line)
            kept_atom += 1
            continue

        # keep some structural records
        if rec in {"TER", "END", "MODEL", "ENDMDL"}:
            kept.append(line)
            continue

        # drop everything else (CONECT, REMARK, etc.) to keep it clean for downstream
        # If you want REMARK kept, you can add it above.
        continue

    # Ensure file ends with END (some tools like it)
    if not kept or not kept[-1].startswith("END"):
        kept.append("END\n")

    stats = {
        "kept_atom_lines": kept_atom,
        "kept_het_lines": kept_het,
        "removed_water_lines": removed_water,
        "removed_het_lines": removed_het,
    }
    return "".join(kept), stats


def ensure_clean_target(original_path: Path) -> Tuple[Path, dict]:
    """
    For library targets too:
    Create a cleaned copy in CLEAN_DIR and return that path.
    """
    text = original_path.read_text(errors="ignore")
    cleaned_text, stats = clean_pdb_text(text)

    cleaned_name = original_path.name.lower()
    cleaned_path = (CLEAN_DIR / cleaned_name).resolve()
    cleaned_path.write_text(cleaned_text)

    # Also write cleaned version into POCKET_DIR so frontend /targets shows cleaned protein
    # This keeps your UI consistent with what inference used.
    pocket_copy = (POCKET_DIR / cleaned_name).resolve()
    pocket_copy.write_text(cleaned_text)

    return cleaned_path, stats


# -----------------------------
# Routes
# -----------------------------
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/list-targets")
async def list_targets():
    if not POCKET_DIR.exists():
        return {"targets": []}
    files = [p.name.lower() for p in POCKET_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".pdb"]
    return {"targets": sorted(files)}


@app.post("/upload-target")
async def upload_target(file: UploadFile = File(...)):
    """
    Upload a protein PDB to processed_pockets/.
    CLEANING IS APPLIED HERE:
      - remove waters
      - remove all HETATM
    Returns saved filename.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    safe_name = safe_pdb_filename(file.filename)
    raw = await file.read()

    if not raw or len(raw) < 50:
        raise HTTPException(status_code=400, detail="Uploaded file is empty or too small")

    head = raw[:3000].decode("utf-8", errors="ignore")
    if ("ATOM" not in head) and ("HETATM" not in head):
        raise HTTPException(status_code=400, detail="File does not look like a PDB (missing ATOM/HETATM)")

    # Clean it
    text = raw.decode("utf-8", errors="ignore")
    cleaned_text, stats = clean_pdb_text(text)

    save_path = (POCKET_DIR / safe_name).resolve()
    save_path.write_text(cleaned_text)

    return {
        "status": "success",
        "saved_as": safe_name,
        "target_url": f"/targets/{safe_name}",
        "cleanup_stats": stats,
    }


@app.post("/generate")
async def generate(request: Request, body: GenerateRequest):
    """
    Runs:
      python inference.py --target <cleaned_pdb> --out <outputs/...>
      python validate.py --input <outputs/...> --target <cleaned_pdb>

    IMPORTANT:
      We clean targets for BOTH:
        - library targets already in processed_pockets
        - uploaded targets (already cleaned at upload, but we still enforce clean path)
    """
    if not INFERENCE_SCRIPT.exists():
        raise HTTPException(status_code=500, detail="inference.py not found")
    if not VALIDATE_SCRIPT.exists():
        raise HTTPException(status_code=500, detail="validate.py not found")

    try:
        original_target_path = resolve_target_path(body.target)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Always ensure a cleaned copy is used for inference/validate + also sync to /targets
    cleaned_target_path, cleanup_stats = ensure_clean_target(original_target_path)

    target_filename = original_target_path.name.lower()
    target_stem = safe_stem_from_pdb(target_filename)
    output_name = f"{target_stem}_antidote.pdb"
    output_path = (OUTPUT_DIR / output_name).resolve()

    # 1) inference
    inference_cmd = [
        "python",
        str(INFERENCE_SCRIPT),
        "--target",
        str(cleaned_target_path),
        "--out",
        str(output_path),
    ]
    code, out, err = run_cmd(inference_cmd, cwd=BASE_DIR)
    if code != 0:
        raise HTTPException(
            status_code=500,
            detail={
                "message": "Inference failed",
                "target": target_filename,
                "stdout": out[-4000:],
                "stderr": err[-4000:],
                "cmd": inference_cmd,
            },
        )

    if not output_path.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Inference completed but output missing: {output_name}. Ensure inference.py writes to --out.",
        )

    # 2) validate (against cleaned target)
    validate_cmd = [
        "python",
        str(VALIDATE_SCRIPT),
        "--input",
        str(output_path),
        "--target",
        str(cleaned_target_path),
    ]
    vcode, vout, verr = run_cmd(validate_cmd, cwd=BASE_DIR)
    if vcode != 0:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Validation failed",
                "target": target_filename,
                "output": output_name,
                "stdout": vout[-4000:],
                "stderr": verr[-4000:],
                "cmd": validate_cmd,
            },
        )

    base_url = str(request.base_url).rstrip("/")
    return {
        "status": "success",
        "target": target_filename,
        "output_name": output_name,
        "pdb_url": f"{base_url}/outputs/{output_name}",
        # frontend loads from /targets/<target> which we ensured is cleaned
        "target_url": f"{base_url}/targets/{target_filename}",
        "cleanup_stats": cleanup_stats,
        "inference_logs": {"stdout": out[-2000:], "stderr": err[-2000:]},
        "validation_logs": {"stdout": vout[-2000:], "stderr": verr[-2000:]},
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)