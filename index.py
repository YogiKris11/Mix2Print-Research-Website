"""Vercel FastAPI entrypoint for the Mix2Print research website."""
from pathlib import Path
import csv

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from efficient_model import MODEL as HYBRID_MODEL

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def read_materials(path: Path):
    materials = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            _, name = line.split(",", 1)
            materials.append(name.strip())
    return sorted(materials)


MATERIALS = read_materials(DATA / "official_node_vocabulary.txt")
app = FastAPI(title="Mix2Print Research Website", docs_url=None, redoc_url=None)


class Component(BaseModel):
    material: str = Field(min_length=1)
    concentration: float = Field(gt=0)
    unit: str = "wt%"


class PredictionRequest(BaseModel):
    components: list[Component] = Field(min_length=1, max_length=12)
    needle: str = ""
    cells: str = ""
    notes: str = ""


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model": "pressure-corrected hybrid",
        "training_records": HYBRID_MODEL.n_train,
        "materials": len(MATERIALS),
    }


@app.get("/api/materials")
def materials():
    return {"materials": MATERIALS}


@app.get("/api/records")
def records(q: str = "", page: int = Query(1, ge=1)):
    size = 25
    rows = []
    path = DATA / "cect_cleaned_807_source_records.csv"
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                haystack = " ".join(str(v) for v in row.values()).lower()
                if not q or q.lower() in haystack:
                    rows.append(row)
    start = (page - 1) * size
    return {"total": len(rows), "page": page, "page_size": size, "rows": rows[start:start + size]}


@app.post("/api/predict")
def predict(payload: PredictionRequest):
    try:
        request_data = payload.model_dump()
        return HYBRID_MODEL.predict(request_data)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}") from exc


@app.get("/{file_path:path}")
def static_files(file_path: str):
    # Serve the existing single-page website and its local files safely.
    target = (ROOT / file_path).resolve()
    if target != ROOT and ROOT not in target.parents:
        raise HTTPException(status_code=404, detail="Not found")
    if target.is_file():
        return FileResponse(target)
    if not file_path or file_path.endswith("/"):
        return FileResponse(ROOT / "index.html")
    raise HTTPException(status_code=404, detail="Not found")


@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")
