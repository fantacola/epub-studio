import os
import shutil
import base64
import json
import uuid
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import HTMLResponse, FileResponse
import requests

from processor import get_cached_ocr, save_ocr_cache
from orchestrator import PublishingDirector
from openrouter import OpenRouterClient, DEFAULT_ROLES_MODELS, PREMIUM_ROLES_MODELS

app = FastAPI(title="Agentic Digital Publishing System")

DATA_DIR = Path("/app/data")
OUTPUTS_DIR = DATA_DIR / "outputs"
CACHE_DIR = DATA_DIR / "cache"
HISTORY_FILE = DATA_DIR / "history.json"
PROFILES_DIR = Path("/app/profiles")
DEFAULT_CSS = Path("/app/epub.css")

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

LANG_MAP = {
    "de": "German",
    "en": "English",
    "fr": "French",
    "it": "Italian",
    "es": "Spanish"
}

def get_mistral_key():
    return os.environ.get("MISTRAL_API_KEY", "").strip()

def get_openrouter_key():
    return os.environ.get("OPENROUTER_API_KEY", "").strip()

def load_history():
    if HISTORY_FILE.exists():
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []

def save_history(entry):
    history = load_history()
    history.insert(0, entry)
    history = history[:25]
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def index():
    html_file = Path("/app/templates/index.html")
    if html_file.exists():
        return html_file.read_text(encoding="utf-8")
    return "<h1>Agentic Digital Publishing System</h1>"

@app.get("/api/config")
async def get_system_config():
    mistral_configured = bool(get_mistral_key())
    openrouter_configured = bool(get_openrouter_key())
    return {
        "mistral_available": mistral_configured,
        "openrouter_available": openrouter_configured,
        "default_models": DEFAULT_ROLES_MODELS,
        "premium_models": PREMIUM_ROLES_MODELS,
        "profiles": ["cookbook", "general", "novel", "technical", "compact"]
    }

@app.get("/api/history")
async def get_history():
    return load_history()

import threading

TASKS: Dict[str, Dict[str, Any]] = {}

def update_task(task_id: str, stage: Optional[str] = None, message: Optional[str] = None, status: Optional[str] = None, result: Optional[Any] = None, error: Optional[str] = None):
    if task_id not in TASKS:
        TASKS[task_id] = {"status": "processing", "stage": "init", "message": "", "result": None, "error": None}
    if stage is not None:
        TASKS[task_id]["stage"] = stage
    if message is not None:
        TASKS[task_id]["message"] = message
    if status is not None:
        TASKS[task_id]["status"] = status
    if result is not None:
        TASKS[task_id]["result"] = result
    if error is not None:
        TASKS[task_id]["error"] = error

def run_convert_task(
    task_id: str,
    temp_pdf: Path,
    filename: str,
    book_title: str,
    book_author: str,
    book_lang: str,
    selected_profile: str,
    publishing_mode: str,
    resolved_openrouter_key: Optional[str],
    max_budget: float,
    translate_to: str,
    add_to_calibre: bool,
    force_refresh: bool,
    temp_dir: Path
):
    mistral_key = get_mistral_key()
    file_id = None
    from_cache = False
    try:
        update_task(task_id, stage="analyst", message="OCR-Textextraktion wird vorbereitet...")
        # Check OCR Cache
        cached_data = None
        if not force_refresh:
            cached_data = get_cached_ocr(temp_pdf, CACHE_DIR)

        if cached_data:
            from_cache = True
            ocr_data = cached_data
            update_task(task_id, stage="analyst", message=f"Verwende zwischengespeichertes OCR ({len(ocr_data.get('pages', []))} Seiten)...")
        else:
            if not mistral_key:
                raise ValueError("MISTRAL_API_KEY ist für die Dokument-Textextraktion erforderlich.")
            
            update_task(task_id, stage="analyst", message="Lade PDF zu Mistral hoch...")
            headers = {"Authorization": f"Bearer {mistral_key}"}
            with open(temp_pdf, "rb") as f_up:
                files_payload = {"file": (filename, f_up, "application/pdf")}
                up_res = requests.post("https://api.mistral.ai/v1/files", headers=headers, files=files_payload, data={"purpose": "ocr"})
            
            if up_res.status_code not in (200, 201):
                raise ValueError(f"Mistral Upload fehlgeschlagen: {up_res.text}")
            
            file_id = up_res.json().get("id")
            url_res = requests.get(f"https://api.mistral.ai/v1/files/{file_id}/url", headers=headers)
            if url_res.status_code != 200:
                raise ValueError(f"Mistral Signierte URL fehlgeschlagen: {url_res.text}")
            signed_url = url_res.json().get("url")

            update_task(task_id, stage="analyst", message="Führe OCR & multimodale Dokumentanalyse durch...")
            ocr_payload = {
                "model": "mistral-ocr-latest",
                "document": {"type": "document_url", "document_url": signed_url},
                "include_image_base64": True
            }
            ocr_res = requests.post("https://api.mistral.ai/v1/ocr", headers=headers, json=ocr_payload, timeout=600)
            if ocr_res.status_code != 200:
                raise ValueError(f"Mistral OCR fehlgeschlagen: {ocr_res.text}")
            
            ocr_data = ocr_res.json()
            save_ocr_cache(temp_pdf, ocr_data, CACHE_DIR)

        # Extract embedded images to task output directory
        out_task_dir = OUTPUTS_DIR / task_id
        out_task_dir.mkdir(parents=True, exist_ok=True)
        
        for p in ocr_data.get("pages", []):
            for img in p.get("images", []):
                img_id = img.get("id")
                b64 = img.get("image_base64")
                if img_id and b64:
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    img_path = out_task_dir / img_id
                    with open(img_path, "wb") as f_img:
                        f_img.write(base64.b64decode(b64))

        clean_stem = Path(filename).stem

        # RUN PUBLISHING DIRECTOR ORCHESTRATION PIPELINE
        director = PublishingDirector(
            mode=publishing_mode,
            openrouter_key=resolved_openrouter_key,
            max_budget_usd=max_budget or 2.00,
            progress_callback=lambda stage, msg: update_task(task_id, stage=stage, message=msg)
        )

        pub_result = director.execute_publishing_pipeline(
            ocr_data=ocr_data,
            title=book_title,
            author=book_author,
            lang=book_lang,
            output_dir=out_task_dir,
            clean_stem=clean_stem,
            profile=selected_profile,
            profiles_dir=PROFILES_DIR,
            default_css=DEFAULT_CSS,
            pdf_path=temp_pdf,
            translate_to=translate_to
        )

        # Calibre-Web Integration
        calibre_added = False
        if add_to_calibre:
            try:
                calibre_cmd = [
                    "docker", "exec", "calibre-web",
                    "calibredb", "add", f"/app/data/outputs/{task_id}/{clean_stem}.epub",
                    "--with-library", "/books"
                ]
                c_res = subprocess.run(calibre_cmd, capture_output=True, text=True)
                calibre_added = (c_res.returncode == 0)
            except Exception:
                calibre_added = False

        result_entry = {
            "id": task_id,
            "filename": filename,
            "title": pub_result.get("title", book_title),
            "author": pub_result.get("author", book_author),
            "pages": pub_result.get("total_pages", len(ocr_data.get("pages", []))),
            "images": pub_result.get("total_images", 0),
            "profile": pub_result.get("profile", selected_profile),
            "mode": publishing_mode,
            "cached": from_cache,
            "translated": pub_result.get("translated", False),
            "approved": pub_result.get("approved", True),
            "size_kb": pub_result.get("size_kb", 0),
            "review_iterations": pub_result.get("review_iterations", 1),
            "findings": pub_result.get("findings", []),
            "review_history": pub_result.get("review_history", []),
            "preview_images": [f"/api/download/{task_id}/preview/{Path(p).name}" for p in pub_result.get("preview_images", [])],
            "metrics": pub_result.get("metrics"),
            "calibre_added": calibre_added,
            "epub_url": f"/api/download/{task_id}/epub",
            "md_url": f"/api/download/{task_id}/md"
        }

        save_history(result_entry)
        update_task(task_id, status="completed", stage="done", message="Publikationsprozess erfolgreich abgeschlossen.", result=result_entry)

    except Exception as e:
        import traceback
        traceback.print_exc()
        update_task(task_id, status="failed", error=str(e), message=f"Fehler: {str(e)}")
    finally:
        if file_id and mistral_key:
            try:
                requests.delete(f"https://api.mistral.ai/v1/files/{file_id}", headers={"Authorization": f"Bearer {mistral_key}"})
            except Exception:
                pass
        shutil.rmtree(temp_dir, ignore_errors=True)

def run_rework_task(
    task_id: str,
    resolved_openrouter_key: Optional[str],
    selected_profile: str,
    translate_to: str
):
    try:
        update_task(task_id, stage="rework", message="Bereite KI-Nachbesserungsschleife vor...")
        history = load_history()
        entry = next((item for item in history if item["id"] == task_id), None)
        if not entry:
            raise ValueError("Task-Historie nicht gefunden.")

        out_task_dir = OUTPUTS_DIR / task_id
        if not out_task_dir.exists():
            raise ValueError("Task-Verzeichnis nicht gefunden.")

        md_files = list(out_task_dir.glob("*.md"))
        if not md_files:
            raise ValueError("Quelldokument nicht gefunden.")
        
        clean_stem = md_files[0].stem
        
        cached_files = sorted(list(CACHE_DIR.glob("*.json")), key=lambda f: f.stat().st_mtime, reverse=True)
        if not cached_files:
            raise ValueError("Kein OCR-Datensatz im Cache vorhanden.")
        
        ocr_data = json.loads(cached_files[0].read_text(encoding="utf-8"))

        director = PublishingDirector(
            mode="premium",
            openrouter_key=resolved_openrouter_key,
            progress_callback=lambda stage, msg: update_task(task_id, stage=stage, message=msg)
        )

        pub_result = director.execute_publishing_pipeline(
            ocr_data=ocr_data,
            title=entry.get("title", clean_stem),
            author=entry.get("author", "Unbekannt"),
            lang=entry.get("lang", "de"),
            output_dir=out_task_dir,
            clean_stem=clean_stem,
            profile=selected_profile,
            profiles_dir=PROFILES_DIR,
            default_css=DEFAULT_CSS,
            translate_to=translate_to
        )

        entry["title"] = pub_result.get("title", entry.get("title"))
        entry["approved"] = pub_result.get("approved", True)
        entry["translated"] = pub_result.get("translated", False)
        entry["size_kb"] = pub_result.get("size_kb", entry.get("size_kb"))
        entry["findings"] = pub_result.get("findings", [])
        entry["review_history"] = pub_result.get("review_history", [])
        entry["review_iterations"] = pub_result.get("review_iterations", 2)
        entry["preview_images"] = [f"/api/download/{task_id}/preview/{Path(p).name}" for p in pub_result.get("preview_images", [])]
        if pub_result.get("metrics"):
            entry["metrics"] = pub_result.get("metrics")

        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

        update_task(task_id, status="completed", stage="done", message="Nachbesserung erfolgreich abgeschlossen.", result=entry)
    except Exception as e:
        import traceback
        traceback.print_exc()
        update_task(task_id, status="failed", error=str(e), message=f"Fehler: {str(e)}")

@app.get("/api/tasks/{task_id}")
async def get_task_status(task_id: str):
    task = TASKS.get(task_id)
    if not task:
        # Check if it exists in history
        history = load_history()
        entry = next((item for item in history if item["id"] == task_id), None)
        if entry:
            return {
                "status": "completed",
                "stage": "done",
                "message": "Erfolgreich abgeschlossen",
                "result": entry,
                "error": None
            }
        raise HTTPException(status_code=404, detail="Task nicht gefunden.")
    return task

@app.post("/api/convert", status_code=202)
async def convert_and_publish(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    author: Optional[str] = Form("Unbekannt"),
    lang: Optional[str] = Form("de"),
    profile: Optional[str] = Form("cookbook"),
    mode: Optional[str] = Form("professional"), # fast, professional, premium
    openrouter_key: Optional[str] = Form(None),
    max_budget: Optional[float] = Form(2.00),
    translate_to: Optional[str] = Form("none"),
    add_to_calibre: Optional[bool] = Form(False),
    force_refresh: Optional[bool] = Form(False)
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Nur PDF-Dateien werden unterstützt.")

    resolved_openrouter_key = (openrouter_key.strip() if openrouter_key and openrouter_key.strip() else get_openrouter_key())

    task_id = str(uuid.uuid4())[:8]
    clean_stem = Path(file.filename).stem
    book_title = (title.strip() if title and title.strip() else clean_stem)
    book_author = (author.strip() if author and author.strip() else "Unbekannt")
    book_lang = (lang.strip() if lang and lang.strip() else "de")
    selected_profile = profile if profile in ("cookbook", "general", "novel", "technical", "compact") else "cookbook"
    publishing_mode = mode if mode in ("fast", "professional", "premium") else "professional"

    temp_dir = Path(tempfile.mkdtemp(prefix=f"pub_task_{task_id}_"))
    temp_pdf = temp_dir / "input.pdf"

    # Save uploaded input file
    with open(temp_pdf, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    TASKS[task_id] = {
        "status": "processing",
        "stage": "starting",
        "message": "Dokument hochgeladen. Starte Publishing-Workflow...",
        "result": None,
        "error": None
    }

    t = threading.Thread(
        target=run_convert_task,
        kwargs={
            "task_id": task_id,
            "temp_pdf": temp_pdf,
            "filename": file.filename,
            "book_title": book_title,
            "book_author": book_author,
            "book_lang": book_lang,
            "selected_profile": selected_profile,
            "publishing_mode": publishing_mode,
            "resolved_openrouter_key": resolved_openrouter_key,
            "max_budget": max_budget or 2.00,
            "translate_to": translate_to,
            "add_to_calibre": add_to_calibre or False,
            "force_refresh": force_refresh or False,
            "temp_dir": temp_dir
        },
        daemon=True
    )
    t.start()

    return {"task_id": task_id, "status": "processing"}

@app.post("/api/rework/{task_id}", status_code=202)
async def trigger_rework(
    task_id: str,
    openrouter_key: Optional[str] = Form(None),
    profile: Optional[str] = Form(None),
    translate_to: Optional[str] = Form("none")
):
    history = load_history()
    entry = next((item for item in history if item["id"] == task_id), None)
    if not entry:
        raise HTTPException(status_code=404, detail="Task-Historie nicht gefunden.")

    out_task_dir = OUTPUTS_DIR / task_id
    if not out_task_dir.exists():
        raise HTTPException(status_code=404, detail="Task-Verzeichnis nicht gefunden.")

    resolved_openrouter_key = (openrouter_key.strip() if openrouter_key and openrouter_key.strip() else get_openrouter_key())
    selected_profile = profile or entry.get("profile", "cookbook")

    TASKS[task_id] = {
        "status": "processing",
        "stage": "rework",
        "message": "KI-Korrekturschleife gestartet...",
        "result": None,
        "error": None
    }

    t = threading.Thread(
        target=run_rework_task,
        kwargs={
            "task_id": task_id,
            "resolved_openrouter_key": resolved_openrouter_key,
            "selected_profile": selected_profile,
            "translate_to": translate_to
        },
        daemon=True
    )
    t.start()

    return {"task_id": task_id, "status": "processing"}

@app.get("/api/download/{task_id}/{file_type}")
async def download_file(task_id: str, file_type: str):
    task_dir = OUTPUTS_DIR / task_id
    if not task_dir.exists():
        raise HTTPException(status_code=404, detail="Task nicht gefunden.")

    if file_type == "epub":
        epubs = list(task_dir.glob("*.epub"))
        if not epubs:
            raise HTTPException(status_code=404, detail="EPUB-Datei nicht gefunden.")
        return FileResponse(epubs[0], filename=epubs[0].name, media_type="application/epub+zip")
    elif file_type == "md":
        mds = list(task_dir.glob("*.md"))
        if not mds:
            raise HTTPException(status_code=404, detail="Markdown-Datei nicht gefunden.")
        return FileResponse(mds[0], filename=mds[0].name, media_type="text/markdown")
    else:
        raise HTTPException(status_code=400, detail="Ungültiger Dateityp.")

@app.get("/api/download/{task_id}/preview/{image_name}")
async def get_preview_image(task_id: str, image_name: str):
    preview_file = OUTPUTS_DIR / task_id / "previews" / image_name
    if not preview_file.exists():
        raise HTTPException(status_code=404, detail="Vorschaubild nicht gefunden.")
    return FileResponse(preview_file, media_type="image/png")
