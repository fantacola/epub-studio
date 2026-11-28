import base64
import json
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from openrouter import DEFAULT_ROLES_MODELS, OpenRouterClient, PREMIUM_ROLES_MODELS
from orchestrator import PublishingDirector
from processor import compute_file_hash, extract_digital_pdf_as_ocr_data, get_cached_ocr, save_ocr_cache

app = FastAPI(title="Agentic Digital Publishing System")

DATA_DIR = Path("/app/data")
OUTPUTS_DIR = DATA_DIR / "outputs"
CACHE_DIR = DATA_DIR / "cache"
HISTORY_FILE = DATA_DIR / "history.json"
PROFILES_DIR = Path("/app/profiles")
DEFAULT_CSS = Path("/app/epub.css")

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_LOCK = threading.Lock()
TASKS_LOCK = threading.Lock()
TASKS: Dict[str, Dict[str, Any]] = {}


def get_mistral_key() -> str:
    return os.environ.get("MISTRAL_API_KEY", "").strip()


def get_openrouter_key() -> str:
    return os.environ.get("OPENROUTER_API_KEY", "").strip()


def _write_history_atomic(history: List[Dict[str, Any]]) -> None:
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=HISTORY_FILE.parent, prefix=".history_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, HISTORY_FILE)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def load_history() -> List[Dict[str, Any]]:
    with HISTORY_LOCK:
        if HISTORY_FILE.exists():
            try:
                with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return []
        return []


def save_history(entry: Dict[str, Any]) -> None:
    with HISTORY_LOCK:
        history: List[Dict[str, Any]] = []
        if HISTORY_FILE.exists():
            try:
                with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                    history = json.load(f)
            except Exception:
                history = []
        history.insert(0, entry)
        history = history[:25]
        _write_history_atomic(history)


def update_history_entry(task_id: str, updated_fields: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    with HISTORY_LOCK:
        if not HISTORY_FILE.exists():
            return None
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                history = json.load(f)
        except Exception:
            return None

        entry = next((item for item in history if item.get("id") == task_id), None)
        if not entry:
            return None
        entry.update(updated_fields)
        _write_history_atomic(history)
        return dict(entry)


@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def index():
    html_file = Path("/app/templates/index.html")
    if html_file.exists():
        return html_file.read_text(encoding="utf-8")
    return "<h1>Agentic Digital Publishing System</h1>"


@app.get("/api/config")
async def get_system_config():
    return {
        "mistral_available": bool(get_mistral_key()),
        "openrouter_available": bool(get_openrouter_key()),
        "default_models": DEFAULT_ROLES_MODELS,
        "premium_models": PREMIUM_ROLES_MODELS,
        "profiles": ["cookbook", "general", "novel", "technical", "compact"],
        "extraction_modes": ["mistral_ocr", "text_layer"],
    }


@app.get("/api/history")
async def get_history():
    return load_history()


def update_task(
    task_id: str,
    stage: Optional[str] = None,
    message: Optional[str] = None,
    status: Optional[str] = None,
    result: Optional[Any] = None,
    error: Optional[str] = None,
) -> None:
    with TASKS_LOCK:
        if task_id not in TASKS:
            TASKS[task_id] = {
                "status": "processing",
                "stage": "init",
                "message": "",
                "result": None,
                "error": None,
            }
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
    temp_dir: Path,
    extraction_mode: str = "mistral_ocr",
):
    mistral_key = get_mistral_key()
    file_id = None
    from_cache = False
    used_extraction_mode = extraction_mode

    try:
        update_task(task_id, stage="analyst", message="Textextraktion wird vorbereitet...")
        source_hash = compute_file_hash(temp_pdf)
        cache_filename = f"{source_hash}.json"

        # Prefer local pdftotext extraction if explicitly requested or when no Mistral key is set
        if extraction_mode == "text_layer" or not mistral_key:
            text_cache_file = CACHE_DIR / f"{source_hash}_text.json"
            if not force_refresh and text_cache_file.exists():
                ocr_data = json.loads(text_cache_file.read_text(encoding="utf-8"))
                from_cache = True
                used_extraction_mode = "text_layer"
                cache_filename = text_cache_file.name
                update_task(task_id, stage="analyst", message=f"Verwende zwischengespeicherte PDF-Textebene ({len(ocr_data.get('pages', []))} Seiten)...")
            else:
                digital_data = extract_digital_pdf_as_ocr_data(temp_pdf)
                if digital_data is not None:
                    ocr_data = digital_data
                    used_extraction_mode = "text_layer"
                    cache_filename = text_cache_file.name
                    text_cache_file.write_text(json.dumps(ocr_data, ensure_ascii=False), encoding="utf-8")
                    update_task(task_id, stage="analyst", message=f"Digitale PDF-Textebene lokal extrahiert ({len(ocr_data.get('pages', []))} Seiten)...")
                elif extraction_mode == "text_layer" and not mistral_key:
                    raise ValueError("PDF enthält keine digitale Textebene (Scan) und MISTRAL_API_KEY fehlt.")
                else:
                    ocr_data = None
        else:
            ocr_data = None

        if ocr_data is None:
            used_extraction_mode = "mistral_ocr"
            cache_filename = f"{source_hash}.json"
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
                    "include_image_base64": True,
                }
                ocr_res = requests.post("https://api.mistral.ai/v1/ocr", headers=headers, json=ocr_payload, timeout=600)
                if ocr_res.status_code != 200:
                    raise ValueError(f"Mistral OCR fehlgeschlagen: {ocr_res.text}")

                ocr_data = ocr_res.json()
                save_ocr_cache(temp_pdf, ocr_data, CACHE_DIR)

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

        director = PublishingDirector(
            mode=publishing_mode,
            openrouter_key=resolved_openrouter_key,
            max_budget_usd=max_budget or 2.00,
            progress_callback=lambda stage, msg: update_task(task_id, stage=stage, message=msg),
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
            translate_to=translate_to,
        )

        calibre_added = False
        if add_to_calibre:
            try:
                calibre_cmd = [
                    "docker", "exec", "calibre-web",
                    "calibredb", "add", f"/app/data/outputs/{task_id}/{clean_stem}.epub",
                    "--with-library", "/books",
                ]
                c_res = subprocess.run(calibre_cmd, capture_output=True, text=True)
                calibre_added = (c_res.returncode == 0)
            except Exception:
                calibre_added = False

        result_entry = {
            "id": task_id,
            "source_hash": source_hash,
            "cache_file": cache_filename,
            "extraction_mode": used_extraction_mode,
            "filename": filename,
            "title": pub_result.get("title", book_title),
            "author": pub_result.get("author", book_author),
            "lang": book_lang,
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
            "md_url": f"/api/download/{task_id}/md",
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
    translate_to: str,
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

        cache_file_name = entry.get("cache_file")
        source_hash = entry.get("source_hash")
        if cache_file_name:
            cache_file = CACHE_DIR / cache_file_name
            if not cache_file.exists():
                raise ValueError(f"OCR-Cache für Task {task_id} ({cache_file_name}) nicht gefunden.")
        elif source_hash:
            cache_file = CACHE_DIR / f"{source_hash}.json"
            if not cache_file.exists():
                raise ValueError(f"OCR-Cache für Task {task_id} ({source_hash[:8]}) nicht gefunden.")
        else:
            cached_files = list(CACHE_DIR.glob("*.json"))
            if len(cached_files) == 1:
                cache_file = cached_files[0]
            else:
                raise ValueError(
                    f"Task {task_id} besitzt keinen eindeutigen source_hash im Verlauf; "
                    "bitte das PDF einmal neu konvertieren."
                )

        ocr_data = json.loads(cache_file.read_text(encoding="utf-8"))

        director = PublishingDirector(
            mode="fast",
            openrouter_key=resolved_openrouter_key,
            progress_callback=lambda stage, msg: update_task(task_id, stage=stage, message=msg),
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
            translate_to=translate_to,
        )

        updated_fields = {
            "title": pub_result.get("title", entry.get("title")),
            "approved": pub_result.get("approved", True),
            "translated": pub_result.get("translated", False),
            "size_kb": pub_result.get("size_kb", entry.get("size_kb")),
            "findings": pub_result.get("findings", []),
            "review_history": pub_result.get("review_history", []),
            "review_iterations": pub_result.get("review_iterations", 1),
            "preview_images": [f"/api/download/{task_id}/preview/{Path(p).name}" for p in pub_result.get("preview_images", [])],
        }
        if pub_result.get("metrics"):
            updated_fields["metrics"] = pub_result.get("metrics")

        updated_entry = update_history_entry(task_id, updated_fields) or {**entry, **updated_fields}
        update_task(task_id, status="completed", stage="done", message="Nachbesserung erfolgreich abgeschlossen.", result=updated_entry)
    except Exception as e:
        import traceback
        traceback.print_exc()
        update_task(task_id, status="failed", error=str(e), message=f"Fehler: {str(e)}")


@app.get("/api/tasks/{task_id}")
async def get_task_status(task_id: str):
    with TASKS_LOCK:
        task = dict(TASKS[task_id]) if task_id in TASKS else None
    if not task:
        history = load_history()
        entry = next((item for item in history if item["id"] == task_id), None)
        if entry:
            return {
                "status": "completed",
                "stage": "done",
                "message": "Erfolgreich abgeschlossen",
                "result": entry,
                "error": None,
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
    mode: Optional[str] = Form("professional"),
    openrouter_key: Optional[str] = Form(None),
    max_budget: Optional[float] = Form(2.00),
    translate_to: Optional[str] = Form("none"),
    add_to_calibre: Optional[bool] = Form(False),
    force_refresh: Optional[bool] = Form(False),
    extraction_mode: Optional[str] = Form("mistral_ocr"),
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Nur PDF-Dateien werden unterstützt.")

    resolved_openrouter_key = openrouter_key.strip() if openrouter_key and openrouter_key.strip() else get_openrouter_key()

    task_id = str(uuid.uuid4())[:8]
    clean_stem = Path(file.filename).stem
    book_title = title.strip() if title and title.strip() else clean_stem
    book_author = author.strip() if author and author.strip() else "Unbekannt"
    book_lang = lang.strip() if lang and lang.strip() else "de"
    selected_profile = profile if profile in ("cookbook", "general", "novel", "technical", "compact") else "cookbook"
    publishing_mode = mode if mode in ("fast", "professional", "premium") else "professional"

    temp_dir = Path(tempfile.mkdtemp(prefix=f"pub_task_{task_id}_"))
    temp_pdf = temp_dir / "input.pdf"

    with open(temp_pdf, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    update_task(
        task_id,
        status="processing",
        stage="starting",
        message="Dokument hochgeladen. Starte Publishing-Workflow...",
        result=None,
        error=None,
    )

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
            "temp_dir": temp_dir,
            "extraction_mode": extraction_mode if extraction_mode in ("mistral_ocr", "text_layer") else "mistral_ocr",
        },
        daemon=True,
    )
    t.start()

    return {"task_id": task_id, "status": "processing"}


@app.post("/api/rework/{task_id}", status_code=202)
async def trigger_rework(
    task_id: str,
    openrouter_key: Optional[str] = Form(None),
    profile: Optional[str] = Form(None),
    translate_to: Optional[str] = Form("none"),
):
    history = load_history()
    entry = next((item for item in history if item["id"] == task_id), None)
    if not entry:
        raise HTTPException(status_code=404, detail="Task-Historie nicht gefunden.")

    out_task_dir = OUTPUTS_DIR / task_id
    if not out_task_dir.exists():
        raise HTTPException(status_code=404, detail="Task-Verzeichnis nicht gefunden.")

    resolved_openrouter_key = openrouter_key.strip() if openrouter_key and openrouter_key.strip() else get_openrouter_key()
    selected_profile = profile or entry.get("profile", "cookbook")

    update_task(
        task_id,
        status="processing",
        stage="rework",
        message="KI-Korrekturschleife gestartet...",
        result=None,
        error=None,
    )

    t = threading.Thread(
        target=run_rework_task,
        kwargs={
            "task_id": task_id,
            "resolved_openrouter_key": resolved_openrouter_key,
            "selected_profile": selected_profile,
            "translate_to": translate_to,
        },
        daemon=True,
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
