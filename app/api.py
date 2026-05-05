from fastapi import APIRouter, File, UploadFile, BackgroundTasks, Request, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Dict
import numpy as np
import cv2
import json
import uuid
import logging
import os
import mimetypes
from insightface.utils import face_align as fa

from app.face_engine import (
    detect_faces_in_image,
    recognize_image,
    extract_faces_from_folder,
    auto_cluster_unknown_faces,
    run_maintenance_cycle,
    register_person_flow,
    register_webcam_flow,
    analyze_frame_logic,
    expand_identities,
    expand_identities_for_person,
    expand_all_stable_identities,
    get_face_app
)

from app.face_db import (
    promote_identity,
    get_system_metrics,
    create_event,
    detect_identity_merges,
    get_conn,
    release_conn,
)


router = APIRouter(
    prefix="/api",
    tags=["Face Recognition API"]
)


IMAGES_FOLDER = "/app/images"

def sync_db_with_disk(event_id: int):
    """
    Ensures DB only contains images that actually exist on disk.
    Removes stale DB entries.
    """
    logging.info(f"[SYNC] Starting DB ↔ Disk sync for event {event_id}")

    if not os.path.exists(IMAGES_FOLDER):
        logging.warning("[SYNC] Images folder does not exist")
        return

    disk_files = set(os.listdir(IMAGES_FOLDER))

    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        SELECT id, image_name
        FROM images
        WHERE event_id = %s
    """, (event_id,))

    rows = cur.fetchall()

    deleted = 0

    for img_id, name in rows :
        if name not in disk_files and name.lower() not in {f.lower() for f in disk_files}:
            cur.execute("DELETE FROM images WHERE id = %s", (img_id,))
            deleted += 1

    conn.commit()
    cur.close()
    release_conn(conn)

    logging.info(f"[SYNC] Completed. Removed {deleted} stale entries.")


pipeline_status_store: Dict[str, dict] = {}

@router.get("/pipeline/status/{event_id}")
def get_pipeline_status(event_id: int):
    status = pipeline_status_store.get(str(event_id), {"status": "idle"})
    # Also return current metrics
    metrics = get_system_metrics(event_id)
    return {**status, **metrics}


def _run_pipeline(event_id: int, folder_path: str):
    key = str(event_id)
    pipeline_status_store[key] = {"status": "running", "step": "syncing"}
    sync_db_with_disk(event_id)
    pipeline_status_store[key]["step"] = "extracting"

    try:
        result = extract_faces_from_folder(event_id, folder_path)
        logging.info(f"[Pipeline] Extraction: {result}")
        pipeline_status_store[key]["step"] = "clustering"
    except Exception as e:
        logging.error(f"[Pipeline] Extraction failed: {e}")
        pipeline_status_store[key] = {"status": "failed", "error": str(e)}
        return

    try:
        auto_cluster_unknown_faces(event_id)
        pipeline_status_store[key]["step"] = "expanding"
    except Exception as e:
        logging.error(f"[Pipeline] Clustering failed: {e}")

    try:
        expand_identities(event_id, threshold=0.50)
        pipeline_status_store[key]["step"] = "promoting"
    except Exception as e:
        logging.error(f"[Pipeline] Expand failed: {e}")

    try:
        promote_identity(event_id)
        pipeline_status_store[key]["step"] = "merging"
    except Exception as e:
        logging.error(f"[Pipeline] Promote failed: {e}")

    try:
        detect_identity_merges(event_id)
        pipeline_status_store[key]["step"] = "deep_expand"   # NEW STEP
    except Exception as e:
        logging.error(f"[Pipeline] Merge failed: {e}")

    try:
        expand_all_stable_identities(event_id, threshold=0.50)
        pipeline_status_store[key]["step"] = "second_pass"
    except Exception as e:
        logging.error(f"[Pipeline] Deep expand failed: {e}")

    try:
        expand_identities(event_id, threshold=0.45)
    except Exception as e:
        logging.error(f"[Pipeline] Second pass failed: {e}")

    pipeline_status_store[key] = {"status": "complete"}
    logging.info(f"[Pipeline] Complete for event {event_id}")


# =====================================================
# HEALTH CHECK
# =====================================================

@router.get("/health")
def health():
    return {"status": "ok"}


# =====================================================
# EVENT CREATION
# =====================================================

class EventCreateRequest(BaseModel):
    name: str


@router.post("/events")
def create_new_event(request: EventCreateRequest):
    event_id = create_event(request.name)
    return {
        "message": "Event created successfully",
        "event_id": event_id
    }


# =====================================================
# FACE DETECTION
# =====================================================

@router.post("/detect/{event_id}")
async def detect_image(event_id: int, file: UploadFile = File(...)):
    image_bytes = await file.read()
    return detect_faces_in_image(event_id, image_bytes)


# =====================================================
# BULK EXTRACTION (ADMIN)
# =====================================================

class ExtractionRequest(BaseModel):
    folder_path: str


@router.post("/admin/extract/{event_id}")
def bulk_extract(event_id: int, request: ExtractionRequest):
    return extract_faces_from_folder(event_id, request.folder_path)


# =====================================================
# AUTO CLUSTER
# =====================================================

@router.post("/admin/auto-cluster/{event_id}")
def run_auto_cluster(event_id: int, background_tasks: BackgroundTasks):
    background_tasks.add_task(auto_cluster_unknown_faces, event_id)
    return {"status": "auto clustering started in background"}


# =====================================================
# PROMOTE STABLE IDENTITIES
# =====================================================

@router.post("/admin/promote/{event_id}")
def promote_identities(event_id: int):
    promoted = promote_identity(event_id)
    return {"promoted_identities": promoted}


# =====================================================
# FULL MAINTENANCE CYCLE
# =====================================================

@router.post("/admin/maintenance/{event_id}")
def run_maintenance(event_id: int, background_tasks: BackgroundTasks):
    background_tasks.add_task(run_maintenance_cycle, event_id)
    return {"status": "maintenance started in background"}


# =====================================================
# GET ALL EMBEDDINGS
# =====================================================

@router.get("/get-all-embeddings/{event_id}")
def get_all_embeddings(event_id: int):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        SELECT person_name, centroid_embedding
        FROM identities
        WHERE status = 'stable'
            AND event_id = %s
    """, (event_id,))

    rows = cur.fetchall()
    cur.close()
    release_conn(conn)

    result = []
    for r in rows:
        embedding = r[1]

        if hasattr(embedding, 'tolist'):
            embedding = embedding.tolist()
        elif hasattr(embedding, '__iter__') and not isinstance(embedding, (str, list)):
            embedding = list(embedding)
        elif isinstance(embedding, str):
            embedding = json.loads(embedding)

        result.append({
            "name": r[0],
            "embedding": embedding
        })

    return result


# =====================================================
# REGISTRATION
# =====================================================

@router.post("/register/{event_id}")
async def register_person(
    event_id: int,
    name: str,
    file: UploadFile = File(...)
):
    image_bytes = await file.read()
    return register_person_flow(event_id, name, image_bytes)


# =====================================================
# WEBCAM REGISTRATION
# =====================================================

@router.post("/register-webcam/{event_id}")
async def register_webcam(
    event_id: int,
    name: str,
    files: List[UploadFile] = File(...)
):
    if len(files) > 20:
        return {"error": "Too many frames (max 20 allowed)"}
    if len(files) == 0:
        return {"error": "No frames received"}

    # Check if this person is already registered by name first
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT id, person_name, status
        FROM identities
        WHERE event_id = %s
          AND LOWER(TRIM(person_name)) = LOWER(TRIM(%s))
        LIMIT 1
    """, (event_id, name))
    existing_row = cur.fetchone()
    cur.close()
    release_conn(conn)

    if existing_row:
        # Person already exists - just return their identity_id
        # without creating a duplicate
        return {
            "identity_id": existing_row[0],
            "frames_used": 0,
            "status": "already_registered",
            "pose_distribution": {"center": 0, "left": 0, "right": 0}
        }

    return register_webcam_flow(event_id, name, files)


# =====================================================
# TAG APPEARANCE
# =====================================================

@router.post("/tag-appearance")
def tag_appearance(data: dict):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO appearances (event_id, name)
        VALUES (%s, %s)
    """, (data["event_id"], data["name"]))

    conn.commit()
    cur.close()
    release_conn(conn)

    return {"status": "ok"}


# =====================================================
# ANALYZE FRAME
# =====================================================

@router.post("/analyze-frame/{event_id}")
async def analyze_frame(event_id: int, file: UploadFile = File(...)):
    image_bytes = await file.read()
    return analyze_frame_logic(event_id, image_bytes)


# =====================================================
# FACE RECOGNITION
# =====================================================

@router.post("/recognize/{event_id}")
async def recognize(event_id: int, file: UploadFile = File(...)):
    image_bytes = await file.read()
    return recognize_image(event_id, image_bytes)


# =====================================================
# SYSTEM METRICS
# =====================================================

@router.get("/metrics/{event_id}")
def metrics(event_id: int):
    return get_system_metrics(event_id)



# In-memory frame buffer - keyed by session token
frame_buffer: Dict[str, list] = {}

@router.post("/frame-buffer/store/{token}")
async def store_frames(token: str, request: Request):
    body = await request.json()
    frames = body.get("frames", [])
    frame_buffer[token] = frames
    return {"stored": len(frames), "token": token}

@router.get("/frame-buffer/retrieve/{token}")
def retrieve_frames(token: str):
    frames = frame_buffer.pop(token, None)
    if frames is None:
        return {"status": "pending", "frames": []}
    return {"status": "ready", "frames": frames}

@router.delete("/frame-buffer/clear/{token}")
def clear_frames(token: str):
    frame_buffer.pop(token, None)
    return {"status": "cleared"}



# Debug identities

@router.get("/debug/identities/{event_id}")
def debug_identities(event_id: int):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT id, person_name, embedding_count, status, stability_score
        FROM identities
        WHERE event_id = %s
    """, (event_id,))
    rows = cur.fetchall()
    cur.close()
    release_conn(conn)
    return [
        {
            "id": r[0],
            "name": r[1],
            "embedding_count": r[2],
            "status": r[3],
            "stability_score": r[4]
        }
        for r in rows
    ]



# Get all photos for a specific identity

@router.get("/identities/{event_id}")
def get_identities(event_id: int):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        SELECT id, person_name, embedding_count, status, stability_score
        FROM identities
        WHERE event_id = %s
        ORDER BY embedding_count DESC
    """, (event_id,))

    rows = cur.fetchall()
    cur.close()
    release_conn(conn)

    return [
        {
            "id": r[0],
            "name": r[1],
            "embedding_count": r[2],
            "status": r[3],
            "stability_score": float(r[4])
        }
        for r in rows
    ]


@router.get("/identity/{identity_id}/photos")
def get_photos_for_identity(identity_id: int):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        SELECT DISTINCT ON (LOWER(TRIM(im.image_name))) im.image_name
        FROM face_instances fi
        JOIN images im ON im.id = fi.image_id
        WHERE fi.identity_id = %s
        ORDER BY LOWER(TRIM(im.image_name)), im.image_name
    """, (identity_id,))

    rows = cur.fetchall()
    cur.close()
    release_conn(conn)

    return {
        "identity_id": identity_id,
        "photos": [r[0] for r in rows],
        "total": len(rows)
    }


@router.post("/pipeline/run/{event_id}")
def run_full_pipeline(event_id: int, request: ExtractionRequest, background_tasks: BackgroundTasks):
    background_tasks.add_task(_run_pipeline, event_id, request.folder_path)
    return {"status": "pipeline started in background", "event_id": event_id}


@router.post("/identity/{identity_id}/expand/{event_id}")
def expand_for_person(
    identity_id: int,
    event_id: int,
    threshold: float = 0.55
):
    result = expand_identities_for_person(event_id, identity_id, threshold)
    return result


@router.post("/check-face-exists/{event_id}")
async def check_face_exists(event_id: int, file: UploadFile = File(...)):

    image_bytes = await file.read()
    app = get_face_app()

    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        return {"exists": False}

    faces = app.get(img)
    if not faces:
        return {"exists": False, "reason": "no_face"}

    face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
    aligned = fa.norm_crop(img, landmark=face.kps)
    embedding = app.models['recognition'].get_feat(aligned).flatten()
    embedding = embedding / np.linalg.norm(embedding)

    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT ie.identity_id, i.person_name,
               MAX(1 - (ie.embedding <=> %s::vector)) AS best_sim
        FROM identity_embeddings ie
        JOIN identities i ON i.id = ie.identity_id
        WHERE i.event_id = %s
          AND i.status = 'stable'
          AND NOT i.person_name LIKE 'Pending_%%'
        GROUP BY ie.identity_id, i.person_name
        ORDER BY best_sim DESC
        LIMIT 1
    """, (embedding.tolist(), event_id))

    row = cur.fetchone()
    cur.close()
    release_conn(conn)

    if row:
        sim = float(row[2])
        # ✅ Lowered from 0.55 to 0.50, and exclude Pending_ identities
        if sim >= 0.50:
            return {
                "exists": True,
                "identity_id": row[0],
                "name": row[1],
                "similarity": sim
            }
        # ✅ Return best_sim even when not matched — UI can show confidence
        return {"exists": False, "best_sim": sim}

    return {"exists": False}


@router.post("/add-photos/{event_id}")
async def add_photos_endpoint(
    event_id: int,
    files: List[UploadFile] = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks()
):
    """Upload photos via API (alternative to direct disk write)."""
    import re as _re
    import shutil

    IMAGES_BASE = "/app/images"
    saved = []

    for file in files:
        safe_name = _re.sub(r'[^\w\-_\.]', '_', file.filename).strip('_')
        if not safe_name:
            safe_name = f"photo_{uuid.uuid4().hex[:8]}.jpg"
        dest = os.path.join(IMAGES_BASE, safe_name)
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
        saved.append(safe_name)

    background_tasks.add_task(_run_pipeline, event_id, IMAGES_BASE)

    return {"uploaded": len(saved), "files": saved}


IMAGES_FOLDER = "/app/images"

@router.get("/image/{filename}")
def serve_image(filename: str):

    if ".." in filename or filename.startswith("/"):
        raise HTTPException(status_code=400, detail="Invalid filename")

    # 🔥 Handle missing extension
    possible_files = [
        filename,
        filename + ".jpg",
        filename + ".jpeg",
        filename + ".png",
        filename + ".webp"
    ]

    file_path = None

    for f in possible_files:
        path = os.path.join(IMAGES_FOLDER, f)
        if os.path.exists(path):
            file_path = path
            break

    if not file_path:
        raise HTTPException(status_code=404, detail=f"Image not found: {filename}")

    mime_type, _ = mimetypes.guess_type(file_path)

    return FileResponse(
        file_path,
        media_type=mime_type or "application/octet-stream",
        headers={"Cache-Control": "public, max-age=86400"}
    )


IMAGE_DIR = "/app/images"

def resolve_filename(filename: str):
    # Try exact match
    path = os.path.join(IMAGE_DIR, filename)
    if os.path.exists(path):
        return path

    # Try reverse-cleaning
    fixed = filename.replace("__", " (").replace("_", " ") + ")"
    fixed = fixed.replace(" ()", "")  # safety

    path = os.path.join(IMAGE_DIR, fixed)
    if os.path.exists(path):
        return path

    return None


@router.get("/api/image/{filename}")
def get_image(filename: str):
    path = resolve_filename(filename)

    if not path:
        raise HTTPException(status_code=404, detail="Image not found")

    return FileResponse(path)


@router.post("/admin/force-link/{event_id}/{identity_id}")
def force_link_by_threshold(
    event_id: int,
    identity_id: int,
    threshold: float = 0.48
):
    conn = get_conn()
    cur = conn.cursor()

    # Get centroid
    cur.execute(
        "SELECT centroid_embedding FROM identities WHERE id = %s",
        (identity_id,)
    )
    row = cur.fetchone()
    if not row:
        cur.close()
        release_conn(conn)
        return {"error": "identity not found"}

    centroid = row[0]

    cur.execute("""
        WITH candidates AS (
            SELECT fi.id
            FROM face_instances fi
            WHERE fi.event_id = %s
              AND (fi.identity_id IS NULL OR fi.identity_id != %s)
              AND (1 - (fi.embedding <=> %s::vector)) >= %s
        )
        UPDATE face_instances
        SET identity_id = %s,
            matched = TRUE
        WHERE id IN (SELECT id FROM candidates)
        RETURNING id
    """, (event_id, identity_id, centroid, threshold, identity_id))

    updated = cur.fetchall()
    conn.commit()
    cur.close()
    release_conn(conn)

    return {
        "linked": len(updated),
        "threshold_used": threshold
    }


@router.post("/admin/rebuild-centroid/{event_id}/{identity_id}")
def rebuild_centroid(event_id: int, identity_id: int):
    """
    Recompute centroid from the top-N highest-confidence
    face_instances already linked to this identity.
    Run this after force-link to get a better centroid.
    """
    conn = get_conn()
    cur = conn.cursor()

    # Get current centroid as anchor
    cur.execute(
        "SELECT centroid_embedding FROM identities WHERE id = %s",
        (identity_id,)
    )
    row = cur.fetchone()
    if not row:
        cur.close(); release_conn(conn)
        return {"error": "not found"}

    current_centroid = row[0]

    # Get top 50 highest-similarity face instances already linked
    cur.execute("""
        SELECT fi.embedding,
               1 - (fi.embedding <=> %s::vector) as sim
        FROM face_instances fi
        WHERE fi.identity_id = %s
          AND fi.event_id = %s
        ORDER BY sim DESC
        LIMIT 50
    """, (current_centroid, identity_id, event_id))

    rows = cur.fetchall()

    if len(rows) < 5:
        cur.close(); release_conn(conn)
        return {"error": "not enough confirmed faces to rebuild"}

    import numpy as np
    embeddings = np.array([r[0] for r in rows], dtype=np.float32)
    sims       = np.array([float(r[1]) for r in rows])

    # Weight by similarity — better matches count more
    weights = sims / sims.sum()
    new_centroid = np.average(embeddings, axis=0, weights=weights)
    new_centroid = new_centroid / np.linalg.norm(new_centroid)

    cur.execute("""
        UPDATE identities
        SET centroid_embedding = %s, updated_at = NOW()
        WHERE id = %s
    """, (new_centroid.tolist(), identity_id))
    conn.commit()
    cur.close()
    release_conn(conn)

    return {"rebuilt_from": len(rows), "avg_sim": float(sims.mean())}


@router.get("/photos/metadata/{event_id}/{identity_id}")
def get_photos_with_metadata(event_id: int, identity_id: int):
    from PIL import Image as PILImage
    from PIL.ExifTags import TAGS, GPSTAGS
    from datetime import datetime as dt_cls

    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT DISTINCT im.image_name
        FROM face_instances fi
        JOIN images im ON im.id = fi.image_id
        WHERE fi.identity_id = %s
        ORDER BY im.image_name
    """, (identity_id,))
    rows = cur.fetchall()
    cur.close()
    release_conn(conn)

    # Build case-insensitive disk map once — not inside the loop
    try:
        disk_map = {f.lower(): f for f in os.listdir(IMAGES_FOLDER)}
    except Exception:
        disk_map = {}

    def resolve_path(name):
        exact = os.path.join(IMAGES_FOLDER, name)
        if os.path.exists(exact):
            return exact
        real = disk_map.get(name.lower())
        if real:
            return os.path.join(IMAGES_FOLDER, real)
        return None

    def get_exif_data(img_path):
        try:
            img = PILImage.open(img_path)
            raw = img._getexif()
            if not raw:
                return {}
            return {TAGS.get(k, k): v for k, v in raw.items()}
        except Exception:
            return {}

    def parse_gps(exif):
        gps_raw = exif.get("GPSInfo")
        if not gps_raw:
            return None, None
        try:
            gps = {GPSTAGS.get(k, k): v for k, v in gps_raw.items()}
            def to_deg(vals):
                return float(vals[0]) + float(vals[1])/60 + float(vals[2])/3600
            lat = to_deg(gps.get("GPSLatitude", [0,0,0]))
            lon = to_deg(gps.get("GPSLongitude", [0,0,0]))
            if gps.get("GPSLatitudeRef")  == "S": lat = -lat
            if gps.get("GPSLongitudeRef") == "W": lon = -lon
            return round(lat, 6), round(lon, 6)
        except Exception:
            return None, None

    def parse_datetime(exif, img_path):
        # Try EXIF first
        dt_str = exif.get("DateTimeOriginal") or exif.get("DateTime")
        if dt_str:
            try:
                return dt_cls.strptime(
                    str(dt_str).strip(), "%Y:%m:%d %H:%M:%S"
                ).isoformat(), False
            except Exception:
                pass
        # Fallback to file modification time
        try:
            mtime = os.path.getmtime(img_path)
            return dt_cls.fromtimestamp(mtime).isoformat(), True
        except Exception:
            return None, False

    results = []
    for (name,) in rows:
        img_path = resolve_path(name)
        if not img_path:
            results.append({
                "name": name,
                "datetime": None,
                "dt_estimated": False,
                "lat": None,
                "lon": None,
            })
            continue

        exif = get_exif_data(img_path)
        lat, lon = parse_gps(exif)
        dt, estimated = parse_datetime(exif, img_path)

        results.append({
            "name": name,
            "datetime": dt,
            "dt_estimated": estimated,
            "lat": lat,
            "lon": lon,
        })

    results.sort(key=lambda x: x["datetime"] or "9999")
    return results

