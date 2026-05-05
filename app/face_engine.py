import os
import cv2
import numpy as np
import uuid
from insightface.app import FaceAnalysis
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import normalize
from insightface.utils import face_align
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import logging
from PIL import Image as PILImage
import io
from collections import defaultdict
import re as _re

from app.face_db import (
    insert_face_instance,
    fetch_unmatched_embeddings,
    create_identity,
    assign_faces_to_identity,
    update_identity_stability,
    get_all_identity_centroids,
    merge_identities,
    recognize_identity,
    recognize_identity_multi,
    get_identity,
    update_centroid,
    promote_identity,
    detect_identity_merges,
    update_identity_name,
    insert_identity_embedding,
    get_conn,
    release_conn
)


# =========================================
# FACE QUALITY FILTERS
# =========================================

def is_blurry(face_crop, threshold=100.0):
    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    variance = cv2.Laplacian(gray, cv2.CV_64F).var()
    return variance < threshold


def compute_face_quality(face_crop, det_score):

    gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)

    # blur score
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    # normalize blur
    blur_score = min(blur_score / 200, 1.0)

    # combine with detection confidence
    quality = (0.6 * det_score) + (0.4 * blur_score)

    return quality

# =========================================
# GLOBAL MODEL
# =========================================

face_app = None


def get_face_app():
    global face_app
    if face_app is None:
        face_app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"],
            allowed_modules=["detection", "recognition"]
        )
        face_app.prepare(ctx_id=0, det_size=(1280, 1280))
    return face_app


# Thread-local storage for face app instances
_thread_local = threading.local()

def get_face_app_thread():
    """Get or create a face app instance for the current thread."""
    if not hasattr(_thread_local, 'app'):
        _thread_local.app = FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"],
            allowed_modules=["detection", "recognition"]
        )
        _thread_local.app.prepare(ctx_id=0, det_size=(640, 640))
    return _thread_local.app


# =========================================
# PROCESS SINGLE IMAGE
# =========================================

def process_single_image(args):
    event_id, img_path, img_name = args
    try:
        img = cv2.imread(img_path)
        if img is None:
            return 0
        
        # Normalize filename
        safe_name = _re.sub(r'[^\w\-_\.]', '_', img_name).strip('_') or img_name
        # Rename on disk if needed so DB name always matches disk name
        safe_path = os.path.join(os.path.dirname(img_path), safe_name)
        if safe_name != img_name and not os.path.exists(safe_path):
            os.rename(img_path, safe_path)
            img_path = safe_path
            img_name = safe_name

        # EXIF rotation
        try:
            pil_img = PILImage.open(img_path)
            exif = pil_img._getexif()
            if exif:
                orient = exif.get(274)
                if orient == 3:   img = cv2.rotate(img, cv2.ROTATE_180)
                elif orient == 6: img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                elif orient == 8: img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        except Exception:
            pass

        app = get_face_app_thread()
        faces = app.get(img)
        count = 0

        for face in faces:
            x1, y1, x2, y2 = map(int, face.bbox)
            w, h = x2-x1, y2-y1

            if w < 40 or h < 40:
                continue
            if face.det_score < 0.3:
                continue
            if face.pose is not None and abs(face.pose[1]) > 45:
                continue

            face_crop = img[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue
            if is_blurry(face_crop, threshold=40):
                continue

            insert_face_instance(event_id, img_name, [x1,y1,x2,y2], face.embedding)
            count += 1

        return count

    except Exception as e:
        logging.warning(f"Error processing {img_name}: {e}")
        return 0


# =========================================
# BULK EXTRACTION
# =========================================

def extract_faces_from_folder(event_id, folder_path):
    """Extract faces using parallel processing — 4x faster."""

    valid_ext = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    image_files = []

    for img_name in os.listdir(folder_path):
        ext = os.path.splitext(img_name)[1].lower()
        if ext in valid_ext:
            img_path = os.path.join(folder_path, img_name)
            image_files.append((event_id, img_path, img_name))

    if not image_files:
        return {"status": "no_images_found", "processed": 0}

    total_faces = 0
    # Use 4 workers - more than 4 on CPU hits diminishing returns
    max_workers = min(4, len(image_files))

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_single_image, args): args for args in image_files}
        for future in as_completed(futures):
            try:
                total_faces += future.result()
            except Exception as e:
                logging.warning(f"Future failed: {e}")

    logging.info(f"[Extraction] {len(image_files)} images → {total_faces} faces")
    return {"status": "extraction_complete", "images": len(image_files), "faces": total_faces}


# =========================================
# DETECTION
# =========================================

def detect_faces_in_image(event_id, image_bytes):
    app = get_face_app()

    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        return {"error": "Invalid image"}

    faces = app.get(img)

    results = []

    for face in faces:
        x1, y1, x2, y2 = map(int, face.bbox)

        results.append({
            "bbox": [x1, y1, x2, y2],
            "confidence": float(face.det_score)
        })

    return {
        "faces_detected": len(results),
        "results": results
    }


# =========================================
# REGISTRATION
# =========================================

def register_person_flow(event_id, name, image_bytes):

    app = get_face_app()

    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    faces = app.get(img)

    if not faces:
        return {"error": "No face detected"}
    
    # pick largest face
    face = max(
        faces,
        key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1])
    )

    # ALIGN FACE
    aligned_face = face_align.norm_crop(img, landmark=face.kps)

    # GENERATE EMBEDDING
    embedding = app.models['recognition'].get_feat(aligned_face).flatten()

    # NORMALIZE
    embedding = embedding / np.linalg.norm(embedding)

    # Compare against all identities
    identities = get_all_identity_centroids(event_id)

    best_match = None
    best_similarity = 0

    for identity in identities:
        centroid = identity["embedding"]
        similarity = float(np.dot(embedding, centroid))

        if similarity > best_similarity:
            best_similarity = similarity
            best_match = identity

    # If match found
    if best_similarity > 0.75:

        update_identity_name(best_match["id"], name)

        insert_identity_embedding(best_match["id"], embedding)

        return {
            "status": "matched_existing_cluster",
            "identity_id": best_match["id"],
            "similarity": best_similarity
        }

    # Else create new identity
    new_id = create_identity(
        event_id,
        name,
        embedding,
        1,
        status="stable"
    )

    insert_identity_embedding(new_id, embedding)

    return {
        "status": "created_new_identity",
        "identity_id": new_id
    }


# =========================================
# WEBCAM REGISTRATION
# =========================================

def register_webcam_flow(event_id, name, files):
    app = get_face_app()

    pose_groups = {"center": [], "left": [], "right": []}
    quality_scores = {"center": [], "left": [], "right": []}

    for file in files:
        img_bytes = file.file.read()
        img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)

        if img is None:
            continue

        h, w = img.shape[:2]
        if w < 480:
            img = cv2.resize(img, (480, int(480 * h / w)))

        faces = app.get(img)
        if not faces:
            continue

        face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))

        x1, y1, x2, y2 = map(int, face.bbox)
        fw, fh = x2-x1, y2-y1

        if fw < 80 or fh < 80:
            continue
        if face.det_score < 0.5:
            continue

        face_crop = img[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        if blur_score < 50:
            continue

        quality = compute_face_quality(face_crop, face.det_score)

        yaw = face.pose[1] if face.pose is not None else 0

        if -20 <= yaw <= 20:
            pose_type = "center"
        elif yaw < -20:
            pose_type = "left"
        else:
            pose_type = "right"

        aligned_face = face_align.norm_crop(img, landmark=face.kps)
        embedding = app.models['recognition'].get_feat(aligned_face).flatten()
        embedding = embedding / np.linalg.norm(embedding)

        # Keep ALL frames, we'll weight by quality
        pose_groups[pose_type].append(embedding)
        quality_scores[pose_type].append(quality)

    total_frames = sum(len(v) for v in pose_groups.values())

    if total_frames < 3:
        return {"error": "Not enough valid frames. Ensure good lighting and hold still."}

    # Quality-weighted centroid - better frames contribute more
    all_embeddings = []
    all_weights = []

    for pose in pose_groups:
        for emb, q in zip(pose_groups[pose], quality_scores[pose]):
            all_embeddings.append(emb)
            all_weights.append(q)

    all_embeddings = np.array(all_embeddings)
    all_weights = np.array(all_weights)
    all_weights = all_weights / all_weights.sum()  # normalize weights

    # Weighted average
    centroid = np.average(all_embeddings, axis=0, weights=all_weights)
    centroid = centroid / np.linalg.norm(centroid)

    identity_id = create_identity(
        event_id, name, centroid,
        len(all_embeddings), status="stable"
    )

    for emb in all_embeddings:
        insert_identity_embedding(identity_id, emb)

    return {
        "identity_id": identity_id,
        "frames_used": len(all_embeddings),
        "pose_distribution": {
            "center": len(pose_groups["center"]),
            "left": len(pose_groups["left"]),
            "right": len(pose_groups["right"])
        }
    }


# =====================================================
# ANALYZE FRAME LOGIC
# =====================================================

def analyze_frame_logic(event_id, image_bytes):

    app = get_face_app()

    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        return {"valid": False}

    faces = app.get(img)

    if not faces:
        return {"valid": False, "message": "No face"}

    face = max(
        faces,
        key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1])
    )

    x1, y1, x2, y2 = map(int, face.bbox)
    face_crop = img[y1:y2, x1:x2]

    if face_crop.size == 0:
        return {"valid": False}

    # QUALITY
    quality = compute_face_quality(face_crop, face.det_score)

    # POSE
    yaw = face.pose[1] if face.pose is not None else 0

    if -15 <= yaw <= 15:
        pose = "center"
    elif yaw < -10:
        pose = "left"
    else:
        pose = "right"

    return {
        "valid": True,
        "pose": pose,
        "quality": float(quality),
        "det_score": float(face.det_score),
        "face_size": int((x2 - x1) * (y2 - y1))
    }


# =========================================
# RECOGNITION
# =========================================

AUTO_UPDATE_THRESHOLD = 0.85

def recognize_image(event_id, image_bytes):
    app = get_face_app()

    if image_bytes is None or len(image_bytes) == 0:
        return {"error": "Empty image received"}

    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        return {"error": "Invalid image"}

    results = []
    detected_bboxes = []

    def bbox_overlap(b1, b2, threshold=0.4):
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        if x2 < x1 or y2 < y1:
            return False
        inter = (x2-x1) * (y2-y1)
        area1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
        area2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
        union = area1 + area2 - inter
        return (inter / union) > threshold if union > 0 else False

    def is_duplicate_bbox(bbox):
        for existing in detected_bboxes:
            if bbox_overlap(bbox, existing):
                return True
        return False

    # ── Normal scale pass ──────────────────────────────────────────
    faces = app.get(img)

    for face in faces:
        x1, y1, x2, y2 = map(int, face.bbox)
        w, h = x2-x1, y2-y1

        if w < 30 or h < 30:
            continue
        if face.det_score < 0.35:
            continue

        face_crop = img[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        quality = compute_face_quality(face_crop, face.det_score)
        if quality < 0.4:
            continue

        bbox = [x1, y1, x2, y2]
        detected_bboxes.append(bbox)

        aligned_face = face_align.norm_crop(img, landmark=face.kps)
        embedding = app.models['recognition'].get_feat(aligned_face).flatten()
        embedding = embedding / np.linalg.norm(embedding)

        name, similarity = recognize_identity_multi(event_id, embedding)

        # ✅ Only update centroid — read-only for photo storage
        if name != "Unknown":
            identity = get_identity(event_id, name)
            if identity:
                identity_id, centroid, count, status = identity
                if similarity >= AUTO_UPDATE_THRESHOLD and quality > 0.65:
                    update_centroid(
                        identity_id, np.array(centroid), count, embedding
                    )

        results.append({
            "name": name,
            "similarity": float(similarity),
            "bbox": bbox,
        })

    # ── Upscale pass ───────────────────────────────────────────────
    img_big = cv2.resize(img, None, fx=1.5, fy=1.5)
    faces_big = app.get(img_big)

    for face in faces_big:
        x1, y1, x2, y2 = map(int, face.bbox)
        w, h = x2-x1, y2-y1

        if w < 30 or h < 30:
            continue
        if face.det_score < 0.35:
            continue

        x1o, y1o = int(x1/1.5), int(y1/1.5)
        x2o, y2o = int(x2/1.5), int(y2/1.5)
        bbox_orig = [x1o, y1o, x2o, y2o]

        if is_duplicate_bbox(bbox_orig):
            continue

        face_crop = img_big[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        quality = compute_face_quality(face_crop, face.det_score)
        if quality < 0.4:
            continue

        detected_bboxes.append(bbox_orig)

        aligned_face = face_align.norm_crop(img_big, landmark=face.kps)
        embedding = app.models['recognition'].get_feat(aligned_face).flatten()
        embedding = embedding / np.linalg.norm(embedding)

        name, similarity = recognize_identity_multi(event_id, embedding)

        results.append({
            "name": name,
            "similarity": float(similarity),
            "bbox": bbox_orig,
        })

    return {
        "faces_detected": len(results),
        "results": results
    }


# =========================================
# AUTO CLUSTER UNKNOWN FACES
# =========================================

AUTO_CLUSTER_EPS = 0.42
AUTO_CLUSTER_MIN_SAMPLES = 2
MIN_CLUSTER_STABILITY = 0.80


def compute_cluster_stability(embeddings):
    embeddings = normalize(embeddings)
    centroid = embeddings.mean(axis=0)
    centroid = centroid / np.linalg.norm(centroid)

    similarities = np.dot(embeddings, centroid)
    return float(np.mean(similarities))


def auto_cluster_unknown_faces(event_id):

    ids, embeddings = fetch_unmatched_embeddings(event_id)

    if len(embeddings) < AUTO_CLUSTER_MIN_SAMPLES:
        return {"message": "Not enough unknown faces"}

    embeddings = normalize(embeddings)

    db = DBSCAN(
        eps=AUTO_CLUSTER_EPS,
        min_samples=AUTO_CLUSTER_MIN_SAMPLES,
        metric="cosine"
    )

    labels = db.fit_predict(embeddings)

    clusters_created = 0

    for cluster_id in set(labels):

        if cluster_id == -1:
            continue

        cluster_indices = [
            i for i, label in enumerate(labels)
            if label == cluster_id
        ]

        if len(cluster_indices) < AUTO_CLUSTER_MIN_SAMPLES:
            continue

        cluster_embeddings = embeddings[cluster_indices]

        stability = compute_cluster_stability(cluster_embeddings)

        if stability < MIN_CLUSTER_STABILITY:
            continue

        centroid = cluster_embeddings.mean(axis=0)

        identity_id = create_identity(
            event_id,
            f"Pending_{uuid.uuid4().hex[:8]}",
            centroid,
            len(cluster_embeddings)
        )

        face_ids = [ids[i] for i in cluster_indices]

        assign_faces_to_identity(face_ids, identity_id)

        update_identity_stability(identity_id, stability)

        clusters_created += 1

    return {
        "clusters_created": clusters_created
    }


def expand_identities(event_id, threshold=0.50):
    """
    Match ALL unassigned face_instances against identity_embeddings using pgvector.
    Uses the full embedding table (not just centroids) for better recall.
    """
    conn = get_conn()
    cur = conn.cursor()

    # Fetch all unmatched face instances
    cur.execute("""
        SELECT fi.id,
               ie.identity_id,
               MAX(1 - (fi.embedding <=> ie.embedding)) AS best_sim
        FROM face_instances fi
        JOIN identity_embeddings ie ON true
        JOIN identities i ON i.id = ie.identity_id
        WHERE fi.event_id = %s
          AND fi.matched = FALSE
          AND i.event_id = %s
          AND i.status IN ('stable', 'pending')
        GROUP BY fi.id, ie.identity_id
        HAVING MAX(1 - (fi.embedding <=> ie.embedding)) >= %s
    """, (event_id, event_id, threshold))

    rows = cur.fetchall()
    cur.close()
    release_conn(conn)

    if not rows:
        return {"expanded": 0}

    # Per face, keep only the best identity match
    best_per_face = {}
    for face_id, identity_id, sim in rows:
        if face_id not in best_per_face or sim > best_per_face[face_id][1]:
            best_per_face[face_id] = (identity_id, float(sim))

    identity_to_faces = defaultdict(list)
    for face_id, (identity_id, sim) in best_per_face.items():
        identity_to_faces[identity_id].append(face_id)

    expanded = 0
    for identity_id, face_ids in identity_to_faces.items():
        assign_faces_to_identity(face_ids, identity_id)
        expanded += len(face_ids)

    logging.info(f"[Expand] Linked {expanded} face instances")
    return {"expanded_faces": expanded}


def expand_identities_for_person(event_id, identity_id, threshold=0.55):
    """
    Find ALL face instances in the event that look like this person
    and link them — including ones already assigned to pending clusters.
    """
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        "SELECT centroid_embedding FROM identities WHERE id=%s",
        (identity_id,)
    )
    row = cur.fetchone()
    cur.close()
    release_conn(conn)

    if not row:
        return {"expanded": 0}

    person_centroid = np.array(row[0], dtype=np.float32)
    person_centroid = person_centroid / np.linalg.norm(person_centroid)

    # ── Step 1: Merge matching PENDING clusters ────────────────────
    conn2 = get_conn()
    cur2 = conn2.cursor()
    cur2.execute("""
        SELECT id, centroid_embedding FROM identities
        WHERE event_id=%s AND status='pending' AND id!=%s
    """, (event_id, identity_id))
    clusters = cur2.fetchall()
    cur2.close()
    release_conn(conn2)

    merged_count = 0
    for cluster_id, cluster_emb in clusters:
        cluster_emb = np.array(cluster_emb, dtype=np.float32)
        cluster_emb = cluster_emb / np.linalg.norm(cluster_emb)
        similarity = float(np.dot(person_centroid, cluster_emb))
        if similarity > threshold:
            merge_identities(identity_id, cluster_id)
            merged_count += 1

    # ── Step 2: Match ALL face instances directly (not just unmatched) ─
    # This catches faces assigned to wrong clusters or noise faces
    conn3 = get_conn()
    cur3 = conn3.cursor()
    cur3.execute("""
        SELECT id, embedding,
               1 - (embedding <=> %s::vector) AS similarity
        FROM face_instances
        WHERE event_id = %s
          AND (identity_id IS NULL
               OR identity_id != %s)
        ORDER BY similarity DESC
    """, (person_centroid.tolist(), event_id, identity_id))
    all_faces = cur3.fetchall()
    cur3.close()
    release_conn(conn3)

    direct_matched = 0
    ids_to_assign = []

    for face_id, emb, sim in all_faces:
        sim = float(sim)
        if sim >= threshold:
            ids_to_assign.append(face_id)
            direct_matched += 1

    if ids_to_assign:
        assign_faces_to_identity(ids_to_assign, identity_id)

        # Pull the best matching embeddings and update centroid
        conn_update = get_conn()
        cur_update = conn_update.cursor()
        cur_update.execute("""
            SELECT fi.embedding,
                   1 - (fi.embedding <=> %s::vector) as sim
            FROM face_instances fi
            WHERE fi.id = ANY(%s)
              AND (1 - (fi.embedding <=> %s::vector)) >= 0.62
            ORDER BY sim DESC
            LIMIT 20
        """, (person_centroid.tolist(), ids_to_assign, person_centroid.tolist()))

        high_conf = cur_update.fetchall()
        cur_update.close()
        release_conn(conn_update)

        if high_conf:
            new_embeddings = [np.array(r[0], dtype=np.float32) for r in high_conf]
            # Weighted average: existing centroid + new high-confidence faces
            all_embs = np.vstack([person_centroid.reshape(1, -1)] * 3 + new_embeddings)
            new_centroid = np.mean(all_embs, axis=0)
            new_centroid = new_centroid / np.linalg.norm(new_centroid)

            conn_c = get_conn()
            cur_c = conn_c.cursor()
            cur_c.execute("""
                UPDATE identities
                SET centroid_embedding = %s, updated_at = NOW()
                WHERE id = %s
            """, (new_centroid.tolist(), identity_id))
            conn_c.commit()
            cur_c.close()
            release_conn(conn_c)

    return {
        "clusters_merged": merged_count,
        "direct_faces_matched": direct_matched,
        "total_linked": merged_count + direct_matched
    }


def expand_all_stable_identities(event_id, threshold=0.50):
    """
    Run deep expand for every stable identity - not just the registered user.
    """
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT id FROM identities
        WHERE event_id = %s AND status = 'stable'
    """, (event_id,))
    stable_ids = [r[0] for r in cur.fetchall()]
    cur.close()
    release_conn(conn)

    total_linked = 0
    for identity_id in stable_ids:
        result = expand_identities_for_person(event_id, identity_id, threshold)
        total_linked += result.get("total_linked", 0)

    logging.info(f"[ExpandAll] Linked {total_linked} faces across {len(stable_ids)} identities")
    return {"identities_processed": len(stable_ids), "total_linked": total_linked}


# =========================================
# MAINTENANCE CYCLE
# =========================================

def run_maintenance_cycle(event_id):
    auto_cluster_unknown_faces(event_id)
    expand_identities(event_id)
    promote_identity(event_id)
    detect_identity_merges(event_id)

    return {"status": "maintenance cycle completed"}
