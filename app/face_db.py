import psycopg2
import numpy as np
from psycopg2.pool import SimpleConnectionPool
from pgvector.psycopg2 import register_vector
from collections import Counter
import os
import time
import logging


# =========================================
# CONFIG
# =========================================

DB_CONFIG = {
    "dbname": os.getenv("DB_NAME", "face_db"),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD", "postgres"),
    "host": os.getenv("DB_HOST", "postgres"),
    "port": 5432,
}


# =========================================
# CONNECTION POOL
# =========================================

pool = SimpleConnectionPool(
    1,
    10,
    **DB_CONFIG
)


STRICT_THRESHOLD = 0.50
DRIFT_THRESHOLD = 0.10
PROMOTION_THRESHOLD = 0.80


def get_conn():
    conn = pool.getconn()
    return conn

def release_conn(conn):
    pool.putconn(conn)


# =========================================
# UTILS
# =========================================

def normalize_embedding(embedding):
    embedding = np.array(embedding)
    return embedding / np.linalg.norm(embedding)


# =========================================
# IDENTITY MANAGEMENT
# =========================================

def get_identity(event_id, person_name):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        SELECT id, centroid_embedding, embedding_count, status
        FROM identities
        WHERE person_name = %s
          AND event_id = %s
        """,
        (person_name, event_id)
    )

    row = cur.fetchone()

    cur.close()
    release_conn(conn)

    return row


def create_identity(event_id, person_name, embedding, embedding_count, status="pending"):
    embedding = normalize_embedding(embedding)

    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        INSERT INTO identities
        (event_id, person_name, centroid_embedding, embedding_count, status, stability_score)
        VALUES (%s, %s, %s, %s, %s, 0.0)
        RETURNING id
        """,
        (event_id, person_name, embedding.tolist(), embedding_count, status)
    )

    identity_id = cur.fetchone()[0]

    conn.commit()
    cur.close()
    release_conn(conn)

    return identity_id


def update_centroid(identity_id, old_centroid, count, new_embedding):
    old_centroid = normalize_embedding(old_centroid)
    new_embedding = normalize_embedding(new_embedding)

    similarity = float(np.dot(old_centroid, new_embedding))
    drift = 1 - similarity

    if drift > DRIFT_THRESHOLD:
        # Reject update to prevent identity corruption
        return False

    new_centroid = (old_centroid * count + new_embedding) / (count + 1)
    new_centroid = normalize_embedding(new_centroid)

    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        UPDATE identities
        SET centroid_embedding=%s,
            embedding_count=%s,
            updated_at=NOW()
        WHERE id=%s
        """,
        (new_centroid.tolist(), count + 1, identity_id)
    )

    cur.execute(
        """
        INSERT INTO identity_embeddings (identity_id, embedding)
        VALUES (%s, %s)
        """,
        (identity_id, new_embedding.tolist())
    )

    conn.commit()
    cur.close()
    release_conn(conn)

    return True


# =========================================
# REGISTRATION
# =========================================

def update_identity_name(identity_id, name):

    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        UPDATE identities
        SET person_name = %s,
            status = 'stable'
        WHERE id = %s
    """, (name, identity_id))

    conn.commit()
    cur.close()
    release_conn(conn)


# =========================================
# RECOGNITION
# =========================================

def recognize_identity(event_id, query_embedding):
    query_embedding = normalize_embedding(query_embedding)

    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        SELECT id,
               person_name,
               1 - (centroid_embedding <=> %s::vector) AS similarity
        FROM identities
        WHERE event_id = %s
        ORDER BY centroid_embedding <=> %s::vector
        LIMIT 2
        """,
        (query_embedding.tolist(), event_id, query_embedding.tolist())
    )

    rows = cur.fetchall()

    if not rows:
        cur.close()
        release_conn(conn)
        return "Unknown", 0.0

    accepted = False
    identity_id = None
    similarity_value = 0.0
    name = "Unknown"

    # Only 1 candidate
    if len(rows) == 1:
        identity_id, candidate_name, sim1 = rows[0]
        similarity_value = float(sim1)

        if sim1 >= STRICT_THRESHOLD:
            accepted = True
            name = candidate_name

    else:
        id1, name1, sim1 = rows[0]
        id2, name2, sim2 = rows[1]

        similarity_gap = sim1 - sim2
        similarity_value = float(sim1)
        identity_id = id1

        if sim1 >= STRICT_THRESHOLD and similarity_gap > 0.05:
            accepted = True
            name = name1

    # LOG THE DECISION
    if identity_id is not None:
        cur.execute(
            """
            INSERT INTO similarity_logs (event_id, identity_id, similarity, accepted)
            VALUES (%s, %s, %s, %s)
            """,
            (event_id, identity_id, similarity_value, accepted)
        )

    conn.commit()
    cur.close()
    release_conn(conn)

    if accepted:
        return name, similarity_value

    return "Unknown", similarity_value


def recognize_identity_multi(event_id, query_embedding):
    query_embedding = normalize_embedding(query_embedding)

    conn = get_conn()
    cur = conn.cursor()

    # Get top matches per identity
    cur.execute(
        """
        SELECT ie.identity_id,
               i.person_name,
               MAX(1 - (ie.embedding <=> %s::vector)) AS best_similarity
        FROM identity_embeddings ie
        JOIN identities i ON i.id = ie.identity_id
        WHERE i.event_id = %s
          AND i.status = 'stable'
        GROUP BY ie.identity_id, i.person_name
        ORDER BY best_similarity DESC
        LIMIT 5
        """,
        (query_embedding.tolist(), event_id)
    )

    rows = cur.fetchall()
    cur.close()
    release_conn(conn)

    if not rows:
        return "Unknown", 0.0

    best_id, best_name, best_sim = rows[0]
    best_sim = float(best_sim)

    # Only one registered person - just check threshold
    if len(rows) == 1:
        if best_sim >= STRICT_THRESHOLD:
            return best_name, best_sim
        return "Unknown", best_sim

    # Multiple people - check gap between top 2
    second_sim = float(rows[1][2])
    gap = best_sim - second_sim

    # Accept if: high similarity AND either clear gap OR very high confidence
    if best_sim >= STRICT_THRESHOLD and (gap >= 0.04 or best_sim >= 0.65):
        return best_name, best_sim

    return "Unknown", best_sim


# =========================================
# IMAGE + FACE STORAGE
# =========================================

def insert_image(event_id, image_name):

    image_name = image_name.strip()
    
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        INSERT INTO images (event_id, image_name)
        VALUES (%s, %s)
        ON CONFLICT (event_id, image_name)
        DO UPDATE SET image_name = EXCLUDED.image_name
        RETURNING id
        """,
        (event_id, image_name)
    )

    image_id = cur.fetchone()[0]

    conn.commit()
    cur.close()
    release_conn(conn)

    return image_id


def insert_face_instance(event_id, image_name, bbox, embedding):
    image_id = insert_image(event_id, image_name)
    embedding = normalize_embedding(embedding)

    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        INSERT INTO face_instances
        (event_id, image_id, bbox, embedding, matched)
        VALUES (%s, %s, %s, %s, FALSE)
        """,
        (event_id, image_id, bbox, embedding.tolist())
    )

    conn.commit()
    cur.close()
    release_conn(conn)


def insert_identity_embedding(identity_id, embedding):

    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        INSERT INTO identity_embeddings(identity_id, embedding)
        VALUES (%s, %s)
        """,
        (identity_id, embedding.tolist())
    )

    conn.commit()

    cur.close()
    release_conn(conn)
    

# =========================================
# UNMATCHED FACE MANAGEMENT
# =========================================

def fetch_unmatched_embeddings(event_id):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        SELECT id, embedding
        FROM face_instances
        WHERE matched = FALSE
          AND event_id = %s
        """,
        (event_id,)
    )

    rows = cur.fetchall()

    cur.close()
    release_conn(conn)

    if not rows:
        return [], []

    ids = [r[0] for r in rows]
    embeddings = np.array(
        [r[1] for r in rows],
        dtype=np.float32
    )

    return ids, embeddings


def assign_faces_to_identity(face_ids, identity_id):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        UPDATE face_instances
        SET identity_id = %s,
            matched = TRUE
        WHERE id = ANY(%s)
        """,
        (identity_id, face_ids)
    )

    conn.commit()
    cur.close()
    release_conn(conn)


# =========================================
# STABILITY & PROMOTION
# =========================================

def update_identity_stability(identity_id, stability):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        UPDATE identities
        SET stability_score = %s,
            updated_at = NOW()
        WHERE id = %s
        """,
        (stability, identity_id)
    )

    conn.commit()
    cur.close()
    release_conn(conn)


def promote_identity(event_id, threshold=PROMOTION_THRESHOLD):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        UPDATE identities
        SET status = 'stable'
        WHERE stability_score >= %s
          AND status = 'pending'
          AND event_id = %s
        RETURNING id
        """,
        (threshold, event_id)
    )

    rows = cur.fetchall()

    conn.commit()
    cur.close()
    release_conn(conn)

    return len(rows)


# =========================================
# SAFE MERGING (PRODUCTION GRADE)
# =========================================

def merge_identities(primary_id, secondary_id):
    conn = get_conn()
    cur = conn.cursor()

    # Never merge a stable named identity into a pending one
    cur.execute("""
        SELECT id, status, person_name FROM identities
        WHERE id IN (%s, %s)
    """, (primary_id, secondary_id))
    rows = {r[0]: {"status": r[1], "name": r[2]} for r in cur.fetchall()}

    primary_info   = rows.get(primary_id, {})
    secondary_info = rows.get(secondary_id, {})

    # If secondary is stable+named and primary is pending, swap them
    if (secondary_info.get("status") == "stable"
            and not secondary_info.get("name", "").startswith("Pending_")
            and primary_info.get("status") == "pending"):
        primary_id, secondary_id = secondary_id, primary_id

    # Fetch centroids and counts
    cur.execute(
        """
        SELECT id, centroid_embedding, embedding_count
        FROM identities
        WHERE id IN (%s, %s)
        """,
        (primary_id, secondary_id)
    )

    rows = cur.fetchall()

    if len(rows) != 2:
        cur.close()
        release_conn(conn)
        return False

    id1, emb1, count1 = rows[0]
    id2, emb2, count2 = rows[1]

    emb1 = normalize_embedding(np.array(emb1, dtype=np.float32))
    emb2 = normalize_embedding(np.array(emb2, dtype=np.float32))

    # Weighted centroid merge
    merged_centroid = (emb1 * count1 + emb2 * count2) / (count1 + count2)
    merged_centroid = normalize_embedding(merged_centroid)

    # Update primary
    cur.execute(
        """
        UPDATE identities
        SET centroid_embedding=%s,
            embedding_count=%s
        WHERE id=%s
        """,
        (merged_centroid.tolist(), count1 + count2, primary_id)
    )

    # Move faces
    cur.execute(
        """
        UPDATE face_instances
        SET identity_id=%s
        WHERE identity_id=%s
        """,
        (primary_id, secondary_id)
    )

    cur.execute(
        """
        UPDATE identity_embeddings
        SET identity_id = %s
        WHERE identity_id = %s
        """,
        (primary_id, secondary_id)
    )

    # Delete secondary
    cur.execute(
        "DELETE FROM identities WHERE id=%s",
        (secondary_id,)
    )

    conn.commit()
    cur.close()
    release_conn(conn)

    return True


# =========================================
# SYSTEM METRICS
# =========================================

def get_system_metrics(event_id):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        "SELECT COUNT(*) FROM identities WHERE event_id=%s",
        (event_id,)
    )
    total_identities = cur.fetchone()[0]

    cur.execute(
        "SELECT COUNT(*) FROM identities WHERE status='pending' AND event_id=%s",
        (event_id,)
    )
    pending = cur.fetchone()[0]

    cur.execute(
        "SELECT COUNT(*) FROM identities WHERE status='stable' AND event_id=%s",
        (event_id,)
    )
    stable = cur.fetchone()[0]

    cur.execute(
        "SELECT COUNT(*) FROM face_instances WHERE event_id=%s",
        (event_id,)
    )
    total_faces = cur.fetchone()[0]

    cur.execute(
        "SELECT COUNT(*) FROM face_instances WHERE matched=FALSE AND event_id=%s",
        (event_id,)
    )
    unmatched = cur.fetchone()[0]

    cur.close()
    release_conn(conn)

    return {
        "total_identities": total_identities,
        "pending_identities": pending,
        "stable_identities": stable,
        "total_faces": total_faces,
        "unmatched_faces": unmatched
    }



def get_all_identity_centroids(event_id):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        SELECT id, centroid_embedding
        FROM identities
        WHERE event_id = %s
        """,
        (event_id,)
    )

    rows = cur.fetchall()
    cur.close()
    release_conn(conn)

    return [
        {
            "id": row[0],
            "embedding": np.array(row[1], dtype=np.float32)
        }
        for row in rows
    ]


def create_event(name: str):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        INSERT INTO events (name)
        VALUES (%s)
        RETURNING id
        """,
        (name,)
    )

    event_id = cur.fetchone()[0]

    conn.commit()
    cur.close()
    release_conn(conn)

    return event_id


# =========================================
# MERGE DETECTION
# =========================================

MERGE_THRESHOLD = 0.90


def detect_identity_merges(event_id, merge_threshold=0.90, top_k=5):

    # Step 1: Fetch all identities in one connection, then close it
    conn = get_conn()
    cur = conn.cursor()

    cur.execute(
        """
        SELECT id, centroid_embedding
        FROM identities
        WHERE event_id = %s
        """,
        (event_id,)
    )

    identities = cur.fetchall()
    cur.close()
    release_conn(conn)  # Close BEFORE any merge logic

    merges = []
    visited = set()

    for identity_id, embedding in identities:

        if identity_id in visited:
            continue

        # Step 2: Fresh connection for EACH neighbor lookup
        conn2 = get_conn()
        cur2 = conn2.cursor()

        try:
            cur2.execute(
                """
                SELECT id,
                       1 - (centroid_embedding <=> %s::vector) AS similarity
                FROM identities
                WHERE event_id = %s
                  AND id != %s
                ORDER BY centroid_embedding <=> %s::vector
                LIMIT %s
                """,
                (embedding, event_id, identity_id, embedding, top_k)
            )

            neighbors = cur2.fetchall()

        finally:
            cur2.close()
            release_conn(conn2)  # Always release even if query fails

        for neighbor_id, similarity in neighbors:

            if neighbor_id in visited:
                continue

            if similarity >= merge_threshold:
                # merge_identities opens its own connection internally
                success = merge_identities(identity_id, neighbor_id)
                if success:
                    merges.append((identity_id, neighbor_id))
                    visited.add(neighbor_id)

    return {"merged_pairs": merges}


# SAFE DB CALL

def safe_db_call(func):
    def wrapper(*args, **kwargs):
        for attempt in range(3):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                logging.warning(f"DB call failed (attempt {attempt+1}): {e}")
                time.sleep(1)
        raise Exception(f"DB call failed after 3 retries: {func.__name__}")
    return wrapper


# FIND BEST MATCH

def find_best_match(conn, embedding, threshold=0.6):
    cur = conn.cursor()

    cur.execute("""
        SELECT id, person_name,
               1 - (centroid_embedding <=> %s::vector) AS similarity
        FROM identities
        ORDER BY centroid_embedding <=> %s::vector
        LIMIT 1;
    """, (embedding.tolist(), embedding.tolist()))

    result = cur.fetchone()
    cur.close()

    if result is None:
        return None

    identity_id, name, similarity = result

    if similarity > threshold:
        return {
            "identity_id": identity_id,
            "name": name,
            "similarity": similarity
        }

    return None



def get_identity_photos(identity_id):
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

    return [r[0] for r in rows]


def get_all_identities(event_id):
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
        SELECT id, person_name, embedding_count, status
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
            "status": r[3]
        }
        for r in rows
    ]
