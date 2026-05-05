from app.face_db import get_conn
from pgvector.psycopg2 import register_vector


def init_db():
    conn = get_conn()
    cur = conn.cursor()

    # Create extension
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    conn.commit()

    register_vector(conn)

    # events
    cur.execute("""
    CREATE TABLE IF NOT EXISTS events (
        id SERIAL PRIMARY KEY,
        name TEXT,
        created_at TIMESTAMP DEFAULT NOW()
    );
    """)

    # images
    cur.execute("""
    CREATE TABLE IF NOT EXISTS images (
        id SERIAL PRIMARY KEY,
        event_id INT,
        image_name TEXT,
        UNIQUE(event_id, image_name)
    );
    """)

    # identities
    cur.execute("""
    CREATE TABLE IF NOT EXISTS identities (
        id SERIAL PRIMARY KEY,
        event_id INTEGER REFERENCES events(id) ON DELETE CASCADE,
        person_name TEXT NOT NULL,
        centroid_embedding VECTOR(512) NOT NULL,
        embedding_count INTEGER DEFAULT 1,
        stability_score FLOAT DEFAULT 0.0,
        status TEXT DEFAULT 'pending',
        created_at TIMESTAMP DEFAULT NOW(),
        updated_at TIMESTAMP DEFAULT NOW()
    );
    """)

    # identity_embeddings
    cur.execute("""
    CREATE TABLE IF NOT EXISTS identity_embeddings (
        id SERIAL PRIMARY KEY,
        identity_id INT,
        embedding VECTOR(512)
    );
    """)

    # face_instances
    cur.execute("""
    CREATE TABLE IF NOT EXISTS face_instances (
        id SERIAL PRIMARY KEY,
        event_id INTEGER REFERENCES events(id) ON DELETE CASCADE,
        image_id INTEGER REFERENCES images(id) ON DELETE CASCADE,
        identity_id INTEGER REFERENCES identities(id) ON DELETE SET NULL,
        bbox INTEGER[],
        embedding VECTOR(512) NOT NULL,
        matched BOOLEAN DEFAULT FALSE,
        created_at TIMESTAMP DEFAULT NOW()
    );
    """)

    # appearances
    cur.execute("""
    CREATE TABLE IF NOT EXISTS appearances (
        id SERIAL PRIMARY KEY,
        event_id INT,
        name TEXT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # similarity_logs
    cur.execute("""
    CREATE TABLE IF NOT EXISTS similarity_logs (
        id SERIAL PRIMARY KEY,
        event_id INT,
        identity_id INT,
        similarity FLOAT,
        accepted BOOLEAN,
        created_at TIMESTAMP DEFAULT NOW()
    );
    """)

    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_identities_event_id
        ON identities(event_id);
    """)

    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_identity_embeddings_identity_id
        ON identity_embeddings(identity_id);
    """)

    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_face_instances_identity_id
        ON face_instances(identity_id);
    """)

    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_face_instances_event_matched
        ON face_instances(event_id, matched);
    """)

    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_similarity_logs_identity_id
        ON similarity_logs(identity_id);
    """)
    
    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_ie_embedding_cosine
        ON identity_embeddings USING ivfflat (embedding vector_cosine_ops)
        WITH (lists = 100);
    """)

    conn.commit()
    cur.close()
    conn.close()
