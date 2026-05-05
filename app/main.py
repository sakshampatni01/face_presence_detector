from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api import router
from app.init_db import init_db
import threading
import os
import time
from app.face_db import get_conn, release_conn
import logging
from app.api import _run_pipeline


app = FastAPI(title="Face Recognition API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def add_ngrok_header(request, call_next):
    response = await call_next(request)
    response.headers["ngrok-skip-browser-warning"] = "true"
    return response

app.include_router(router)

@app.on_event("startup")
def startup():
    init_db()
    _auto_pipeline_on_startup()


def _auto_pipeline_on_startup():

    def run():
        time.sleep(5)  # wait for DB to be fully ready

        try:
            conn = get_conn()
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM face_instances WHERE event_id=1")
            face_count = cur.fetchone()[0]
            cur.close()
            release_conn(conn)

            images_folder = "/app/images"
            if os.path.exists(images_folder):
                image_files = [
                    f for f in os.listdir(images_folder)
                    if f.lower().endswith(('.jpg','.jpeg','.png','.webp'))
                ]

                # If we have images but no face instances, run pipeline
                if len(image_files) > 0 and face_count == 0:
                    logging.info(
                        f"[Startup] Found {len(image_files)} images "
                        f"but 0 face instances - running pipeline"
                    )
                    _run_pipeline(1, images_folder)

        except Exception as e:
            logging.error(f"[Startup] Auto-pipeline failed: {e}")

    threading.Thread(target=run, daemon=True).start()
