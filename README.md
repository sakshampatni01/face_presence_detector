# 📸 Face Presence Detector

A self-hosted, privacy-first face recognition system for events. Upload photos, register your face via webcam, and the system automatically finds every photo you appear in — no third-party cloud, no data leaving your machine.

> Inspired by apps like KwikPic and Google Photos' "search by face" — but fully self-hosted and open.

---

## ✨ Features

- **Face-first registration** — scan your face to sign in; no username or password needed
- **Automatic photo linking** — the system finds all photos you appear in after registration
- **Timeline & Map view** — browse your photos by date and location using EXIF metadata
- **Mobile-friendly** — works on Android and iOS browsers (Safari recommended on iOS)
- **Deep Search** — lower-threshold scan to find harder-to-match photos
- **Multi-person support** — multiple people can register and find their own photos independently
- **Self-hosted** — all face data stays on your machine; embeddings are stored, not images
- **Ngrok sharing** — expose your local app to the internet with a single command so guests can register from their phones

---

## 🏗️ Architecture

```
Browser (Mobile / Desktop)
         ↓ HTTP
     Nginx (port 80)
         ↓                    ↓
  Streamlit UI          FastAPI REST API
  (face-ui:8501)        (face-api:8000)
                               ↓
                   PostgreSQL + pgvector
                   (face-postgres:5432)
```

All four services run as Docker containers orchestrated by `docker-compose.yml`. The `images/` folder on the host is mounted into both the API and UI containers.

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit 1.45 |
| Backend API | FastAPI + Uvicorn |
| Face Analysis | InsightFace `buffalo_l` (ArcFace) |
| Database | PostgreSQL 15 + pgvector |
| Reverse Proxy | Nginx |
| Containerisation | Docker + Docker Compose |
| Tunnelling | Ngrok (optional, for sharing) |

---

## 📁 Project Structure

```
face_presence_detector/
├── app/
│   ├── api.py              # FastAPI route handlers
│   ├── face_db.py          # All database operations
│   ├── face_engine.py      # InsightFace ML pipeline
│   ├── init_db.py          # Database schema creation
│   └── main.py             # FastAPI app entry point
├── images/                 # Event photos (host-mounted)
├── streamlit_app.py        # Frontend UI (4 pages)
├── docker-compose.yml
├── Dockerfile.api
├── Dockerfile.streamlit
├── nginx.conf
├── requirements_api.txt
├── requirements_streamlit.txt
└── .env                    # PUBLIC_API_URL for ngrok
```

---

## 🚀 Getting Started

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows / macOS / Linux)
- [Ngrok](https://ngrok.com/) account (free tier, for sharing with guests)
- 4 GB+ RAM recommended for the face recognition model

### 1. Clone the repository

```bash
git clone https://github.com/your-username/face_presence_detector.git
cd face_presence_detector
```

### 2. Add your event photos

Copy all event photos into the `images/` folder:

```bash
cp /path/to/your/photos/* images/
```

Supported formats: `.jpg`, `.jpeg`, `.png`, `.webp`

### 3. Configure environment

Create a `.env` file in the project root:

```env
PUBLIC_API_URL=http://localhost:8000
```

If sharing via ngrok, update this after step 6.

### 4. Build and start

```bash
docker compose up --build
```

First build takes 3–5 minutes (downloads the 300 MB InsightFace model).

### 5. Open the app

Navigate to [http://localhost](http://localhost) in your browser.

### 6. Share with guests via Ngrok (optional)

```bash
ngrok start --all --config ~/ngrok.yml
```

Update `PUBLIC_API_URL` in `.env` to your ngrok URL, then restart:

```bash
docker compose restart face-ui
```

---

## 👤 How Registration Works

1. Open the app and click **📋 Register**
2. Click **📷 Open Camera**
3. Scan three poses: center, left, right (5 frames each, ~15 seconds total)
4. Click **🔍 Check My Face**
   - If you are already registered → logged in automatically
   - If you are new → enter your name to complete registration
5. The system runs the face pipeline in the background and links your photos
6. Navigate to **🖼️ My Photos** to see your results

---

## 🧠 How the Face Pipeline Works

```
1. EXTRACTION
   images/ folder → InsightFace detects all faces
   → stores 512-dim embeddings + bounding boxes
   → saved to face_instances table

2. CLUSTERING
   DBSCAN algorithm groups similar face embeddings
   → creates pending identity clusters automatically
   → no need to know how many people are in photos

3. REGISTRATION
   Person scans face via webcam (3 poses × 5 frames)
   → quality-weighted centroid embedding computed
   → stable identity created in DB

4. EXPANSION
   Registered identity vs all face instances
   → cosine similarity ≥ 0.50 → face linked to person
   → also merges matching pending clusters

5. PROMOTION + MERGE
   High-stability clusters → promoted to stable
   Near-duplicate identities (similarity > 0.90) → merged
```

### Face Recognition Details

- **Model:** ArcFace (`w600k_r50.onnx`) via InsightFace `buffalo_l`
- **Embedding:** 512-dimensional float vector per face
- **Matching threshold:** cosine similarity ≥ 0.50
- **Gap check:** top-2 similarity gap ≥ 0.04 to prevent false matches
- **Privacy:** only embeddings are stored — original face images are never saved to the database

---

## 🗄️ Database Schema

| Table | Purpose |
|---|---|
| `events` | Top-level container, one per occasion |
| `images` | Photo filenames linked to an event |
| `identities` | One row per person — stores centroid embedding + status |
| `identity_embeddings` | All individual embeddings per person |
| `face_instances` | Each detected face in each image — bbox + embedding |
| `similarity_logs` | Audit log of every recognition decision |

---

## 📱 Pages

### 📋 Register
Scan your face to sign in or register as a new person. Face-first — no name required until identity is confirmed as new.

### 🖼️ My Photos
View all photos where you appear. Includes:
- **Refresh** — re-runs expansion at 0.55 threshold
- **Deep Search** — re-runs at 0.45 threshold (finds more, may include false matches)
- **Timeline & Map** tab — photos grouped by date with EXIF timestamps; GPS-tagged photos plotted on an interactive map

### 🔍 Recognize
Upload any photo to identify all faces in it. Returns names with confidence percentages and draws bounding boxes.

### 📤 Add Photos
Upload new event photos. The face pipeline runs automatically in the background after upload.

---

## ⚙️ Configuration

### Key thresholds (in `app/face_db.py`)

| Parameter | Default | Effect |
|---|---|---|
| `STRICT_THRESHOLD` | `0.50` | Minimum similarity to recognise a face |
| `DRIFT_THRESHOLD` | `0.10` | Maximum centroid drift before rejecting update |
| `PROMOTION_THRESHOLD` | `0.80` | Stability score required to promote a cluster |
| `MERGE_THRESHOLD` | `0.90` | Similarity above which two identities are merged |

### Key thresholds (in `app/face_engine.py`)

| Parameter | Default | Effect |
|---|---|---|
| `AUTO_CLUSTER_EPS` | `0.42` | DBSCAN neighbourhood radius |
| `AUTO_CLUSTER_MIN_SAMPLES` | `2` | Minimum faces to form a cluster |
| `MIN_CLUSTER_STABILITY` | `0.80` | Minimum cluster coherence to keep |

---

## 🔧 Useful Admin Endpoints

After the API is running, these endpoints are available at `http://localhost/api/`:

| Endpoint | Method | Description |
|---|---|---|
| `/api/health` | GET | API health check |
| `/api/metrics/1` | GET | System metrics (face counts, identity counts) |
| `/api/debug/identities/1` | GET | List all identities with status |
| `/api/pipeline/status/1` | GET | Current pipeline step |
| `/api/pipeline/run/1` | POST | Manually trigger full pipeline |
| `/api/admin/force-link/1/{id}?threshold=0.48` | POST | Force-link faces to an identity |
| `/api/admin/rebuild-centroid/1/{id}` | POST | Rebuild centroid from confirmed matches |
| `/api/admin/deep-expand/1?threshold=0.48` | POST | Deep expand all stable identities |
| `/api/docs` | GET | Interactive Swagger API documentation |

---

## 🐛 Troubleshooting

### App crashes with exit code 137
Docker ran out of memory. The face model requires ~2 GB RAM. Increase Docker Desktop memory limit to at least 4 GB in Settings → Resources.

### Photos not showing after registration
1. Wait 1–2 minutes for the pipeline to complete
2. Click **🔄 Refresh** on the My Photos page
3. If still missing, click **🔍 Deep Search**
4. Check pipeline status: `curl http://localhost/api/pipeline/status/1`

### Mobile camera not working on iOS
Safari is required on iOS — Chrome on iOS does not support `getUserMedia`. Ensure camera permission is granted in Settings → Safari → Camera.

### Face not recognised on return visit
Session state is restored from URL parameters. If the URL has changed (e.g. ngrok restarted), re-register by scanning your face again — the system will recognise you and log you in without creating a duplicate.

### Duplicate photos showing in grid
Run the deduplication SQL:
```sql
DELETE FROM images WHERE id IN (
  SELECT unnest(array_agg(id ORDER BY id DESC)[1:array_length(array_agg(id),1)-1])
  FROM images WHERE event_id = 1
  GROUP BY image_name HAVING COUNT(*) > 1
);
DELETE FROM face_instances WHERE image_id NOT IN (SELECT id FROM images);
```

---

## 🔒 Privacy & Security

- **No face images stored** — only 512-float embeddings. A face cannot be reconstructed from an embedding.
- **No third-party cloud** — all processing happens on your own machine.
- **Local network only by default** — ngrok is optional and controlled by you.
- **PostgreSQL runs inside Docker** with no public port exposure by default.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [InsightFace](https://github.com/deepinsight/insightface) — face detection and recognition models
- [pgvector](https://github.com/pgvector/pgvector) — vector similarity search for PostgreSQL
- [Streamlit](https://streamlit.io/) — rapid Python web UI
- [FastAPI](https://fastapi.tiangolo.com/) — async Python REST API framework

