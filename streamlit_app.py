import streamlit as st
import requests
import numpy as np
from PIL import Image
import os
import json
import uuid
import streamlit.components.v1 as components
import base64
import time
import cv2
import logging
import io as _io
import re as _re
from datetime import datetime


INTERNAL_API_URL = os.getenv("API_URL", "http://face-api:8000")
PUBLIC_API_URL   = os.getenv("PUBLIC_API_URL", "http://localhost:8000")
IMAGES_FOLDER    = "/app/images"
DEFAULT_EVENT_ID = int(os.getenv("DEFAULT_EVENT_ID", "1"))


st.set_page_config(
    page_title="Face Recognition",
    page_icon="📸",
    layout="centered"
)


st.markdown("""
<style>
@media (max-width: 768px) {
    .block-container { padding: 0.5rem 0.75rem !important; max-width: 100% !important; }
    .stButton > button { min-height: 48px !important; font-size: 16px !important; }
}
</style>
""", unsafe_allow_html=True)


# ─── Session State ───────────────────────────────────────────────────

def init_session():
    defaults = {
        "page": "register",
        "reg_token": str(uuid.uuid4())[:8],
        "frames_ready": False,
        "captured_frames": [],
        "registered_identity_id": None,
        "registered_name": None,
        "reset_requested": False,
        "camera_done": False,
        "camera_open": False,
        "name_input": "",
        "face_check_result": None,
    }

    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Restore from URL params if session was lost (page refresh / reconnect)
    params = st.query_params
    if not st.session_state.get("registered_identity_id"):
        if "identity_id" in params and "name" in params:
            try:
                st.session_state.registered_identity_id = int(params["identity_id"])
                st.session_state.registered_name = params["name"]
            except Exception:
                pass

# Call immediately
init_session()


# ─── Helpers ─────────────────────────────────────────────────────────

def handle_response(res):
    try:
        return res.json()
    except Exception as e:
        st.error(f"API Error {res.status_code}: {e}")
        return None


def run_pipeline_background(event_id):
    try:
        requests.post(
            f"{INTERNAL_API_URL}/api/pipeline/run/{event_id}",
            json={"folder_path": IMAGES_FOLDER},
            timeout=5
        )
    except Exception:
        pass


def expand_for_person(event_id, identity_id, threshold=0.55):
    try:
        res = requests.post(
            f"{INTERNAL_API_URL}/api/identity/{identity_id}/expand/{event_id}"
            f"?threshold={threshold}",
            timeout=60
        )
        return res.json()
    except Exception:
        return {}


def load_image_safely(img_path):
    for _ in range(3):
        try:
            if not os.path.exists(img_path):
                print(f"❌ Missing file: {img_path}")
                return None

            img = Image.open(img_path)
            img.verify()

            img = Image.open(img_path).convert("RGB")
            return img

        except Exception as e:
            time.sleep(0.1)

    print(f"❌ Failed to load after retries: {img_path}")
    return None


def check_already_registered(name: str):
    """Check if a person with this name is already registered."""
    try:
        res = requests.get(
            f"{INTERNAL_API_URL}/api/identities/{DEFAULT_EVENT_ID}",
            timeout=5
        )
        identities = res.json()
        for identity in identities:
            if (identity["name"].lower().strip() == name.lower().strip()
                    and identity["status"] == "stable"):
                return identity
    except Exception:
        pass
    return None


# ─── Nav ─────────────────────────────────────────────────────────────

def nav():

    # Guard: ensure page key exists before accessing it
    if "page" not in st.session_state:
        st.session_state.page = "register"

    cols = st.columns(4)
    pages = [
        ("register",   "📋 Register"),
        ("my_photos",  "🖼️ My Photos"),
        ("recognize",  "🔍 Recognize"),
        ("add_photos", "📤 Add Photos"),
    ]
    for i, (page_key, label) in enumerate(pages):
        with cols[i]:
            btn_type = "primary" if st.session_state.page == page_key else "secondary"
            if st.button(label, use_container_width=True, type=btn_type, key=f"nav_{page_key}"):
                st.session_state.page = page_key
                st.rerun()
    st.divider()


# ─── Webcam Component ────────────────────────────────────────────────

def webcam_ui(token: str, public_api: str):
    html = f"""
<style>
  *{{box-sizing:border-box;margin:0;padding:0;}}
  body{{background:transparent;font-family:-apple-system,BlinkMacSystemFont,sans-serif;}}
  #wrap{{display:flex;flex-direction:column;align-items:center;gap:10px;padding:8px;width:100%;}}
  #vw{{position:relative;width:100%;max-width:480px;border-radius:14px;overflow:hidden;background:#111;aspect-ratio:4/3;}}
  #video{{width:100%;height:100%;object-fit:cover;display:block;transform:scaleX(-1);}}
  #overlay{{position:absolute;top:0;left:0;width:100%;height:100%;pointer-events:none;}}
  #status{{width:100%;max-width:480px;padding:10px 16px;background:#1e1e2e;color:white;border-radius:8px;font-size:15px;font-weight:bold;text-align:center;}}
  #bar{{width:100%;max-width:480px;height:10px;background:#2a2a3d;border-radius:5px;overflow:hidden;}}
  #fill{{height:100%;width:0%;background:linear-gradient(90deg,#00c6ff,#0072ff);border-radius:5px;transition:width 0.3s;}}
  #chips{{display:flex;gap:8px;justify-content:center;flex-wrap:wrap;width:100%;max-width:480px;}}
  .chip{{padding:6px 14px;border-radius:20px;font-size:13px;font-weight:bold;background:#2a2a3d;color:#888;transition:all 0.3s;flex:1;text-align:center;min-width:80px;max-width:140px;}}
  .chip.active{{background:#0072ff;color:white;}}
  .chip.done{{background:#00b894;color:white;}}
  #done{{display:none;width:100%;max-width:480px;padding:14px;background:#00b894;color:white;border-radius:10px;font-size:16px;font-weight:bold;text-align:center;}}
  #errbox{{display:none;width:100%;max-width:480px;padding:10px;background:#d63031;color:white;border-radius:8px;text-align:center;font-size:14px;}}
</style>
<div id="wrap">
  <div id="vw">
    <video id="video" autoplay playsinline muted></video>
    <canvas id="overlay"></canvas>
  </div>
  <div id="status">📷 Initializing camera...</div>
  <div id="bar"><div id="fill"></div></div>
  <div id="chips">
    <div class="chip active" id="chip-center">😐 Center</div>
    <div class="chip" id="chip-left">⬅️ Left</div>
    <div class="chip" id="chip-right">➡️ Right</div>
  </div>
  <div id="done">✅ Done! Click "Check My Face" below.</div>
  <div id="errbox"></div>
</div>
<canvas id="cap" style="display:none;"></canvas>
<script>
(function(){{
  const API="{public_api}", TOKEN="{token}";
  const video=document.getElementById('video');
  const overlay=document.getElementById('overlay');
  const oc=overlay.getContext('2d');
  const status=document.getElementById('status');
  const fill=document.getElementById('fill');
  const cap=document.getElementById('cap');
  const cc=cap.getContext('2d');
  const errbox=document.getElementById('errbox');
  const vwEl=document.getElementById('vw');

  const POSES=['center','left','right'];
  const INST={{center:'😐 Look straight',left:'⬅️ Turn LEFT',right:'➡️ Turn RIGHT'}};
  const FPP=5;
  let pi=0,frames={{center:[],left:[],right:[]}},lastT=0,done=false,stream=null;

  function syncCanvas(){{
    const r=vwEl.getBoundingClientRect();
    overlay.width=r.width||480;
    overlay.height=r.height||360;
  }}

  function oval(color){{
    syncCanvas();
    const w=overlay.width, h=overlay.height;
    oc.clearRect(0,0,w,h);
    oc.beginPath();
    oc.ellipse(w/2,h/2,w*0.28,h*0.40,0,0,2*Math.PI);
    oc.strokeStyle=color;oc.lineWidth=3;oc.stroke();
  }}

  function snap(){{
    // Capture at native video resolution, un-mirror for correct embedding
    const vw2=video.videoWidth||640, vh2=video.videoHeight||480;
    cap.width=vw2; cap.height=vh2;
    cc.save();
    cc.translate(vw2,0); cc.scale(-1,1);
    cc.drawImage(video,0,0,vw2,vh2);
    cc.restore();
    return cap.toDataURL('image/jpeg',0.92);
  }}

  function updateUI(){{
    POSES.forEach((p,i)=>{{
      const c=document.getElementById('chip-'+p);
      c.className='chip';
      if(i<pi) c.classList.add('done');
      else if(i===pi) c.classList.add('active');
    }});
    const tot=POSES.reduce((s,p)=>s+frames[p].length,0);
    fill.style.width=(tot/(POSES.length*FPP)*100)+'%';
  }}

  function stopCam(){{
    if(stream){{stream.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;}}
  }}

  async function send(){{
    const all=[...frames.center,...frames.left,...frames.right];
    try{{
      const r=await fetch(API+'/api/frame-buffer/store/'+TOKEN,{{
        method:'POST',
        headers:{{'Content-Type':'application/json','ngrok-skip-browser-warning':'true'}},
        body:JSON.stringify({{frames:all}})
      }});
      if(r.ok){{
        stopCam();
        vwEl.style.display='none';
        document.getElementById('bar').style.display='none';
        document.getElementById('chips').style.display='none';
        status.style.display='none';
        document.getElementById('done').style.display='block';
      }} else {{
        errbox.textContent='❌ Upload failed ('+r.status+'). Retry.';
        errbox.style.display='block';
      }}
    }} catch(e){{
      errbox.textContent='❌ Network error: '+e.message;
      errbox.style.display='block';
    }}
  }}

  function tick(){{
    if(done||!stream||video.readyState<2) return;
    const now=Date.now();
    if(now-lastT<700) return;
    frames[POSES[pi]].push(snap());
    lastT=now; updateUI();
    if(frames[POSES[pi]].length>=FPP){{
      pi++;
      if(pi>=POSES.length){{done=true;status.textContent='⏳ Uploading...';oval('#00b894');send();return;}}
      status.textContent=INST[POSES[pi]]+' — get ready...';
      oval('#ffaa00');lastT=now+2000;return;
    }}
    status.textContent=INST[POSES[pi]];
    oval('#0072ff');
  }}

  window.addEventListener('resize',()=>{{syncCanvas();oval('#0072ff');}});

  function startCam(constraints){{
    navigator.mediaDevices.getUserMedia(constraints)
      .then(s=>{{
        stream=s;video.srcObject=s;
        video.onloadedmetadata=()=>{{
          video.play();
          syncCanvas();
          status.textContent=INST['center'];
          oval('#0072ff');
          setInterval(tick,200);
        }};
      }})
      .catch(err=>{{
        if(constraints.video.width){{
          startCam({{video:{{facingMode:'user'}},audio:false}});
        }} else {{
          errbox.textContent='❌ '+err.message+' — On iOS use Safari.';
          errbox.style.display='block';
          status.textContent='❌ Camera unavailable';
        }}
      }});
  }}

  startCam({{video:{{facingMode:'user',width:{{ideal:1280}},height:{{ideal:720}},frameRate:{{ideal:30}}}},audio:false}});
}})();
</script>
"""
    components.html(html, height=560, scrolling=False)


# ─── Page: Register ──────────────────────────────────────────────────

def page_register():
    st.title("📋 Register")

    if st.session_state.get("reset_requested"):
        st.session_state.reset_requested = False
        st.session_state.frames_ready = False
        st.session_state.captured_frames = []
        st.session_state.reg_token = str(uuid.uuid4())[:8]
        st.session_state.camera_done = False
        st.session_state.camera_open = False
        st.session_state.registered_identity_id = None
        st.session_state.registered_name = None
        st.session_state.face_check_result = None
        st.query_params.clear()
        st.rerun()

    # ── Already registered this session ───────────────────────────
    if st.session_state.registered_identity_id:
        name = st.session_state.registered_name
        st.success(f"✅ Registered as **{name}**!")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🖼️ View My Photos", type="primary", use_container_width=True):
                st.session_state.page = "my_photos"
                st.rerun()
        with col2:
            if st.button("🔄 Register Different Person", use_container_width=True):
                st.session_state.reset_requested = True
                st.rerun()
        return

    # ── Step 1: Face scan (always first) ──────────────────────────
    st.markdown("### Step 1 — Scan your face")
    st.caption("Hold each pose for 1 second. Camera closes automatically.")

    if not st.session_state.camera_done:
        if not st.session_state.get("camera_open"):
            # Show button first — don't open camera automatically
            if st.button("📷 Open Camera", type="primary", use_container_width=True):
                st.session_state.camera_open = True
                st.rerun()
        else:
            webcam_ui(st.session_state.reg_token, PUBLIC_API_URL)
    else:
        st.success("✅ Face captured!")

    col1, col2 = st.columns([3, 1])
    with col1:
        scan_clicked = st.button(
            "🔍 Check My Face",
            type="primary",
            use_container_width=True,
            disabled=st.session_state.camera_done
                     and st.session_state.get("face_check_result") is not None
        )
    with col2:
        if st.button("🔄 Reset", use_container_width=True):
            st.session_state.reset_requested = True
            st.rerun()

    if scan_clicked:
        _check_face_and_decide()

    # ── Step 2: Show result of face check ─────────────────────────
    result = st.session_state.get("face_check_result")
    if result is None:
        return

    if result["status"] == "found":
        # Face already registered — log them in directly
        st.success(f"✅ Welcome back, **{result['name']}**!")
        st.caption(f"Face match confidence: {result['similarity']*100:.1f}%")

        st.session_state.registered_identity_id = result["identity_id"]
        st.session_state.registered_name = result["name"]
        st.query_params["identity_id"] = str(result["identity_id"])
        st.query_params["name"] = result["name"]

        if st.button("🖼️ View My Photos", type="primary", use_container_width=True):
            expand_for_person(DEFAULT_EVENT_ID, result["identity_id"])
            st.session_state.page = "my_photos"
            st.rerun()

    elif result["status"] == "new":
        # New face — ask for name, then complete registration
        st.info("New face detected. Enter your name to complete registration.")
        st.markdown("### Step 2 — Enter your name")

        name = st.text_input(
            "Your Full Name",
            placeholder="e.g. Saksham Patni",
            key="reg_name_input"
        )

        if name.strip():
            if st.button("✅ Complete Registration", type="primary",
                         use_container_width=True):
                _complete_registration(name.strip())


def _check_face_and_decide():
    """
    Retrieve captured frames, send to check-face-exists endpoint.
    Store result in session state — never asks for name first.
    """
    token = st.session_state.reg_token

    with st.spinner("Retrieving captured frames..."):
        try:
            res = requests.get(
                f"{INTERNAL_API_URL}/api/frame-buffer/retrieve/{token}",
                timeout=15
            )
            data = res.json()
        except Exception as e:
            st.error(f"Could not retrieve frames: {e}")
            return

    if data.get("status") != "ready" or len(data.get("frames", [])) < 3:
        st.warning("Complete all 3 poses first, then click Check My Face.")
        return

    st.session_state.camera_done = True
    frames = data["frames"]

    # Use best quality frame (center pose, first frame) for face check
    best_frame_b64 = frames[0]
    try:
        b64_data = best_frame_b64.split(",")[1] if "," in best_frame_b64 else best_frame_b64
        img_bytes = base64.b64decode(b64_data.strip())
    except Exception as e:
        st.error(f"Frame decode error: {e}")
        return

    # Store all frames back for potential registration
    st.session_state.captured_frames = frames

    with st.spinner("Checking face..."):
        try:
            res = requests.post(
                f"{INTERNAL_API_URL}/api/check-face-exists/{DEFAULT_EVENT_ID}",
                files={"file": ("frame.jpg", img_bytes, "image/jpeg")},
                timeout=30
            )
            check = res.json()
        except Exception as e:
            st.error(f"Face check failed: {e}")
            return

    if check.get("exists"):
        st.session_state.face_check_result = {
            "status": "found",
            "identity_id": check["identity_id"],
            "name": check["name"],
            "similarity": check["similarity"]
        }
    else:
        st.session_state.face_check_result = {
            "status": "new"
        }

    st.rerun()


def _complete_registration(name: str):
    """Called only for genuinely new faces after face check confirmed no match."""
    frames = st.session_state.get("captured_frames", [])

    if len(frames) < 3:
        st.error("No captured frames found. Please reset and scan again.")
        return

    files = []
    for i, b64 in enumerate(frames):
        try:
            b64_data = b64.split(",")[1] if "," in b64 else b64
            img_bytes = base64.b64decode(b64_data.strip().replace("\n","").replace(" ",""))
            files.append(("files", (f"frame_{i}.jpg", img_bytes, "image/jpeg")))
        except Exception as fe:
            st.warning(f"Skipping frame {i}: {fe}")

    if len(files) < 3:
        st.error("Not enough valid frames. Please reset and try again.")
        return

    with st.spinner(f"Registering {name}..."):
        res = requests.post(
            f"{INTERNAL_API_URL}/api/register-webcam/{DEFAULT_EVENT_ID}?name={name}",
            files=files,
            timeout=60
        )
    result = handle_response(res)

    if not result or "error" in result:
        st.error(f"Registration failed: {result}")
        return

    identity_id = result.get("identity_id")
    st.session_state.registered_identity_id = identity_id
    st.session_state.registered_name = name
    st.session_state.face_check_result = None
    st.query_params["identity_id"] = str(identity_id)
    st.query_params["name"] = name

    with st.spinner("🔄 Finding your photos..."):
        run_pipeline_background(DEFAULT_EVENT_ID)
        time.sleep(3)
        expand_for_person(DEFAULT_EVENT_ID, identity_id)

    st.balloons()
    st.success(f"✅ {name} registered successfully!")
    time.sleep(1)
    st.session_state.page = "my_photos"
    st.rerun()


def check_already_registered(name: str):
    """Check if a person with this name is already registered."""
    try:
        res = requests.get(
            f"{INTERNAL_API_URL}/api/identities/{DEFAULT_EVENT_ID}",
            timeout=5
        )
        identities = res.json()
        # First pass: exact name + stable
        for identity in identities:
            if (identity["name"].lower().strip() == name.lower().strip()
                    and identity["status"] == "stable"):
                return identity
        # Second pass: exact name any status (catches pending after merge)
        for identity in identities:
            if identity["name"].lower().strip() == name.lower().strip():
                # Promote to stable if somehow demoted
                try:
                    requests.post(
                        f"{INTERNAL_API_URL}/api/admin/promote/{DEFAULT_EVENT_ID}",
                        timeout=5
                    )
                except Exception:
                    pass
                return identity
    except Exception:
        pass
    return None


# ─── Page: My Photos ─────────────────────────────────────────────────

def page_my_photos():
    st.title("🖼️ My Photos")

    identity_id = st.session_state.get("registered_identity_id")
    name = st.session_state.get("registered_name")

    if not identity_id:
        st.warning("Please register first.")
        if st.button("Go to Registration"):
            st.session_state.page = "register"
            st.rerun()
        return

    # Check pipeline status
    try:
        status_res = requests.get(
            f"{INTERNAL_API_URL}/api/pipeline/status/{DEFAULT_EVENT_ID}",
            timeout=5
        )
        status_data = status_res.json()
        pipeline_running = status_data.get("status") == "running"
        pipeline_step = status_data.get("step", "")
    except Exception:
        pipeline_running = False
        pipeline_step = ""

    if pipeline_running:
        step_labels = {
            "extracting": "🔍 Scanning photos for faces...",
            "clustering": "🧩 Grouping similar faces...",
            "expanding":  "🔗 Linking photos to people...",
            "promoting":  "✅ Finalizing identities...",
            "merging":    "🔀 Merging duplicates...",
        }
        label = step_labels.get(pipeline_step, "⏳ Processing...")
        st.info(f"{label} This takes 1-3 minutes for large folders.")
        st.progress(0.5)
        # Auto-refresh every 5 seconds while pipeline runs
        time.sleep(5)
        st.rerun()
        return

    tab1, tab2, tab3 = st.tabs([
        f"📌 My Photos ({name})",
        "🗓️ Timeline & Map",
        "🌐 All Event Photos"
    ])

    with tab1:
        _show_my_photos(identity_id, name)

    with tab2:
        _show_timeline_map(identity_id, name)

    with tab3:
        _show_all_photos()


def _show_my_photos(identity_id, name):
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.markdown(f"**Photos where {name} appears:**")
    with col2:
        if st.button("🔄 Refresh", key="refresh_mine"):
            with st.spinner("Re-linking..."):
                expand_for_person(DEFAULT_EVENT_ID, identity_id, threshold=0.55)
            st.rerun()
    with col3:
        if st.button("🔍 Deep Search", key="deep_search",
                     help="Find more photos (may include false matches)"):
            with st.spinner("Deep searching..."):
                expand_for_person(DEFAULT_EVENT_ID, identity_id, threshold=0.45)
            st.rerun()

    try:
        res = requests.get(
            f"{INTERNAL_API_URL}/api/identity/{identity_id}/photos",
            timeout=10
        )
        data = res.json()
    except Exception as e:
        st.error(f"Could not load photos: {e}")
        return

    photo_names = data.get("photos", [])

    if not photo_names:
        st.info("No photos found yet.")
        st.markdown("""
        **Try:**
        1. Click **🔄 Refresh**
        2. Click **🔍 Deep Search**
        3. Upload more photos via **Add Photos**
        """)
        return

    # Build case-insensitive map + sanitized-name map
    try:
        raw_files = os.listdir(IMAGES_FOLDER)
        disk_exact = set(raw_files)
        disk_lower = {f.lower(): f for f in raw_files}
        disk_safe  = {_re.sub(r'[^\w\-_\.]', '_', f).strip('_'): f for f in raw_files}
    except Exception:
        disk_exact, disk_lower, disk_safe = set(), {}, {}

    existing = []
    for p in photo_names:
        if p in disk_exact:
            existing.append(p)
        elif p.lower() in disk_lower:
            existing.append(disk_lower[p.lower()])
        else:
            safe = _re.sub(r'[^\w\-_\.]', '_', p).strip('_')
            if safe in disk_safe:
                existing.append(disk_safe[safe])
    
    # After building the `existing` list, deduplicate by normalized name
    seen = set()
    deduped = []
    for p in existing:
        key = p.strip().lower()
        if key not in seen:
            seen.add(key)
            deduped.append(p)
    existing = deduped

    missing  = len(photo_names) - len(existing)

    st.success(f"Found **{len(existing)}** photos with you!")

    if not existing:
        st.error("No photos found on disk. Check that the images folder is mounted correctly.")
        return

    # Pagination - show 24 at a time
    PAGE_SIZE = 24
    total_pages = max(1, (len(existing) + PAGE_SIZE - 1) // PAGE_SIZE)

    if "photo_page" not in st.session_state:
        st.session_state.photo_page = 0

    # Clamp page to valid range
    st.session_state.photo_page = min(
        st.session_state.photo_page, total_pages - 1
    )

    page      = st.session_state.photo_page
    page_photos = existing[page * PAGE_SIZE:(page + 1) * PAGE_SIZE]

    # Page controls
    if total_pages > 1:
        pc1, pc2, pc3 = st.columns([1, 2, 1])
        with pc1:
            if st.button("◀ Prev", disabled=(page == 0), key="prev_page"):
                st.session_state.photo_page -= 1
                st.rerun()
        with pc2:
            st.markdown(
                f"<div style='text-align:center;padding:6px;color:#888;'>"
                f"Page {page+1} of {total_pages}"
                f"</div>",
                unsafe_allow_html=True
            )
        with pc3:
            if st.button("Next ▶", disabled=(page >= total_pages-1), key="next_page"):
                st.session_state.photo_page += 1
                st.rerun()

    _render_photo_grid(page_photos, key_prefix="mine")


def _show_timeline_map(identity_id, name):
    with st.spinner("Loading photo metadata..."):
        try:
            res = requests.get(
                f"{INTERNAL_API_URL}/api/photos/metadata/{DEFAULT_EVENT_ID}/{identity_id}",
                timeout=60
            )
            # Guard against empty or non-JSON response
            if res.status_code != 200:
                st.error(f"API returned {res.status_code}: {res.text[:200]}")
                return
            if not res.text.strip():
                st.error("API returned empty response. Check that the endpoint exists.")
                return
            photos = res.json()
        except requests.exceptions.Timeout:
            st.error("Request timed out — too many photos to process. Try again.")
            return
        except Exception as e:
            st.error(f"Could not load metadata: {e}")
            return

    if not photos:
        st.info("No photos found.")
        return

    # Split into photos with/without metadata
    with_dt  = [p for p in photos if p.get("datetime")]
    with_gps = [p for p in photos if p.get("lat") and p.get("lon")]
    no_meta  = [p for p in photos if not p.get("datetime") and not p.get("lat")]

    st.markdown(f"**{len(photos)} photos** — "
                f"{len(with_dt)} with timestamp, "
                f"{len(with_gps)} with location")

    # ── Timeline view ──────────────────────────────────────────────
    if with_dt:
        st.markdown("---")
        st.markdown("### 🗓️ Timeline")

        # Group by date
        from collections import defaultdict
        by_date = defaultdict(list)
        for p in with_dt:
            date = p["datetime"][:10]  # YYYY-MM-DD
            by_date[date].append(p)

        for date in sorted(by_date.keys()):
            group = by_date[date]
            try:
                label = datetime.strptime(date, "%Y-%m-%d").strftime("%A, %d %B %Y")
            except Exception:
                label = date

            st.markdown(
                f"<div style='font-size:14px;font-weight:500;color:var(--color-text-primary);"
                f"padding:10px 0 8px;border-bottom:0.5px solid var(--color-border-tertiary);"
                f"margin-bottom:12px;display:flex;align-items:center;gap:8px'>"
                f"{label}"
                f"<span style='font-size:11px;background:var(--color-background-secondary);"
                f"color:var(--color-text-tertiary);padding:2px 8px;border-radius:12px'>"
                f"{len(group)} photo{'s' if len(group)!=1 else ''}</span></div>",
                unsafe_allow_html=True
            )
            _render_photo_grid_from_metadata(
                sorted(group, key=lambda x: x["datetime"]),
                key_prefix=f"tl_{date}"
            )

    # ── Map view ───────────────────────────────────────────────────
    if with_gps:
        st.markdown("---")
        st.markdown("### 🗺️ Location Map")
        st.caption("Photos plotted by where they were taken.")

        # Build map HTML with Leaflet
        markers_js = ""
        for p in with_gps:
            safe_name = p["name"].replace("'", "\\'")
            dt_label  = p["datetime"][:16].replace("T", " ") if p["datetime"] else "Unknown time"
            markers_js += f"""
L.marker([{p['lat']}, {p['lon']}])
  .addTo(map)
  .bindPopup('<b>{safe_name}</b><br>{dt_label}');
"""
        # Center map on mean GPS
        lats = [p["lat"] for p in with_gps]
        lons = [p["lon"] for p in with_gps]
        center_lat = sum(lats) / len(lats)
        center_lon = sum(lons) / len(lons)

        map_html = f"""
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<div id="map" style="width:100%;height:420px;border-radius:12px;"></div>
<script>
  var map = L.map('map').setView([{center_lat},{center_lon}], 14);
  L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
    attribution: '© OpenStreetMap contributors'
  }}).addTo(map);
  {markers_js}
</script>
"""
        components.html(map_html, height=440)

    # ── Photos without metadata ────────────────────────────────────
    if no_meta:
        st.markdown("---")
        with st.expander(f"📷 {len(no_meta)} photos without timestamp or location"):
            _render_photo_grid_from_metadata(no_meta, key_prefix="nometa")


def _show_all_photos():
    st.markdown("**All photos in the event folder:**")

    try:
        all_files = sorted([
            f for f in os.listdir(IMAGES_FOLDER)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))
        ])
    except Exception as e:
        st.error(f"Cannot read images folder: {e}")
        return

    if not all_files:
        st.info("No photos in the event folder yet.")
        return

    st.caption(f"{len(all_files)} photos total")

    # Pagination
    PAGE_SIZE   = 24
    total_pages = max(1, (len(all_files) + PAGE_SIZE - 1) // PAGE_SIZE)

    if "all_photo_page" not in st.session_state:
        st.session_state.all_photo_page = 0

    st.session_state.all_photo_page = min(
        st.session_state.all_photo_page, total_pages - 1
    )

    page        = st.session_state.all_photo_page
    page_photos = all_files[page * PAGE_SIZE:(page + 1) * PAGE_SIZE]

    if total_pages > 1:
        pc1, pc2, pc3 = st.columns([1, 2, 1])
        with pc1:
            if st.button("◀ Prev", disabled=(page == 0), key="all_prev"):
                st.session_state.all_photo_page -= 1
                st.rerun()
        with pc2:
            st.markdown(
                f"<div style='text-align:center;padding:6px;color:#888;'>"
                f"Page {page+1} of {total_pages} "
                f"({len(all_files)} total)"
                f"</div>",
                unsafe_allow_html=True
            )
        with pc3:
            if st.button("Next ▶", disabled=(page >= total_pages-1), key="all_next"):
                st.session_state.all_photo_page += 1
                st.rerun()

    _render_photo_grid(page_photos, key_prefix="all")


def _load_thumbnail(img_path: str, size: int = 300):
    """Returns (thumbnail_bytes, original_bytes). Thumbnail is JPEG compressed."""
    if not os.path.exists(img_path):
        folder = os.path.dirname(img_path)
        name   = os.path.basename(img_path)
        try:
            for f in os.listdir(folder):
                if f.lower() == name.lower():
                    img_path = os.path.join(folder, f)
                    break
        except Exception:
            pass

    if not os.path.exists(img_path):
        return None, None

    try:
        with open(img_path, "rb") as f:
            original_bytes = f.read()

        img = Image.open(_io.BytesIO(original_bytes))
        img.load()
        img = img.convert("RGB")

        # Thumbnail — strictly bounded to size x size
        thumb = img.copy()
        thumb.thumbnail((size, size), Image.LANCZOS)

        # Save thumbnail as compressed JPEG — this is what gets displayed
        thumb_buf = _io.BytesIO()
        thumb.save(thumb_buf, format="JPEG", quality=70, optimize=True)
        thumb_bytes = thumb_buf.getvalue()

        return thumb_bytes, original_bytes
    except Exception:
        return None, None


def _render_photo_grid(photo_names, key_prefix=""):
    THUMB_SIZE   = 260
    COLS_PER_ROW = 3

    for row_start in range(0, len(photo_names), COLS_PER_ROW):
        batch = photo_names[row_start:row_start + COLS_PER_ROW]

        # Build the entire row as one HTML block
        cards_html = ""
        download_data = []  # collect (bytes, name, mime) for download buttons

        for photo_name in batch:
            img_path = os.path.join(IMAGES_FOLDER, photo_name)

            # Case-insensitive resolve
            if not os.path.exists(img_path):
                try:
                    for f in os.listdir(IMAGES_FOLDER):
                        if f.lower() == photo_name.lower():
                            photo_name = f
                            img_path   = os.path.join(IMAGES_FOLDER, f)
                            break
                except Exception:
                    pass

            thumb_bytes, original_bytes = _load_thumbnail(img_path, THUMB_SIZE)

            ext  = os.path.splitext(photo_name)[1].lower()
            mime = {".jpg":"image/jpeg",".jpeg":"image/jpeg",
                    ".png":"image/png",".webp":"image/webp"
                   }.get(ext, "image/jpeg")

            short_name = photo_name
            if len(short_name) > 22:
                n, e = os.path.splitext(short_name)
                short_name = n[:18] + "…" + e

            if thumb_bytes:
                thumb_b64 = base64.b64encode(thumb_bytes).decode()
                img_html = (
                    f'<img src="data:image/jpeg;base64,{thumb_b64}" '
                    f'style="width:100%;aspect-ratio:1;object-fit:cover;'
                    f'display:block;border-radius:10px 10px 0 0;" '
                    f'alt="{short_name}"/>'
                )
                download_data.append((original_bytes, photo_name, mime))
            else:
                img_html = (
                    f'<div style="width:100%;aspect-ratio:1;'
                    f'background:var(--color-background-tertiary);'
                    f'border-radius:10px 10px 0 0;display:flex;'
                    f'align-items:center;justify-content:center;'
                    f'color:var(--color-text-tertiary);font-size:11px">?</div>'
                )
                download_data.append((None, photo_name, mime))

            cards_html += f"""
<div style="background:var(--color-background-primary);
     border:0.5px solid var(--color-border-tertiary);
     border-radius:12px;overflow:hidden;
     display:flex;flex-direction:column;">
  {img_html}
  <div style="padding:8px 10px 10px;flex:1;display:flex;flex-direction:column;gap:6px">
    <p style="font-size:11px;color:var(--color-text-secondary);margin:0;
       white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{short_name}</p>
  </div>
</div>"""

        # Pad to full row if last row is incomplete
        while len(download_data) < COLS_PER_ROW:
            cards_html += '<div></div>'
            download_data.append((None, "", ""))

        st.markdown(f"""
<div style="display:grid;grid-template-columns:repeat({COLS_PER_ROW},minmax(0,1fr));
     gap:10px;margin-bottom:4px">
  {cards_html}
</div>""", unsafe_allow_html=True)

        # Download buttons in matching columns below the image row
        btn_cols = st.columns(COLS_PER_ROW, gap="small")
        for ci, (data, fname, fmime) in enumerate(download_data):
            with btn_cols[ci]:
                if data and fname:
                    st.download_button(
                        label="⬇ Download",
                        data=data,
                        file_name=fname,
                        mime=fmime,
                        key=f"{key_prefix}_{row_start}_{ci}",
                        use_container_width=True
                    )


def _render_photo_grid_from_metadata(photos, key_prefix=""):
    THUMB_SIZE   = 260
    COLS_PER_ROW = 3

    for row_start in range(0, len(photos), COLS_PER_ROW):
        batch = photos[row_start:row_start + COLS_PER_ROW]

        cards_html   = ""
        download_data = []

        for photo in batch:
            photo_name = photo["name"]
            img_path   = os.path.join(IMAGES_FOLDER, photo_name)

            if not os.path.exists(img_path):
                try:
                    for f in os.listdir(IMAGES_FOLDER):
                        if f.lower() == photo_name.lower():
                            photo_name = f
                            img_path   = os.path.join(IMAGES_FOLDER, f)
                            break
                except Exception:
                    pass

            thumb_bytes, original_bytes = _load_thumbnail(img_path, THUMB_SIZE)

            ext  = os.path.splitext(photo_name)[1].lower()
            mime = {".jpg":"image/jpeg",".jpeg":"image/jpeg",
                    ".png":"image/png",".webp":"image/webp"
                   }.get(ext, "image/jpeg")

            # Time label
            time_html = ""
            if photo.get("datetime"):
                try:
                    t      = datetime.fromisoformat(photo["datetime"])
                    tstr   = t.strftime("%I:%M %p").lstrip("0")
                    suffix = " ~" if photo.get("dt_estimated") else ""
                    loc    = " · 📍" if photo.get("lat") else ""
                    time_html = (
                        f'<p style="font-size:11px;color:var(--color-text-tertiary);'
                        f'margin:0">{tstr}{suffix}{loc}</p>'
                    )
                except Exception:
                    pass

            short_name = photo_name
            if len(short_name) > 22:
                n, e = os.path.splitext(short_name)
                short_name = n[:18] + "…" + e

            if thumb_bytes:
                thumb_b64 = base64.b64encode(thumb_bytes).decode()
                img_html = (
                    f'<img src="data:image/jpeg;base64,{thumb_b64}" '
                    f'style="width:100%;aspect-ratio:1;object-fit:cover;'
                    f'display:block;border-radius:10px 10px 0 0;" '
                    f'alt="{short_name}"/>'
                )
                download_data.append((original_bytes, photo_name, mime))
            else:
                img_html = (
                    f'<div style="width:100%;aspect-ratio:1;'
                    f'background:var(--color-background-tertiary);'
                    f'border-radius:10px 10px 0 0;display:flex;'
                    f'align-items:center;justify-content:center;'
                    f'color:var(--color-text-tertiary);font-size:11px">?</div>'
                )
                download_data.append((None, photo_name, mime))

            cards_html += f"""
<div style="background:var(--color-background-primary);
     border:0.5px solid var(--color-border-tertiary);
     border-radius:12px;overflow:hidden;
     display:flex;flex-direction:column;">
  {img_html}
  <div style="padding:8px 10px 10px;flex:1;display:flex;flex-direction:column;gap:3px">
    <p style="font-size:11px;color:var(--color-text-secondary);margin:0;
       white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{short_name}</p>
    {time_html}
  </div>
</div>"""

        while len(download_data) < COLS_PER_ROW:
            cards_html += '<div></div>'
            download_data.append((None, "", ""))

        st.markdown(f"""
<div style="display:grid;grid-template-columns:repeat({COLS_PER_ROW},minmax(0,1fr));
     gap:10px;margin-bottom:4px">
  {cards_html}
</div>""", unsafe_allow_html=True)

        btn_cols = st.columns(COLS_PER_ROW, gap="small")
        for ci, (data, fname, fmime) in enumerate(download_data):
            with btn_cols[ci]:
                if data and fname:
                    st.download_button(
                        label="⬇ Download",
                        data=data,
                        file_name=fname,
                        mime=fmime,
                        key=f"meta_{key_prefix}_{row_start}_{ci}",
                        use_container_width=True
                    )


def _pad_to_square(img: Image.Image, target_size=(300, 300)) -> Image.Image:
    """Resize image to fit within target, pad with black to make uniform size."""
    img = img.convert("RGB")
    img.thumbnail(target_size, Image.LANCZOS)
    # Create black square canvas
    result = Image.new("RGB", target_size, (20, 20, 30))
    # Center the image
    offset_x = (target_size[0] - img.width) // 2
    offset_y = (target_size[1] - img.height) // 2
    result.paste(img, (offset_x, offset_y))
    return result


# ─── Page: Recognize ─────────────────────────────────────────────────

def page_recognize():
    st.title("🔍 Recognize Faces")
    st.caption("Upload any photo to identify everyone in it.")

    uploaded = st.file_uploader(
        "Upload a photo",
        type=["jpg","jpeg","png"],
        key="recognize_upload"
    )

    if not uploaded:
        return

    image = Image.open(uploaded)
    st.image(image, caption="Uploaded Image", width=580)

    if not st.button("🔍 Recognize Faces", type="primary"):
        return

    with st.spinner("Analyzing faces..."):
        files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
        try:
            res = requests.post(
                f"{INTERNAL_API_URL}/api/recognize/{DEFAULT_EVENT_ID}",
                files=files,
                timeout=60
            )
            result = handle_response(res)
        except Exception as e:
            st.error(f"Recognition failed: {e}")
            return

    if not result:
        return

    faces = result.get("results", [])
    total = result.get("faces_detected", 0)

    if total == 0:
        st.warning("No faces detected in this image.")
        return

    st.markdown(f"### Detected **{total}** face(s)")

    known   = [f for f in faces if f["name"] != "Unknown"]
    unknown = [f for f in faces if f["name"] == "Unknown"]

    if known:
        st.markdown("#### ✅ Recognized People")
        # Show as metric cards
        cols = st.columns(min(len(known), 4))
        for i, face in enumerate(known):
            with cols[i % 4]:
                confidence = face['similarity'] * 100
                color = "green" if confidence >= 65 else "orange"
                st.markdown(
                    f"""
                    <div style="background:#1e1e2e;border-radius:10px;padding:12px;
                                text-align:center;border-left:4px solid {'#00b894' if confidence>=65 else '#fdcb6e'}">
                        <div style="font-size:20px;font-weight:bold;color:white">{face['name']}</div>
                        <div style="color:{'#00b894' if confidence>=65 else '#fdcb6e'};font-size:16px">
                            {confidence:.1f}% match
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    if unknown:
        st.markdown(f"#### ❓ {len(unknown)} Unrecognized Face(s)")
        st.caption("These people haven't registered yet.")

    # ✅ Draw bboxes on image and show annotated version
    if faces:
        st.markdown("#### 📍 Face Locations")
        img_cv = np.array(image.convert("RGB"))
        img_cv = img_cv[:, :, ::-1].copy()  # RGB to BGR

        for face in faces:
            bbox = face.get("bbox")
            if not bbox:
                continue
            x1, y1, x2, y2 = bbox
            color = (0, 200, 100) if face["name"] != "Unknown" else (100, 100, 100)
            cv2.rectangle(img_cv, (x1,y1), (x2,y2), color, 2)
            label = f"{face['name']} {face['similarity']*100:.0f}%"
            cv2.putText(img_cv, label, (x1, y1-8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        img_annotated = Image.fromarray(img_cv[:, :, ::-1])
        st.image(img_annotated, caption="Annotated Result", width=580)


# ─── Page: Add Photos ────────────────────────────────────────────────

def page_add_photos():
    st.title("📤 Add Photos")
    st.caption(
        "Upload photos to the image folder. "
        "The system will scan them and link them to registered people automatically."
    )

    # Show current folder stats
    try:
        existing = sorted([
            f for f in os.listdir(IMAGES_FOLDER)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))
        ])
        st.info(f"📁 Current folder has **{len(existing)}** photos.")
    except Exception:
        st.info("📁 Images folder is empty or not accessible.")

    st.markdown("---")

    uploaded_files = st.file_uploader(
        "Select photos to upload",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="add_photos_uploader"
    )

    if not uploaded_files:
        st.markdown("""
        **How it works:**
        1. Select one or more photos above
        2. Click **Upload & Process**
        3. Photos are saved to the images folder
        4. The system scans all faces automatically in background
        5. Go to **My Photos** → click Refresh to see newly linked photos
        """)
        return

    st.info(f"**{len(uploaded_files)}** photo(s) selected.")

    if st.button("📤 Upload & Process", type="primary"):
        import re as _re
        saved  = []
        failed = []

        progress_bar  = st.progress(0)
        status_text   = st.empty()

        for idx, file in enumerate(uploaded_files):
            try:
                safe_name = _re.sub(r'[^\w\-_\.]', '_', file.name).strip('_')
                # Avoid empty name
                if not safe_name or safe_name == '_':
                    safe_name = f"photo_{idx}.jpg"
                dest = os.path.join(IMAGES_FOLDER, safe_name)
                with open(dest, "wb") as f:
                    f.write(file.getvalue())
                saved.append(safe_name)
            except Exception as e:
                failed.append(file.name)
                logging.warning(f"Failed to save {file.name}: {e}")

            progress_bar.progress((idx + 1) / len(uploaded_files))
            status_text.text(f"Saving {idx+1}/{len(uploaded_files)}...")

        progress_bar.empty()
        status_text.empty()

        if saved:
            st.success(f"✅ {len(saved)} photo(s) uploaded!")

        if failed:
            st.warning(f"⚠️ {len(failed)} photo(s) failed: {', '.join(failed[:5])}")

        # Trigger pipeline in background
        if saved:
            with st.spinner("🔄 Starting face detection pipeline..."):
                run_pipeline_background(DEFAULT_EVENT_ID)
                time.sleep(2)

                # If user is registered, expand their photos immediately
                identity_id = st.session_state.get("registered_identity_id")
                if identity_id:
                    expand_for_person(DEFAULT_EVENT_ID, identity_id)

            st.success(
                "🔄 Pipeline started! "
                "Go to **My Photos** → click Refresh after 1-3 minutes."
            )

            col1, col2 = st.columns(2)
            with col1:
                if st.button("🖼️ Go to My Photos", type="primary",
                             use_container_width=True):
                    st.session_state.page = "my_photos"
                    st.rerun()
            with col2:
                if st.button("📤 Upload More", use_container_width=True):
                    st.rerun()


# ─── Main ────────────────────────────────────────────────────────────

st.title("📸 Face Recognition System")
nav()

if st.session_state.page == "register":
    page_register()
elif st.session_state.page == "my_photos":
    page_my_photos()
elif st.session_state.page == "recognize":
    page_recognize()
elif st.session_state.page == "add_photos":
    page_add_photos()

