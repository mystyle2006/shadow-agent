import json
import uuid
from datetime import datetime
from pathlib import Path
from threading import Thread

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from processor import build_video, extract_only

app = FastAPI()

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
JOBS_DIR = Path("jobs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
JOBS_DIR.mkdir(exist_ok=True)

jobs: dict[str, dict] = {}    # 추출 작업
builds: dict[str, dict] = {}  # 영상 생성 작업


def _save_job(job_id: str):
    """추출 완료된 작업을 jobs/{job_id}.json으로 저장해 서버 재시작/새로고침 후에도 불러올 수 있게 한다."""
    (JOBS_DIR / f"{job_id}.json").write_text(
        json.dumps(jobs[job_id], ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _load_jobs_from_disk():
    for f in JOBS_DIR.glob("*.json"):
        try:
            jobs[f.stem] = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue


_load_jobs_from_disk()


@app.get("/", response_class=HTMLResponse)
async def home():
    return Path("templates/index.html").read_text(encoding="utf-8")


# ── 1단계: 업로드 + 문장 추출 ──────────────────────────────────────────

@app.post("/process")
async def process(
    video: UploadFile = File(...),
    language: str = Form(default="auto"),
):
    job_id = uuid.uuid4().hex[:10]
    suffix = Path(video.filename or "video.mp4").suffix or ".mp4"
    input_path = UPLOAD_DIR / f"{job_id}{suffix}"
    input_path.write_bytes(await video.read())

    jobs[job_id] = {
        "status": "processing",
        "progress": 0,
        "message": "대기 중...",
        "input_path": str(input_path),
        "sentences": None,
        "original_filename": video.filename or "video.mp4",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    def run():
        def on_progress(p, m):
            jobs[job_id].update({"progress": p, "message": m})

        try:
            sentences = extract_only(str(input_path), language=language, on_progress=on_progress)
            jobs[job_id].update({
                "status": "done",
                "progress": 100,
                "message": f"{len(sentences)}개 문장 추출 완료",
                "sentences": sentences,
            })
            _save_job(job_id)
        except Exception as e:
            jobs[job_id].update({"status": "error", "progress": 0, "message": str(e)})

    Thread(target=run, daemon=True).start()
    return {"job_id": job_id}


@app.get("/status/{job_id}")
async def status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404)
    j = jobs[job_id]
    return {
        "status": j["status"],
        "progress": j["progress"],
        "message": j["message"],
        "sentence_count": len(j["sentences"]) if j["sentences"] else 0,
    }


@app.get("/sentences/{job_id}")
async def get_sentences(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404)
    return {"sentences": jobs[job_id].get("sentences") or []}


@app.get("/history")
async def history():
    items = [
        {
            "job_id": jid,
            "filename": j.get("original_filename", ""),
            "created_at": j.get("created_at", ""),
            "sentence_count": len(j.get("sentences") or []),
        }
        for jid, j in jobs.items()
        if j.get("status") == "done"
    ]
    items.sort(key=lambda x: x["created_at"], reverse=True)
    return {"jobs": items}


@app.delete("/history/{job_id}")
async def delete_history(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404)
    input_path = Path(jobs[job_id].get("input_path", ""))
    if input_path.exists():
        input_path.unlink()
    (JOBS_DIR / f"{job_id}.json").unlink(missing_ok=True)
    del jobs[job_id]
    return {"ok": True}


@app.get("/video/{job_id}")
async def get_video(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404)
    p = Path(jobs[job_id]["input_path"])
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4")


# ── 2단계: 선택한 문장으로 영상 생성 ────────────────────────────────────

class BuildRequest(BaseModel):
    job_id: str
    sentence_indices: list[int]
    phrasal_indices: list[int] = []
    time_overrides: dict[int, dict[str, float]] = {}
    repeat_count: int = 10


@app.post("/build")
async def build(req: BuildRequest):
    if req.job_id not in jobs:
        raise HTTPException(404, "job not found")

    sentences_all = jobs[req.job_id].get("sentences") or []
    phrasal_set = set(req.phrasal_indices)
    selected = []
    for i in req.sentence_indices:
        if i >= len(sentences_all):
            continue
        sent = dict(sentences_all[i])
        sent["show_phrasal"] = i in phrasal_set
        override = req.time_overrides.get(i)
        if override:
            sent["start"] = override.get("start", sent["start"])
            sent["end"] = override.get("end", sent["end"])
        selected.append(sent)
    if not selected:
        raise HTTPException(400, "선택된 문장이 없습니다")

    input_path = jobs[req.job_id]["input_path"]
    build_id = uuid.uuid4().hex[:10]
    output_path = OUTPUT_DIR / f"{build_id}_shadowing.mp4"

    builds[build_id] = {"status": "processing", "progress": 0, "message": "영상 생성 시작..."}

    def run():
        def on_progress(p, m):
            builds[build_id].update({"progress": p, "message": m})
        try:
            build_video(input_path, str(output_path), selected, req.repeat_count, on_progress)
            builds[build_id].update({"status": "done", "progress": 100, "message": "완료!"})
        except Exception as e:
            builds[build_id].update({"status": "error", "progress": 0, "message": str(e)})

    Thread(target=run, daemon=True).start()
    return {"build_id": build_id}


@app.get("/build-status/{build_id}")
async def build_status(build_id: str):
    if build_id not in builds:
        raise HTTPException(404)
    return builds[build_id]


@app.get("/download/{build_id}")
async def download(build_id: str):
    p = OUTPUT_DIR / f"{build_id}_shadowing.mp4"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, filename="shadowing.mp4", media_type="video/mp4")
