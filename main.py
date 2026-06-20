import uuid
from pathlib import Path
from threading import Thread

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from processor import process_video

app = FastAPI()

UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

jobs: dict[str, dict] = {}


@app.get("/", response_class=HTMLResponse)
async def home():
    return Path("templates/index.html").read_text(encoding="utf-8")


@app.post("/process")
async def start(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    language: str = Form(default="auto"),
    repeat_count: int = Form(default=10),
):
    job_id = uuid.uuid4().hex[:10]
    suffix = Path(video.filename or "video.mp4").suffix or ".mp4"
    input_path = UPLOAD_DIR / f"{job_id}{suffix}"
    output_path = OUTPUT_DIR / f"{job_id}_shadowing.mp4"

    input_path.write_bytes(await video.read())
    jobs[job_id] = {"status": "queued", "progress": 0, "message": "대기 중..."}

    def run():
        try:
            process_video(
                str(input_path),
                str(output_path),
                language=language,
                repeat_count=repeat_count,
                on_progress=lambda p, m: jobs.update(
                    {job_id: {"status": "processing", "progress": p, "message": m}}
                ),
            )
            jobs[job_id] = {"status": "done", "progress": 100, "message": "완료!"}
        except Exception as e:
            jobs[job_id] = {"status": "error", "progress": 0, "message": str(e)}

    # BackgroundTasks blocks uploads — run in thread so file upload returns immediately
    Thread(target=run, daemon=True).start()
    return {"job_id": job_id}


@app.get("/status/{job_id}")
async def status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "job not found")
    return jobs[job_id]


@app.get("/download/{job_id}")
async def download(job_id: str):
    output_path = OUTPUT_DIR / f"{job_id}_shadowing.mp4"
    if not output_path.exists():
        raise HTTPException(404, "파일 없음")
    return FileResponse(output_path, filename="shadowing.mp4", media_type="video/mp4")
