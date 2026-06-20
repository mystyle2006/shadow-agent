import json
import os
import re
import subprocess
import tempfile
from typing import Callable

import anthropic

FFMPEG = "/usr/local/opt/ffmpeg-full/bin/ffmpeg"
FFPROBE = "/usr/local/opt/ffmpeg-full/bin/ffprobe"


def get_video_info(video_path: str) -> dict:
    result = subprocess.run(
        [FFPROBE, "-v", "quiet", "-print_format", "json", "-show_streams", video_path],
        capture_output=True, text=True, check=True,
    )
    streams = json.loads(result.stdout)["streams"]
    video = next(s for s in streams if s["codec_type"] == "video")
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    num, den = map(int, video["avg_frame_rate"].split("/"))
    return {
        "width": int(video["width"]),
        "height": int(video["height"]),
        "fps": round(num / den, 3),
        "sample_rate": int(audio["sample_rate"]) if audio else 44100,
    }


def extract_audio(video_path: str, output_path: str):
    subprocess.run(
        [FFMPEG, "-y", "-i", video_path, "-vn", "-ar", "16000", "-ac", "1", "-f", "wav", output_path],
        capture_output=True, check=True,
    )


def transcribe(audio_path: str, language: str) -> list[dict]:
    from faster_whisper import WhisperModel

    lang = None if language == "auto" else language
    model = WhisperModel("base", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(
        audio_path, beam_size=5, language=lang,
        vad_filter=True, vad_parameters={"min_silence_duration_ms": 400},
    )
    return [
        {"text": seg.text.strip(), "start": seg.start, "end": seg.end}
        for seg in segments
        if seg.text.strip() and (seg.end - seg.start) >= 1.0
    ]


def select_sentences(segments: list[dict]) -> list[dict]:
    client = anthropic.Anthropic()

    lines = "\n".join(
        f"{i}. [{s['start']:.1f}s-{s['end']:.1f}s] ({s['end']-s['start']:.1f}초) {s['text']}"
        for i, s in enumerate(segments)
    )
    count = min(10, len(segments))

    prompt = f"""다음은 영상 자막입니다. 쉐도잉 연습에 가장 좋은 {count}개 문장을 선택해주세요.

선택 기준:
- 2~8초 사이 문장 우선
- 자연스러운 구어체 표현
- 실생활에서 자주 쓰이는 유용한 표현
- 억양/리듬 연습에 적합한 다양한 문장 구조
- 너무 단편적이거나 불완전한 문장 제외

자막:
{lines}

반드시 아래 JSON 형식으로만 응답하세요 (다른 텍스트 없이):
{{"selected": [인덱스 숫자 {count}개]}}"""

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.content[0].text
    m = re.search(r'"selected"\s*:\s*\[([^\]]+)\]', text)
    if not m:
        raise ValueError(f"Claude 응답 파싱 실패: {text}")

    indices = [int(x.strip()) for x in m.group(1).split(",") if x.strip().isdigit()]
    return [segments[i] for i in indices[:count] if i < len(segments)]


def cut_segment(video_path: str, start: float, end: float, output_path: str):
    """프레임 정확도로 구간 잘라내기 (싱크 보장)"""
    duration = end - start
    subprocess.run(
        [
            FFMPEG, "-y",
            "-ss", str(start), "-i", video_path,
            "-t", str(duration),
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-c:a", "aac", "-ar", "44100", "-ac", "2",
            "-avoid_negative_ts", "make_zero",
            output_path,
        ],
        capture_output=True, check=True,
    )


def concat_clips(clip_paths: list[str], output_path: str):
    list_file = output_path + ".txt"
    with open(list_file, "w") as f:
        for p in clip_paths:
            f.write(f"file '{p}'\n")
    subprocess.run(
        [FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", list_file, "-c", "copy", output_path],
        capture_output=True, check=True,
    )
    os.unlink(list_file)


def process_video(
    input_path: str,
    output_path: str,
    language: str = "auto",
    repeat_count: int = 10,
    on_progress: Callable[[int, str], None] | None = None,
):
    def prog(p: int, msg: str):
        if on_progress:
            on_progress(p, msg)

    with tempfile.TemporaryDirectory() as tmp:
        prog(5, "오디오 추출 중...")
        audio = os.path.join(tmp, "audio.wav")
        extract_audio(input_path, audio)

        prog(15, "음성 인식 중... (영상 길이에 따라 수 분 소요될 수 있습니다)")
        segments = transcribe(audio, language)

        if len(segments) < 3:
            raise ValueError(
                "자막을 충분히 추출하지 못했습니다. "
                "영상에 명확한 음성이 있는지, 언어 설정이 맞는지 확인해주세요."
            )

        prog(50, f"AI가 쉐도잉 문장 선택 중... (전체 {len(segments)}개 구간)")
        selected = select_sentences(segments)

        # 각 구간을 한 번만 잘라서 concat 리스트에 N번 참조
        all_clips: list[str] = []
        for s_idx, sentence in enumerate(selected):
            prog(
                55 + int(35 * s_idx / len(selected)),
                f"구간 자르는 중... {s_idx + 1}/{len(selected)}",
            )
            clip = os.path.join(tmp, f"s{s_idx}.mp4")
            cut_segment(input_path, sentence["start"], sentence["end"], clip)
            for _ in range(repeat_count):
                all_clips.append(clip)

        prog(92, "영상 합치는 중...")
        concat_clips(all_clips, output_path)
        prog(100, "완료!")
