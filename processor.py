import json
import os
import re
import subprocess
import tempfile
from typing import Callable

import anthropic

FFMPEG = "/usr/local/opt/ffmpeg-full/bin/ffmpeg"
FFPROBE = "/usr/local/opt/ffmpeg-full/bin/ffprobe"
FONT   = "/System/Library/Fonts/AppleSDGothicNeo.ttc"


# ── 공통 유틸 ──────────────────────────────────────────────────────────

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


def get_duration(path: str) -> float:
    result = subprocess.run(
        [FFPROBE, "-v", "quiet", "-print_format", "json", "-show_format", path],
        capture_output=True, text=True, check=True,
    )
    return float(json.loads(result.stdout)["format"]["duration"])


def extract_audio(video_path: str, output_path: str):
    subprocess.run(
        [FFMPEG, "-y", "-i", video_path,
         "-vn", "-ar", "16000", "-ac", "1", "-f", "wav", output_path],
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


# ── Claude 문장 추출 ───────────────────────────────────────────────────

def extract_sentences(segments: list[dict]) -> list[dict]:
    client = anthropic.Anthropic()

    lines = "\n".join(
        f"{i}. [{s['start']:.1f}s-{s['end']:.1f}s] ({s['end']-s['start']:.1f}초) {s['text']}"
        for i, s in enumerate(segments)
    )
    min_count = min(10, len(segments))
    max_count = len(segments)

    prompt = f"""다음은 영상 자막입니다. 쉐도잉 연습에 적합한 문장을 최대한 많이 골라주세요.
인덱스 범위는 0~{max_count - 1}입니다.

선택 기준 (하나라도 해당되면 포함):
- 자연스러운 구어체 표현
- 실생활에서 자주 쓰이는 유용한 표현
- 억양/리듬 연습에 좋은 문장 (의문문, 감탄문, 강조 포함)
- 연음·축약이 포함된 문장 (gonna, wanna, I'd, let's 등)
- 구동사(phrasal verb)가 포함된 문장

제외 기준:
- 1초 미만의 너무 짧은 단편
- 문법적으로 불완전한 파편
- 숫자·고유명사만 나열된 문장

최소 {min_count}개 이상 선택하세요. 적합한 문장이 많을수록 더 많이 포함하세요.
중복 인덱스 없이 서로 다른 인덱스만 사용하세요.

자막:
{lines}

반드시 아래 JSON 형식으로만 응답하세요 (다른 텍스트 없이):
{{
  "selected": [
    {{
      "index": 인덱스숫자,
      "meaning": "한국어 뜻 (1줄, 자연스럽게)",
      "reason": "선정 이유 (한국어 1~2문장, 발음/억양/표현 측면 구체적으로. 필요시 뜻 언급)",
      "phrasal_verbs": [
        {{"verb": "phrasal verb 원형", "meaning": "이 문장에서의 의미와 뉘앙스 (한국어)"}}
      ]
    }}
  ]
}}
구동사가 없으면 phrasal_verbs를 빈 배열 []로 표시하세요."""

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=8192,
        messages=[{"role": "user", "content": prompt}],
    )

    text = response.content[0].text

    # JSON 추출 — 잘린 경우 완전한 마지막 항목까지만 복구
    def parse_response(raw: str) -> list:
        m = re.search(r'\{.*\}', raw, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())["selected"]
            except json.JSONDecodeError:
                pass

        # 잘린 JSON 복구: 완전한 객체만 추출
        items = re.findall(r'\{[^{}]*"index"\s*:\s*\d+[^{}]*\}', raw, re.DOTALL)
        recovered = []
        for item in items:
            try:
                recovered.append(json.loads(item))
            except json.JSONDecodeError:
                continue
        if recovered:
            return recovered
        raise ValueError(f"Claude 응답 파싱 실패: {raw[:300]}")

    selected_raw = parse_response(text)
    seen, result = set(), []
    for item in selected_raw:
        idx = max(0, min(item["index"], len(segments) - 1))
        if idx in seen:
            continue
        seen.add(idx)
        result.append({
            **segments[idx],
            "meaning":       item.get("meaning", ""),
            "reason":        item.get("reason", ""),
            "phrasal_verbs": item.get("phrasal_verbs", []),
        })
    return result


# ── FFmpeg 헬퍼 ────────────────────────────────────────────────────────

def _esc(text: str) -> str:
    """FFmpeg drawtext 값(single-quote 안)에서 특수문자 이스케이프"""
    return (
        text.replace("\\", "\\\\")
            .replace("'",  "’")   # 작은따옴표 → 오른쪽 따옴표 (파싱 오류 방지)
            .replace(":",  "\\:")
            .replace("[",  "\\[")
            .replace("]",  "\\]")
            .replace("%",  "\\%")
    )


def _dt(text: str, size: int, color: str, x: str, y: str, box_color: str = "black@0.72", border: int = 8) -> str:
    """drawtext 필터 조각 생성"""
    return (
        f"drawtext=fontfile='{FONT}':text='{_esc(text)}'"
        f":fontsize={size}:fontcolor={color}"
        f":box=1:boxcolor={box_color}:boxborderw={border}"
        f":x={x}:y={y}"
    )


def _wrap(text: str, max_chars: int) -> list[str]:
    """텍스트를 단어 경계에서 max_chars 길이로 줄바꿈"""
    words = text.split()
    lines, cur = [], []
    length = 0
    for w in words:
        add = len(w) + (1 if cur else 0)
        if length + add <= max_chars:
            cur.append(w)
            length += add
        else:
            if cur:
                lines.append(" ".join(cur))
            cur, length = [w], len(w)
    if cur:
        lines.append(" ".join(cur))
    return lines[:3]  # 최대 3줄


def _dt_lines(text: str, size: int, color: str, y_center: str,
              video_width: int, box_color: str = "black@0.72", border: int = 8) -> list[str]:
    """긴 텍스트는 자동 줄바꿈해서 drawtext 필터 리스트 반환"""
    max_chars = max(20, int(video_width * 0.88 / (size * 0.56)))
    lines = _wrap(text, max_chars)
    line_h = size + 6
    total_h = line_h * len(lines)
    result = []
    for i, line in enumerate(lines):
        y = f"({y_center})-{total_h // 2}+{i * line_h}"
        result.append(_dt(line, size, color, "(w-text_w)/2", y, box_color, border))
    return result


def _counter_dt(clip_dur: float, total: int, size: int = 28) -> str:
    """반복 횟수 카운터 drawtext (우측 상단, 동적 계산)"""
    expr = f"%{{eif\\:floor(t/{clip_dur:.4f})+1\\:d}}/{total}"
    return (
        f"drawtext=fontfile='{FONT}':text='{expr}'"
        f":fontsize={size}:fontcolor=yellow"
        f":box=1:boxcolor=black@0.65:boxborderw=8"
        f":x=w-text_w-16:y=16"
    )


def _encode(args: list):
    subprocess.run(args, capture_output=True, check=True)


def _cut(video_path: str, start: float, end: float, vf: str | None, output_path: str):
    """원본에서 구간 잘라내기 (vf 있으면 오버레이 포함)"""
    cmd = [
        FFMPEG, "-y",
        "-ss", str(start), "-i", video_path,
        "-t", str(end - start),
    ]
    if vf:
        cmd += ["-vf", vf]
    cmd += [
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-c:a", "aac", "-ar", "44100", "-ac", "2",
        "-avoid_negative_ts", "make_zero",
        output_path,
    ]
    _encode(cmd)


def _loop(base: str, clip_dur: float, n: int, vf: str | None, output_path: str):
    """base 클립을 n회 루프하면서 vf 오버레이 적용"""
    cmd = [
        FFMPEG, "-y",
        "-stream_loop", str(n - 1), "-i", base,
        "-t", str(clip_dur * n),
    ]
    if vf:
        cmd += ["-vf", vf]
    cmd += [
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-c:a", "aac",
        output_path,
    ]
    _encode(cmd)


def concat_clips(clip_paths: list[str], output_path: str):
    list_file = output_path + ".txt"
    with open(list_file, "w") as f:
        for p in clip_paths:
            f.write(f"file '{p}'\n")
    _encode([FFMPEG, "-y", "-f", "concat", "-safe", "0",
             "-i", list_file, "-c", "copy", output_path])
    os.unlink(list_file)


# ── 영상 생성 ──────────────────────────────────────────────────────────

def build_video(
    input_path: str,
    output_path: str,
    sentences: list[dict],
    repeat_count: int = 10,
    on_progress: Callable[[int, str], None] | None = None,
):
    def prog(p: int, msg: str):
        if on_progress:
            on_progress(p, msg)

    with tempfile.TemporaryDirectory() as tmp:
        all_clips: list[str] = []
        n = len(sentences)

        for idx, s in enumerate(sentences):
            prog(int(88 * idx / n), f"문장 {idx + 1}/{n} 처리 중...")

            start, end      = s["start"], s["end"]
            text_en         = s["text"]
            text_ko         = s.get("meaning", "")

            info = get_video_info(input_path)
            w, h  = info["width"], info["height"]
            fs_ko = max(22, min(36, h // 20))
            fs_en = max(20, min(32, h // 24))
            fs_ct = max(20, min(28, h // 26))

            # ── Phase 1: 자막 없이 × 3 ──────────────────────────────
            p1 = os.path.join(tmp, f"s{idx}_p1.mp4")
            _cut(input_path, start, end, None, p1)
            all_clips += [p1] * 3

            # 재인코딩 시 프레임/오디오 프레임 단위로 길이가 미세하게 달라질 수 있어
            # 루프 길이 계산은 요청한 길이 대신 실제 인코딩된 길이를 기준으로 한다.
            # (그렇지 않으면 누적 오차로 마지막 반복 구간 끝부분이 잘림)
            loop_dur = get_duration(p1)

            # ── Phase 2: 한국어 뜻만 × 3 ────────────────────────────
            p2 = os.path.join(tmp, f"s{idx}_p2.mp4")
            if text_ko:
                vf2 = ",".join(_dt_lines(text_ko, fs_ko, "white", "h*0.86", w))
            else:
                vf2 = None
            _cut(input_path, start, end, vf2, p2)
            all_clips += [p2] * 3

            # ── Phase 3: 뜻 + 영어 자막 + 카운터 × N ────────────────
            p3 = os.path.join(tmp, f"s{idx}_p3.mp4")
            parts3: list[str] = []
            parts3 += _dt_lines(text_en, fs_en, "#d0d0d0", "h*0.76", w)
            if text_ko:
                parts3 += _dt_lines(text_ko, fs_ko, "white", "h*0.88", w)
            parts3.append(_counter_dt(loop_dur, repeat_count, fs_ct))
            _loop(p1, loop_dur, repeat_count, ",".join(parts3), p3)
            all_clips.append(p3)

            # ── Phase 4: 카운터만 × N ────────────────────────────────
            p4 = os.path.join(tmp, f"s{idx}_p4.mp4")
            _loop(p1, loop_dur, repeat_count, _counter_dt(loop_dur, repeat_count, max(22, min(28, h // 26))), p4)
            all_clips.append(p4)

        prog(92, "영상 합치는 중...")
        concat_clips(all_clips, output_path)
        prog(100, "완료!")


# ── 추출 전용 (영상 생성 없음) ─────────────────────────────────────────

def extract_only(
    input_path: str,
    language: str = "auto",
    on_progress: Callable[[int, str], None] | None = None,
) -> list[dict]:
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

        prog(50, f"AI가 문장 추출 중... (전체 {len(segments)}개 구간 분석)")
        sentences = extract_sentences(segments)
        prog(100, f"{len(sentences)}개 문장 추출 완료")
        return sentences
