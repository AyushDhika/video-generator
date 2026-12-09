"""
Free AI Idea → 3 Animated Reel Styles → Instagram
Rebuilt without MoviePy: uses imageio-ffmpeg + subprocess for fast, conflict-free rendering.
"""

import asyncio
import json
import os
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import edge_tts
import nest_asyncio
import numpy as np
import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from imageio_ffmpeg import get_ffmpeg_exe

try:
    from instagrapi import Client
    from instagrapi.exceptions import ChallengeRequired, LoginRequired
    INSTAGRAPI_OK = True
except ImportError:
    INSTAGRAPI_OK = False

# Patch asyncio so edge-tts runs safely inside Streamlit's loop
nest_asyncio.apply()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
WIDTH, HEIGHT, FPS = 1080, 1920, 30
SESSION_FILE = Path("ig_session.json")
MAIN_SIZE, TAG_SIZE = 84, 34
MAX_TEXT_WIDTH = WIDTH - 200

# ---------------------------------------------------------------------------
# Fonts
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def get_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "arialbd.ttf",
        "Arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Free AI script expansion (Pollinations OpenAI-compatible endpoint)
# ---------------------------------------------------------------------------
def free_ai_expand_idea(idea: str) -> tuple[str, str]:
    idea = idea.strip()
    prompt = (
        "Turn this idea into a punchy 30-second Instagram Reel voiceover script "
        "(strictly 65 to 75 words). Start with an attention-grabbing hook, "
        "use short rhythmic sentences, and return ONLY the spoken words "
        "(no titles, no stage directions, no emojis, no hashtags).\n\n"
        f"Idea: {idea}"
    )

    script = ""
    try:
        resp = requests.post(
            "https://text.pollinations.ai/openai",
            json={
                "model": "openai",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
            },
            timeout=25,
        )
        resp.raise_for_status()
        payload = resp.json()
        script = payload["choices"][0]["message"]["content"].strip().strip('"')
        if len(script.split()) < 40:
            script = ""
    except Exception:
        script = ""

    if not script:
        script = (
            f"Most people overlook {idea}, and it costs them more than they realize. "
            "Once you understand how it actually works, everything changes. "
            "Start small, focus on consistency over intensity, and cut out the noise. "
            "Every big result comes down to the habits you repeat daily. "
            "Save this reminder and apply it today."
        )

    caption = (
        f"{idea.capitalize()} — watch till the end! "
        "#reels #viral #ai #motivation"
    )
    return script, caption


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------
async def _synthesize_tts(text: str, voice: str, audio_path: str) -> list[dict]:
    communicate = edge_tts.Communicate(text, voice)
    timings = []
    with open(audio_path, "wb") as f:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start = chunk["offset"] / 10_000_000
                dur = chunk["duration"] / 10_000_000
                timings.append(
                    {"text": chunk["text"], "start": start, "end": start + dur}
                )
    return timings


def generate_tts_and_timings(text: str, voice: str, audio_path: str) -> list[dict]:
    return asyncio.run(_synthesize_tts(text, voice, audio_path))


def get_audio_duration(audio_path: str) -> float:
    try:
        from mutagen.mp3 import MP3
        return MP3(audio_path).info.length
    except Exception:
        pass
    try:
        ffmpeg = get_ffmpeg_exe()
        out = subprocess.run(
            [ffmpeg, "-i", audio_path, "-f", "null", "-"],
            capture_output=True, text=True, timeout=10,
        )
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", out.stderr)
        if m:
            h, mnt, s = m.groups()
            return int(h) * 3600 + int(mnt) * 60 + float(s)
    except Exception:
        pass
    return 30.0


# ---------------------------------------------------------------------------
# Static backgrounds (cached once per session)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def build_backgrounds():
    bgs = {}

    # Cyber Grid — tiled 90x90 grid
    step = 90
    tile = np.full((step, step, 3), (10, 14, 24), dtype=np.uint8)
    tile[:, 0, :] = (22, 36, 56)
    tile[0, :, :] = (22, 36, 56)
    grid = np.tile(tile, (HEIGHT // step + 2, WIDTH // step + 2, 1))
    bgs["Cyber Grid"] = np.ascontiguousarray(grid[:HEIGHT, :WIDTH])

    # Minimal Paper — static frame
    paper = Image.new("RGB", (WIDTH, HEIGHT), (246, 243, 236))
    d = ImageDraw.Draw(paper)
    d.rectangle([48, 48, WIDTH - 48, HEIGHT - 48], outline=(30, 30, 30), width=4)
    bgs["Minimal Paper"] = np.array(paper)

    # Aurora Pulse — vertical gradient
    y = np.linspace(0, 1, HEIGHT)[:, None, None]
    aurora = (
        np.array((18, 12, 42), dtype=np.float32) * (1 - y)
        + np.array((58, 22, 78), dtype=np.float32) * y
    )
    bgs["Aurora Pulse"] = np.broadcast_to(
        aurora, (HEIGHT, WIDTH, 3)
    ).astype(np.uint8).copy()

    return bgs


# ---------------------------------------------------------------------------
# Chunking + layout
# ---------------------------------------------------------------------------
def build_layouts(word_timings: list[dict], font) -> list[dict]:
    # Group words into chunks that fit on one line
    groups: list[list[dict]] = []
    current: list[dict] = []
    current_w = 0

    for w in word_timings:
        text = w["text"].upper() + " "
        bbox = font.getbbox(text)
        ww = bbox[2] - bbox[0]
        if current and (len(current) >= 3 or current_w + ww > MAX_TEXT_WIDTH):
            groups.append(current)
            current, current_w = [], 0
        current.append(w)
        current_w += ww
    if current:
        groups.append(current)

    # Compute x positions
    layouts = []
    sample_h = font.getbbox("Xg")[3] - font.getbbox("Xg")[1]
    for g in groups:
        words = []
        total_w = 0
        for w in g:
            text = w["text"].upper() + " "
            bbox = font.getbbox(text)
            width = bbox[2] - bbox[0]
            words.append(
                {"text": text, "width": width, "start": w["start"], "end": w["end"]}
            )
            total_w += width
        cursor = (WIDTH - total_w) // 2
        for w in words:
            w["x"] = cursor
            cursor += w["width"]
        layouts.append(
            {
                "words": words,
                "start": g[0]["start"],
                "end": g[-1]["end"] + 0.15,
                "y": int(HEIGHT * 0.48),
                "height": sample_h,
            }
        )
    return layouts


def _draw_caption(draw, layouts, t, style, accent, base, box_fill, font):
    active = next((l for l in layouts if l["start"] <= t <= l["end"]), None)
    if not active:
        return
    y = active["y"]
    if box_fill:
        first, last = active["words"][0], active["words"][-1]
        draw.rounded_rectangle(
            [
                first["x"] - 32,
                y - 24,
                last["x"] + last["width"] + 32,
                y + active["height"] + 32,
            ],
            radius=24,
            fill=box_fill,
            outline=accent,
            width=3,
        )
    for w in active["words"]:
        is_active = w["start"] <= t <= w["end"] + 0.08
        color = accent if is_active else base
        if style != "Minimal Paper":
            draw.text((w["x"] + 4, y + 4), w["text"], font=font, fill=(0, 0, 0))
        draw.text((w["x"], y), w["text"], font=font, fill=color)


def _center(draw, y, text, font, fill):
    bbox = draw.textbbox((0, 0), text, font=font)
    w = bbox[2] - bbox[0]
    draw.text(((WIDTH - w) // 2, y), text, font=font, fill=fill)


# ---------------------------------------------------------------------------
# Frame renderers
# ---------------------------------------------------------------------------
def _frame_cyber(t, duration, bg, layouts, fonts):
    offset = int((t * 90) % 90)
    rolled = np.roll(bg, (offset, offset), axis=(0, 1))
    img = Image.fromarray(rolled)
    draw = ImageDraw.Draw(img)

    for i in range(18):
        bar_h = int(40 + 95 * abs(np.sin(t * 6 + i * 0.6)))
        bx = 120 + i * 48
        draw.rectangle(
            [bx, HEIGHT - 320 - bar_h, bx + 26, HEIGHT - 320], fill=(0, 245, 212)
        )

    _draw_caption(
        draw, layouts, t, "Cyber Grid", (0, 245, 212), (240, 248, 255), None, fonts[0]
    )
    _center(draw, HEIGHT - 140, "CYBER GRID", fonts[1], (0, 245, 212))
    return np.array(img)


def _frame_paper(t, duration, bg, layouts, fonts):
    img = Image.fromarray(bg)
    draw = ImageDraw.Draw(img)
    prog = min(max(t / duration, 0.0), 1.0)
    draw.rectangle(
        [48, 48, 48 + int((WIDTH - 96) * prog), 68], fill=(225, 55, 55)
    )
    _draw_caption(
        draw, layouts, t, "Minimal Paper", (225, 55, 55), (24, 24, 24), None, fonts[0]
    )
    _center(draw, HEIGHT - 140, "MINIMAL PAPER", fonts[1], (225, 55, 55))
    return np.array(img)


def _frame_aurora(t, duration, bg, layouts, fonts):
    img = Image.fromarray(bg)
    draw = ImageDraw.Draw(img)

    cx1 = int(WIDTH * 0.5 + np.sin(t * 1.3) * 180)
    cy1 = int(HEIGHT * 0.34 + np.cos(t * 1.1) * 100)
    r1 = int(210 + np.sin(t * 2.2) * 30)
    draw.ellipse(
        [cx1 - r1, cy1 - r1, cx1 + r1, cy1 + r1], outline=(255, 200, 87), width=6
    )

    cx2 = int(WIDTH * 0.5 - np.sin(t * 1.1) * 160)
    cy2 = int(HEIGHT * 0.68 + np.cos(t * 1.4) * 90)
    r2 = int(170 + np.cos(t * 2.0) * 25)
    draw.ellipse(
        [cx2 - r2, cy2 - r2, cx2 + r2, cy2 + r2], outline=(160, 120, 255), width=5
    )

    _draw_caption(
        draw,
        layouts,
        t,
        "Aurora Pulse",
        (255, 200, 87),
        (255, 255, 255),
        (25, 18, 48),
        fonts[0],
    )
    _center(draw, HEIGHT - 140, "AURORA PULSE", fonts[1], (255, 200, 87))
    return np.array(img)


FRAME_FUNCS = {
    "Cyber Grid": _frame_cyber,
    "Minimal Paper": _frame_paper,
    "Aurora Pulse": _frame_aurora,
}

STYLE_NAMES = ["Cyber Grid", "Minimal Paper", "Aurora Pulse"]


# ---------------------------------------------------------------------------
# Video render — pipe raw RGB frames straight to ffmpeg
# ---------------------------------------------------------------------------
def render_styled_video(
    script: str,
    word_timings: list[dict],
    audio_path: str,
    output_path: str,
    style: str,
) -> str:
    duration = get_audio_duration(audio_path) + 0.25

    # If edge-tts gave no timings, fabricate them
    if not word_timings:
        words = script.split()
        step = duration / max(len(words), 1)
        word_timings = [
            {"text": w, "start": i * step, "end": (i + 1) * step}
            for i, w in enumerate(words)
        ]

    fonts = (get_font(MAIN_SIZE), get_font(TAG_SIZE))
    layouts = build_layouts(word_timings, fonts[0])
    bg = build_backgrounds()[style]
    frame_fn = FRAME_FUNCS[style]

    ffmpeg = get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
        "-i", "pipe:0",
        "-i", audio_path,
        "-c:v", "libx264", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest", "-movflags", "+faststart",
        output_path,
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    total_frames = int(duration * FPS)
    try:
        for i in range(total_frames):
            t = i / FPS
            frame = frame_fn(t, duration, bg, layouts, fonts)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        proc.wait(timeout=600)
        if proc.returncode != 0:
            err = proc.stderr.read().decode()[-2000:]
            raise RuntimeError(f"ffmpeg failed: {err}")
    except Exception:
        proc.kill()
        raise
    finally:
        try:
            proc.stderr.close()
        except Exception:
            pass

    return output_path


# ---------------------------------------------------------------------------
# Instagram upload
# ---------------------------------------------------------------------------
def _load_ig_session() -> dict | None:
    raw = st.session_state.get("ig_session_json")
    if raw:
        try:
            return json.loads(raw)
        except Exception:
            pass
    if SESSION_FILE.exists():
        try:
            return json.loads(SESSION_FILE.read_text())
        except Exception:
            return None
    return None


def _save_ig_session(settings: dict) -> None:
    st.session_state["ig_session_json"] = json.dumps(settings)
    try:
        SESSION_FILE.write_text(json.dumps(settings))
    except Exception:
        pass


def upload_to_instagram(video_path: str, caption: str, username: str, password: str) -> str:
    if not INSTAGRAPI_OK:
        raise RuntimeError(
            "instagrapi is not installed. Add it to requirements.txt and redeploy."
        )

    cl = Client()
    cached = _load_ig_session()
    if cached:
        try:
            cl.set_settings(cached)
        except Exception:
            pass

    try:
        cl.login(username, password)
    except ChallengeRequired as exc:
        raise RuntimeError(
            "Instagram requires a challenge. Open Instagram on your phone, "
            "approve the login attempt, then try again."
        ) from exc
    except LoginRequired as exc:
        raise RuntimeError("Instagram rejected the credentials.") from exc
    except Exception as exc:
        raise RuntimeError(f"Login failed: {exc}") from exc

    _save_ig_session(cl.get_settings())
    media = cl.clip_upload(path=Path(video_path), caption=caption)
    return media.code


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Free AI 3-Style Reel Studio",
    page_icon="🎬",
    layout="wide",
)
st.title("🎬 Free AI Idea → 3 Animated Reel Styles → Instagram")
st.caption(
    "Type a short idea. Free AI writes the 30s script, voices it, "
    "and renders 3 animated styles natively (no MoviePy)."
)

for key, default in [
    ("generated_videos", {}),
    ("generated_script", ""),
    ("generated_caption", ""),
]:
    st.session_state.setdefault(key, default)

with st.form("idea_form"):
    idea_input = st.text_input(
        "Your Short Idea or Topic",
        placeholder="e.g., Why waking up at 5 AM won't make you rich without deep focus",
    )
    voice_choice = st.selectbox(
        "Voiceover",
        [
            "en-US-ChristopherNeural",
            "en-US-AriaNeural",
            "en-IN-PrabhatNeural",
            "en-IN-NeerjaNeural",
            "en-GB-RyanNeural",
        ],
    )
    submit = st.form_submit_button(
        "✨ Expand Idea & Generate 3 Video Styles", use_container_width=True
    )

if submit:
    if not idea_input.strip():
        st.error("Enter a short idea first.")
    else:
        progress = st.progress(0, text="Expanding idea with Free AI...")
        script, caption = free_ai_expand_idea(idea_input)
        st.session_state.generated_script = script
        st.session_state.generated_caption = caption
        progress.progress(15, text="Generating neural voiceover...")

        work = Path(tempfile.mkdtemp())
        audio_path = str(work / "voice.mp3")

        try:
            timings = generate_tts_and_timings(script, voice_choice, audio_path)
        except Exception as exc:
            progress.empty()
            st.error(f"Voice generation failed: {exc}")
            st.stop()

        videos = {}
        for idx, style in enumerate(STYLE_NAMES, start=1):
            progress.progress(
                15 + int(idx * 28), text=f"Rendering {idx}/3: {style}..."
            )
            out = str(work / f"reel_{style.lower().replace(' ', '_')}.mp4")
            try:
                render_styled_video(script, timings, audio_path, out, style)
                videos[style] = out
            except Exception as exc:
                progress.empty()
                st.error(f"Render failed for '{style}': {exc}")
                st.stop()

        st.session_state.generated_videos = videos
        progress.progress(100, text="All 3 styles ready!")
        st.success("Done! Preview and download below.")


# ---------------------------------------------------------------------------
# Preview + download + upload
# ---------------------------------------------------------------------------
if st.session_state.generated_videos:
    st.divider()
    st.subheader("📝 AI-Generated 30s Script")
    st.info(st.session_state.generated_script)

    st.subheader("🎥 Preview All 3 Styles")
    cols = st.columns(3)
    for col, (name, path) in zip(cols, st.session_state.generated_videos.items()):
        with col:
            st.markdown(f"**{name}**")
            st.video(path)
            with open(path, "rb") as f:
                st.download_button(
                    f"⬇️ Download {name}",
                    data=f,
                    file_name=f"{name.lower().replace(' ', '_')}.mp4",
                    mime="video/mp4",
                    key=f"dl_{name}",
                )

    st.divider()
    st.subheader("📤 Upload to Instagram Reels")

    if not INSTAGRAPI_OK:
        st.warning(
            "Instagram upload is unavailable — add `instagrapi` to "
            "requirements.txt and redeploy."
        )
    else:
        chosen = st.selectbox(
            "Which style do you want to publish?",
            list(st.session_state.generated_videos.keys()),
        )
        ig_user = st.text_input("Instagram Username", value=os.getenv("IG_USERNAME", ""))
        ig_pass = st.text_input(
            "Instagram Password", type="password", value=os.getenv("IG_PASSWORD", "")
        )
        final_caption = st.text_area(
            "Reel Caption", value=st.session_state.generated_caption, height=80
        )

        if st.button(f"🚀 Upload '{chosen}' to Instagram Reels", type="primary"):
            if not ig_user or not ig_pass:
                st.error("Enter your Instagram username and password.")
            else:
                with st.spinner(f"Uploading {chosen}..."):
                    try:
                        code = upload_to_instagram(
                            st.session_state.generated_videos[chosen],
                            final_caption,
                            ig_user,
                            ig_pass,
                        )
                        st.success(
                            f"Published! https://www.instagram.com/reel/{code}/"
                        )
                    except Exception as e:
                        st.error(f"Upload failed: {e}")
