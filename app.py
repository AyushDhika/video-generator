import asyncio
import json
import os
import tempfile
import urllib.parse
from pathlib import Path

import edge_tts
import nest_asyncio
import numpy as np
import requests
import streamlit as st
from instagrapi import Client
from instagrapi.exceptions import ChallengeRequired, LoginRequired
from moviepy import AudioFileClip, VideoClip
from PIL import Image, ImageDraw, ImageFont

# Patch asyncio so edge-tts can run inside Streamlit's event loop
nest_asyncio.apply()

# --- Video Settings (9:16 Vertical Reels) ---
WIDTH, HEIGHT = 1080, 1920
FPS = 30
SESSION_FILE = Path("ig_session.json")
GRID_STEP = 90

# ---------------------------------------------------------------------------
# Fonts (cached across reruns)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "arialbd.ttf",
        "Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Free AI script expansion
# ---------------------------------------------------------------------------
def free_ai_expand_idea(idea: str) -> tuple[str, str]:
    prompt = (
        "Turn this idea into a punchy 30-second Instagram Reel voiceover script "
        "(strictly 65 to 75 words). Start with an attention-grabbing hook, "
        "use short rhythmic sentences, and return ONLY the spoken words "
        "(no titles, no stage directions, no emojis, no hashtags).\n\n"
        f"Idea: {idea}"
    )
    try:
        encoded = urllib.parse.quote(prompt)
        # Use the OpenAI-compatible endpoint; more stable than raw text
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
            raise ValueError("Script too short")
    except Exception:
        # Offline / rate-limited fallback
        script = (
            f"Most people overlook {idea}, and it costs them more than they realize. "
            "Once you understand how it actually works, everything changes. "
            "Start small, focus on consistency over intensity, and cut out the noise. "
            "Every big result comes down to the habits you repeat daily. "
            "Save this reminder and apply it today."
        )
    caption = (
        f"{idea.strip().capitalize()} — watch till the end! "
        "#reels #viral #ai #motivation"
    )
    return script, caption


# ---------------------------------------------------------------------------
# Neural TTS + word timings
# ---------------------------------------------------------------------------
async def _synthesize_tts(text: str, voice: str, audio_path: str) -> list[dict]:
    communicate = edge_tts.Communicate(text, voice)
    word_timings = []

    with open(audio_path, "wb") as audio_file:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_file.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start_sec = chunk["offset"] / 10_000_000
                dur_sec = chunk["duration"] / 10_000_000
                word_timings.append(
                    {
                        "text": chunk["text"],
                        "start": start_sec,
                        "end": start_sec + dur_sec,
                    }
                )
    return word_timings


def generate_tts_and_timings(text: str, voice: str, audio_path: str) -> list[dict]:
    # Running in a fresh loop is safe after nest_asyncio.apply()
    return asyncio.run(_synthesize_tts(text, voice, audio_path))


# ---------------------------------------------------------------------------
# Pre-computed static backgrounds (cached)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_static_backgrounds():
    backgrounds = {}

    # ---- Cyber Grid: 90×90 tile with one vertical + one horizontal line ----
    tile = np.full((GRID_STEP, GRID_STEP, 3), (10, 14, 24), dtype=np.uint8)
    tile[:, 0, :] = (22, 36, 56)
    tile[0, :, :] = (22, 36, 56)
    # tile across the full frame
    grid = np.tile(tile, (HEIGHT // GRID_STEP + 1, WIDTH // GRID_STEP + 1, 1))
    grid = grid[:HEIGHT, :WIDTH]
    backgrounds["Cyber Grid"] = grid

    # ---- Minimal Paper: static editorial border ----
    paper = Image.new("RGB", (WIDTH, HEIGHT), (246, 243, 236))
    draw = ImageDraw.Draw(paper)
    draw.rectangle(
        [48, 48, WIDTH - 48, HEIGHT - 48],
        outline=(30, 30, 30),
        width=4,
    )
    backgrounds["Minimal Paper"] = np.array(paper)

    # ---- Aurora Pulse: vertical gradient ----
    y_grad = np.linspace(0, 1, HEIGHT)[:, None, None]
    aurora = (
        np.array((18, 12, 42), dtype=np.float32) * (1 - y_grad)
        + np.array((58, 22, 78), dtype=np.float32) * y_grad
    )
    aurora = np.broadcast_to(aurora, (HEIGHT, WIDTH, 3)).astype(np.uint8)
    backgrounds["Aurora Pulse"] = aurora

    return backgrounds


# ---------------------------------------------------------------------------
# Pre-compute word layout per 3-word chunk (cached per render)
# ---------------------------------------------------------------------------
def precompute_chunks(
    chunks: list[list[dict]], font: ImageFont.FreeTypeFont
) -> list[dict]:
    layouts = []
    for chunk in chunks:
        words = []
        total_w = 0
        for w in chunk:
            text = w["text"].upper() + " "
            bbox = font.getbbox(text)
            width = bbox[2] - bbox[0]
            words.append(
                {
                    "text": text,
                    "width": width,
                    "start": w["start"],
                    "end": w["end"],
                }
            )
            total_w += width

        start_x = (WIDTH - total_w) // 2
        cursor = start_x
        for word in words:
            word["x"] = cursor
            cursor += word["width"]

        # approximate line height
        sample_bbox = font.getbbox(chunk[0]["text"].upper())
        line_height = sample_bbox[3] - sample_bbox[1]
        layouts.append(
            {
                "words": words,
                "start": chunk[0]["start"],
                "end": chunk[-1]["end"] + 0.15,
                "y": int(HEIGHT * 0.48),
                "height": line_height,
            }
        )
    return layouts


# ---------------------------------------------------------------------------
# Video renderer
# ---------------------------------------------------------------------------
def render_styled_video(
    text: str,
    word_timings: list[dict],
    audio_path: str,
    output_path: str,
    style_name: str,
) -> str:
    audio_clip = AudioFileClip(audio_path)
    duration = audio_clip.duration + 0.3

    if not word_timings:
        words = text.split()
        step = audio_clip.duration / max(len(words), 1)
        word_timings = [
            {"text": w, "start": i * step, "end": (i + 1) * step}
            for i, w in enumerate(words)
        ]

    chunks = [
        word_timings[i : i + 3] for i in range(0, len(word_timings), 3)
    ]
    main_font = get_font(84)
    tag_font = get_font(34)

    layouts = precompute_chunks(chunks, main_font)
    backgrounds = get_static_backgrounds()
    base_bg = backgrounds[style_name]

    def make_frame(t: float) -> np.ndarray:
        bg = base_bg.copy()

        # ---- Style-specific dynamic elements ----
        if style_name == "Cyber Grid":
            offset = int((t * GRID_STEP) % GRID_STEP)
            # roll the pre-tiled grid instead of redrawing lines
            bg = np.roll(bg, offset, axis=0)
            bg = np.roll(bg, offset, axis=1)
            img = Image.fromarray(bg)
            draw = ImageDraw.Draw(img)

            # audio-wave bars
            for i in range(18):
                bar_h = int(40 + 95 * abs(np.sin(t * 6 + i * 0.6)))
                bx = 120 + i * 48
                draw.rectangle(
                    [bx, HEIGHT - 320 - bar_h, bx + 26, HEIGHT - 320],
                    fill=(0, 245, 212),
                )
            accent = (0, 245, 212)
            base_text = (240, 248, 255)
            box_fill = None

        elif style_name == "Minimal Paper":
            img = Image.fromarray(bg)
            draw = ImageDraw.Draw(img)
            prog = min(max(t / duration, 0.0), 1.0)
            draw.rectangle(
                [48, 48, 48 + int((WIDTH - 96) * prog), 68],
                fill=(225, 55, 55),
            )
            accent = (225, 55, 55)
            base_text = (24, 24, 24)
            box_fill = None

        else:  # Aurora Pulse
            img = Image.fromarray(bg)
            draw = ImageDraw.Draw(img)

            cx1 = int(WIDTH * 0.5 + np.sin(t * 1.3) * 180)
            cy1 = int(HEIGHT * 0.34 + np.cos(t * 1.1) * 100)
            r1 = int(210 + np.sin(t * 2.2) * 30)
            draw.ellipse(
                [cx1 - r1, cy1 - r1, cx1 + r1, cy1 + r1],
                outline=(255, 200, 87),
                width=6,
            )

            cx2 = int(WIDTH * 0.5 - np.sin(t * 1.1) * 160)
            cy2 = int(HEIGHT * 0.68 + np.cos(t * 1.4) * 90)
            r2 = int(170 + np.cos(t * 2.0) * 25)
            draw.ellipse(
                [cx2 - r2, cy2 - r2, cx2 + r2, cy2 + r2],
                outline=(160, 120, 255),
                width=5,
            )
            accent = (255, 200, 87)
            base_text = (255, 255, 255)
            box_fill = (25, 18, 48)

        # ---- active caption chunk ----
        active = None
        for layout in layouts:
            if layout["start"] <= t <= layout["end"]:
                active = layout
                break

        if active:
            text_y = active["y"]
            total_w = sum(w["width"] for w in active["words"])

            if box_fill:
                draw.rounded_rectangle(
                    [
                        active["words"][0]["x"] - 32,
                        text_y - 24,
                        active["words"][-1]["x"]
                        + active["words"][-1]["width"]
                        + 32,
                        text_y + active["height"] + 32,
                    ],
                    radius=24,
                    fill=box_fill,
                    outline=accent,
                    width=3,
                )

            for w in active["words"]:
                is_active = w["start"] <= t <= w["end"] + 0.08
                color = accent if is_active else base_text

                if style_name != "Minimal Paper":
                    draw.text(
                        (w["x"] + 4, text_y + 4),
                        w["text"],
                        font=main_font,
                        fill=(0, 0, 0),
                    )
                draw.text(
                    (w["x"], text_y),
                    w["text"],
                    font=main_font,
                    fill=color,
                )

        draw.text(
            (WIDTH // 2 - 125, HEIGHT - 140),
            style_name.upper(),
            font=tag_font,
            fill=accent,
        )
        return np.array(img)

    clip = VideoClip(make_frame, duration=duration).with_audio(audio_clip)
    clip.write_videofile(
        output_path,
        fps=FPS,
        codec="libx264",
        audio_codec="aac",
        preset="ultrafast",
        threads=4,
        ffmpeg_params=["-movflags", "+faststart"],
        logger=None,
    )
    audio_clip.close()
    clip.close()
    return output_path


# ---------------------------------------------------------------------------
# Instagram upload (safer session + challenge handling)
# ---------------------------------------------------------------------------
def _load_ig_session() -> dict | None:
    # 1) Prefer a JSON string kept in the Streamlit session
    raw = st.session_state.get("ig_session_json")
    if raw:
        try:
            return json.loads(raw)
        except Exception:
            pass

    # 2) Fall back to a file (useful locally, ephemeral on Cloud)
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
        pass  # filesystem may be read-only/ephemeral


def upload_to_instagram(
    video_path: str,
    caption: str,
    username: str,
    password: str,
) -> str:
    cl = Client()

    cached = _load_ig_session()
    if cached:
        try:
            cl.load_settings(cached)
            cl.login(username, password)
        except Exception:
            cl = Client()  # fall back to a clean login

    try:
        cl.login(username, password)
    except ChallengeRequired as exc:
        raise RuntimeError(
            "Instagram requires a challenge (email/SMS code or in‑app approval). "
            "Open Instagram, complete the challenge, then try again."
        ) from exc
    except LoginRequired as exc:
        raise RuntimeError(
            "Instagram rejected the session. Please check your username/password."
        ) from exc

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
    "and renders 3 distinct styles."
)

# initialise session state
for key in ("generated_videos", "generated_script", "generated_caption"):
    if key not in st.session_state:
        st.session_state[key] = {} if key == "generated_videos" else ""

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
    submit_btn = st.form_submit_button(
        "✨ Expand Idea & Generate 3 Video Styles",
        use_container_width=True,
    )

if submit_btn:
    if not idea_input.strip():
        st.error("Enter a short idea first.")
    else:
        progress = st.progress(0, text="Expanding idea with Free AI...")

        script, caption = free_ai_expand_idea(idea_input.strip())
        st.session_state.generated_script = script
        st.session_state.generated_caption = caption
        progress.progress(15, text="Generating neural voiceover...")

        work_dir = Path(tempfile.mkdtemp())
        audio_path = str(work_dir / "voice.mp3")

        try:
            timings = generate_tts_and_timings(script, voice_choice, audio_path)
        except Exception as exc:
            progress.empty()
            st.error(f"Voice generation failed: {exc}")
            st.stop()

        styles = ["Cyber Grid", "Minimal Paper", "Aurora Pulse"]
        videos = {}
        for idx, style in enumerate(styles, start=1):
            pct = 15 + int(idx * 28)
            progress.progress(
                pct,
                text=f"Rendering style {idx}/3: {style}...",
            )
            out_mp4 = str(
                work_dir
                / f"reel_{style.lower().replace(' ', '_')}.mp4"
            )
            try:
                render_styled_video(
                    script,
                    timings,
                    audio_path,
                    out_mp4,
                    style,
                )
                videos[style] = out_mp4
            except Exception as exc:
                progress.empty()
                st.error(f"Rendering '{style}' failed: {exc}")
                st.stop()

        st.session_state.generated_videos = videos
        progress.progress(100, text="All 3 styles ready!")
        st.success("All 3 video styles are ready!")

# ---------------------------------------------------------------------------
# Preview + download + upload
# ---------------------------------------------------------------------------
if st.session_state.generated_videos:
    st.divider()
    st.subheader("📝 AI-Generated 30s Script")
    st.info(st.session_state.generated_script)

    st.subheader("🎥 Preview All 3 Styles")
    cols = st.columns(3)
    for col, (style_name, path) in zip(
        cols,
        st.session_state.generated_videos.items(),
    ):
        with col:
            st.markdown(f"**{style_name}**")
            st.video(path)
            with open(path, "rb") as f:
                st.download_button(
                    f"⬇️ Download {style_name}",
                    data=f,
                    file_name=f"{style_name.lower().replace(' ', '_')}.mp4",
                    mime="video/mp4",
                    key=f"dl_{style_name}",
                )

    st.divider()
    st.subheader("📤 Upload Chosen Style to Instagram Reels")
    chosen_style = st.selectbox(
        "Which style do you want to publish?",
        list(st.session_state.generated_videos.keys()),
    )

    ig_user = st.text_input(
        "Instagram Username",
        value=os.getenv("IG_USERNAME", ""),
    )
    ig_pass = st.text_input(
        "Instagram Password",
        type="password",
        value=os.getenv("IG_PASSWORD", ""),
    )
    final_caption = st.text_area(
        "Reel Caption",
        value=st.session_state.generated_caption,
        height=80,
    )

    if st.button(
        f"🚀 Upload '{chosen_style}' to Instagram Reels",
        type="primary",
    ):
        if not ig_user or not ig_pass:
            st.error("Please enter your Instagram username and password.")
        else:
            with st.spinner(
                f"Uploading {chosen_style} to Instagram Reels..."
            ):
                try:
                    code = upload_to_instagram(
                        st.session_state.generated_videos[chosen_style],
                        final_caption,
                        ig_user,
                        ig_pass,
                    )
                    st.success(
                        f"Published! https://www.instagram.com/reel/{code}/"
                    )
                except Exception as e:
                    st.error(f"Upload failed: {e}")
