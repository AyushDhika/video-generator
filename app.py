import asyncio
import os
import tempfile
import urllib.parse
from pathlib import Path

import edge_tts
import numpy as np
import requests
import streamlit as st
from instagrapi import Client
from moviepy import AudioFileClip, VideoClip
from PIL import Image, ImageDraw, ImageFont

# --- Video Settings (9:16 Vertical Reels) ---
WIDTH, HEIGHT = 1080, 1920
FPS = 30
SESSION_FILE = Path("ig_session.json")


def get_font(size: int):
    font_candidates = [
        "arialbd.ttf",
        "Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in font_candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def free_ai_expand_idea(idea: str) -> tuple[str, str]:
    """
    Uses Pollinations.ai free text API (no API key needed) to expand
    a short idea into a 30-second (~70-word) Reel script + Instagram caption.
    """
    prompt = (
        "Turn this idea into a punchy 30-second Instagram Reel voiceover script "
        "(strictly 65 to 75 words). Start with an attention-grabbing hook, "
        "use short rhythmic sentences, and return ONLY the spoken words "
        "(no titles, no stage directions, no emojis, no hashtags).\n\n"
        f"Idea: {idea}"
    )
    try:
        encoded = urllib.parse.quote(prompt)
        resp = requests.get(f"https://text.pollinations.ai/{encoded}", timeout=20)
        resp.raise_for_status()
        script = resp.text.strip().strip('"')
        caption = f"{idea.strip().capitalize()} — watch till the end! #reels #viral #ai #motivation"
        return script, caption
    except Exception:
        # Clean offline fallback if free API is temporarily rate-limited
        fallback_script = (
            f"Most people overlook {idea}, and it costs them more than they realize. "
            "Once you understand how it actually works, everything changes. "
            "Start small, focus on consistency over intensity, and cut out the noise. "
            "Every big result comes down to the habits you repeat daily. "
            "Save this reminder and apply it today."
        )
        caption = f"{idea.strip().capitalize()} #reels #dailyhabits #growth"
        return fallback_script, caption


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
    return asyncio.run(_synthesize_tts(text, voice, audio_path))


def render_styled_video(
    text: str,
    word_timings: list[dict],
    audio_path: str,
    output_path: str,
    style_name: str,
) -> str:
    """
    Renders one of 3 distinct animated visual styles:
    1. 'Cyber Grid'     -> Dark neon tech grid + glowing equalizer bars + cyan highlight
    2. 'Minimal Paper'  -> Clean warm editorial card + bold black/red typography
    3. 'Aurora Pulse'   -> Deep gradient + floating glowing orbs + gold karaoke box
    """
    audio_clip = AudioFileClip(audio_path)
    duration = audio_clip.duration + 0.3

    if not word_timings:
        words = text.split()
        step = audio_clip.duration / max(len(words), 1)
        word_timings = [
            {"text": w, "start": i * step, "end": (i + 1) * step}
            for i, w in enumerate(words)
        ]

    chunks = [word_timings[i : i + 3] for i in range(0, len(word_timings), 3)]
    main_font = get_font(84)
    tag_font = get_font(34)

    # Precompute static gradient for Aurora Pulse
    y_grad = np.linspace(0, 1, HEIGHT)[:, None, None]
    aurora_bg = (
        np.array((18, 12, 42), dtype=np.float32) * (1 - y_grad)
        + np.array((58, 22, 78), dtype=np.float32) * y_grad
    )
    aurora_bg = np.broadcast_to(aurora_bg, (HEIGHT, WIDTH, 3)).astype(np.uint8)

    def make_frame(t: float) -> np.ndarray:
        if style_name == "Cyber Grid":
            img = Image.new("RGB", (WIDTH, HEIGHT), (10, 14, 24))
            draw = ImageDraw.Draw(img)

            # Moving perspective grid lines
            offset = int((t * 90) % 90)
            for x in range(0, WIDTH, 90):
                draw.line([(x, 0), (x, HEIGHT)], fill=(22, 36, 56), width=2)
            for y in range(offset, HEIGHT, 90):
                draw.line([(0, y), (WIDTH, y)], fill=(22, 36, 56), width=2)

            # Animated audio-wave bars at bottom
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
            img = Image.new("RGB", (WIDTH, HEIGHT), (246, 243, 236))
            draw = ImageDraw.Draw(img)

            # Editorial framing border & subtle animated top accent bar
            draw.rectangle([48, 48, WIDTH - 48, HEIGHT - 48], outline=(30, 30, 30), width=4)
            prog = min(max(t / duration, 0.0), 1.0)
            draw.rectangle([48, 48, 48 + int((WIDTH - 96) * prog), 68], fill=(225, 55, 55))

            accent = (225, 55, 55)
            base_text = (24, 24, 24)
            box_fill = None

        else:  # "Aurora Pulse"
            img = Image.fromarray(aurora_bg.copy())
            draw = ImageDraw.Draw(img)

            # Floating dual rings
            cx1 = int(WIDTH * 0.5 + np.sin(t * 1.3) * 180)
            cy1 = int(HEIGHT * 0.34 + np.cos(t * 1.1) * 100)
            r1 = int(210 + np.sin(t * 2.2) * 30)
            draw.ellipse([cx1 - r1, cy1 - r1, cx1 + r1, cy1 + r1], outline=(255, 200, 87), width=6)

            cx2 = int(WIDTH * 0.5 - np.sin(t * 1.1) * 160)
            cy2 = int(HEIGHT * 0.68 + np.cos(t * 1.4) * 90)
            r2 = int(170 + np.cos(t * 2.0) * 25)
            draw.ellipse([cx2 - r2, cy2 - r2, cx2 + r2, cy2 + r2], outline=(160, 120, 255), width=5)

            accent = (255, 200, 87)
            base_text = (255, 255, 255)
            box_fill = (25, 18, 48)

        # Render active 3-word caption chunk
        active_chunk = None
        for ch in chunks:
            if ch[0]["start"] <= t <= ch[-1]["end"] + 0.15:
                active_chunk = ch
                break

        if active_chunk:
            full_line = " ".join(w["text"].upper() for w in active_chunk)
            bbox = draw.textbbox((0, 0), full_line, font=main_font)
            total_w = bbox[2] - bbox[0]
            total_h = bbox[3] - bbox[1]
            cursor_x = (WIDTH - total_w) // 2
            text_y = int(HEIGHT * 0.48)

            if box_fill:
                draw.rounded_rectangle(
                    [cursor_x - 32, text_y - 24, cursor_x + total_w + 32, text_y + total_h + 32],
                    radius=24,
                    fill=box_fill,
                    outline=accent,
                    width=3,
                )

            for w in active_chunk:
                word_str = w["text"].upper() + " "
                is_active = w["start"] <= t <= w["end"] + 0.08
                color = accent if is_active else base_text

                if style_name != "Minimal Paper":
                    draw.text((cursor_x + 4, text_y + 4), word_str, font=main_font, fill=(0, 0, 0))
                draw.text((cursor_x, text_y), word_str, font=main_font, fill=color)

                w_box = draw.textbbox((0, 0), word_str, font=main_font)
                cursor_x += w_box[2] - w_box[0]

        draw.text((WIDTH // 2 - 125, HEIGHT - 140), style_name.upper(), font=tag_font, fill=accent)
        return np.array(img)

    clip = VideoClip(make_frame, duration=duration).with_audio(audio_clip)
    clip.write_videofile(
        output_path,
        fps=FPS,
        codec="libx264",
        audio_codec="aac",
        preset="ultrafast",
        logger=None,
    )
    audio_clip.close()
    clip.close()
    return output_path


def upload_to_instagram(video_path: str, caption: str, username: str, password: str) -> str:
    cl = Client()
    if SESSION_FILE.exists():
        cl.load_settings(SESSION_FILE)

    cl.login(username, password)
    cl.dump_settings(SESSION_FILE)

    media = cl.clip_upload(path=Path(video_path), caption=caption)
    return media.code


# --- Streamlit UI ---
st.set_page_config(page_title="Free AI 3-Style Reel Studio", page_icon="🎬", layout="wide")
st.title("🎬 Free AI Idea → 3 Animated Reel Styles → Instagram")
st.caption("Type a short idea. Free AI writes the 30s script, voices it, and renders 3 distinct styles.")

if "generated_videos" not in st.session_state:
    st.session_state.generated_videos = {}
if "generated_script" not in st.session_state:
    st.session_state.generated_script = ""
if "generated_caption" not in st.session_state:
    st.session_state.generated_caption = ""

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
    submit_btn = st.form_submit_button("✨ Expand Idea & Generate 3 Video Styles", use_container_width=True)

if submit_btn:
    if not idea_input.strip():
        st.error("Enter a short idea first.")
    else:
        with st.spinner("1/3 Expanding your idea into a 30s script with Free AI..."):
            script, caption = free_ai_expand_idea(idea_input.strip())
            st.session_state.generated_script = script
            st.session_state.generated_caption = caption

        work_dir = Path(tempfile.mkdtemp())
        audio_path = str(work_dir / "voice.mp3")

        with st.spinner("2/3 Generating neural voiceover & word timings..."):
            timings = generate_tts_and_timings(script, voice_choice, audio_path)

        styles = ["Cyber Grid", "Minimal Paper", "Aurora Pulse"]
        videos = {}
        for idx, style in enumerate(styles, start=1):
            with st.spinner(f"3/3 Rendering Style {idx}/3: {style}..."):
                out_mp4 = str(work_dir / f"reel_{style.lower().replace(' ', '_')}.mp4")
                render_styled_video(script, timings, audio_path, out_mp4, style)
                videos[style] = out_mp4

        st.session_state.generated_videos = videos
        st.success("All 3 video styles are ready!")

# --- Display Script, 3 Previews & Upload Selector ---
if st.session_state.generated_videos:
    st.divider()
    st.subheader("📝 AI-Generated 30s Script")
    st.info(st.session_state.generated_script)

    st.subheader("🎥 Preview All 3 Styles")
    cols = st.columns(3)
    for col, (style_name, path) in zip(cols, st.session_state.generated_videos.items()):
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
    ig_user = st.text_input("Instagram Username", value=os.getenv("IG_USERNAME", ""))
    ig_pass = st.text_input("Instagram Password", type="password", value=os.getenv("IG_PASSWORD", ""))
    final_caption = st.text_area("Reel Caption", value=st.session_state.generated_caption, height=80)

    if st.button(f"🚀 Upload '{chosen_style}' to Instagram Reels", type="primary"):
        if not ig_user or not ig_pass:
            st.error("Please enter your Instagram username and password.")
        else:
            with st.spinner(f"Uploading {chosen_style} to Instagram Reels..."):
                try:
                    code = upload_to_instagram(
                        st.session_state.generated_videos[chosen_style],
                        final_caption,
                        ig_user,
                        ig_pass,
                    )
                    st.success(f"Published! https://www.instagram.com/reel/{code}/")
                except Exception as e:
                    st.error(f"Upload failed: {e}")
