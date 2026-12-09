"""
Quant Reel Studio — animated financial charts + AI script + TTS + Instagram.
Renders 9:16 vertical reels with real data visualisations.
"""

import asyncio, json, math, os, random, re, subprocess, tempfile
from functools import lru_cache
from pathlib import Path

import edge_tts, nest_asyncio, numpy as np, requests, streamlit as st
from PIL import Image, ImageDraw, ImageFont
from imageio_ffmpeg import get_ffmpeg_exe

try:
    from instagrapi import Client
    from instagrapi.exceptions import ChallengeRequired, LoginRequired
    IG_OK = True
except ImportError:
    IG_OK = False

nest_asyncio.apply()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
W, H, FPS = 1080, 1920, 30
SESSION_FILE = Path("ig_session.json")

# Layout bands (y-coordinates)
TOP_Y, TOP_H = 0, 140
TICK_Y, TICK_H = TOP_Y + TOP_H, 60
CHART_Y, CHART_H = 340, 820          # main chart area
CAP_Y = 1300
TAG_Y = 1750
CHART_X, CHART_W = 90, W - 180

# Palette
GREEN   = (0, 245, 180)
RED     = (239, 71, 111)
GOLD    = (255, 209, 102)
PURPLE  = (160, 120, 255)
BLUE    = (86, 204, 242)
WHITE   = (240, 248, 255)
DIM     = (110, 130, 160)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def hex_rgb(h, default=GREEN):
    h = (h or "").lstrip("#")
    try:
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    except Exception:
        return default


def ease_out(p):
    return 1 - (1 - max(0.0, min(1.0, p))) ** 3


@lru_cache(maxsize=None)
def get_font(size: int, bold=True):
    cands = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "arialbd.ttf",
    ]
    for p in cands:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Chart classes — each draws itself given a 0..1 progress value
# ---------------------------------------------------------------------------
class Chart:
    def __init__(self, spec: dict, rect):
        self.spec = spec or {}
        self.x, self.y, self.w, self.h = rect
        self.title = (self.spec.get("title") or "").strip()
        self.color = hex_rgb(self.spec.get("color") or "#00F5B4", GREEN)

    def draw(self, d: ImageDraw.ImageDraw, p: float, fonts): ...

    def _title(self, d, fonts):
        if self.title:
            d.text((self.x, self.y - 55), self.title.upper(),
                   font=fonts["title"], fill=self.color)

    def _axes(self, d):
        d.line([(self.x, self.y + self.h), (self.x + self.w, self.y + self.h)],
               fill=DIM, width=2)
        d.line([(self.x, self.y), (self.x, self.y + self.h)], fill=DIM, width=2)


class CounterChart(Chart):
    def __init__(self, spec, rect):
        super().__init__(spec, rect)
        self.frm = float(self.spec.get("from", 0))
        self.to = float(self.spec.get("to", 100))
        self.prefix = self.spec.get("prefix", "")
        self.suffix = self.spec.get("suffix", "")
        self.label = self.spec.get("label", "")

    def draw(self, d, p, fonts):
        cur = self.frm + (self.to - self.frm) * ease_out(p)
        txt = f"{self.prefix}{cur:,.0f}{self.suffix}"
        f = get_font(190)
        bbox = d.textbbox((0, 0), txt, font=f)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        cx = self.x + (self.w - tw) // 2
        cy = self.y + (self.h - th) // 2
        # glow
        for g in range(6, 0, -1):
            d.text((cx, cy), txt, font=f, fill=tuple(max(0, c // (g + 1)) for c in self.color))
        d.text((cx, cy), txt, font=f, fill=self.color)
        if self.label:
            lf = get_font(44)
            lb = d.textbbox((0, 0), self.label, font=lf)
            lw = lb[2] - lb[0]
            d.text((self.x + (self.w - lw) // 2, cy + th + 30),
                   self.label, font=lf, fill=WHITE)


class LineChart(Chart):
    def __init__(self, spec, rect):
        super().__init__(spec, rect)
        self.data = [float(v) for v in (self.spec.get("data") or [1, 2, 3])]
        self.labels = self.spec.get("labels") or []
        self.fill_area = bool(self.spec.get("fill", True))

    def prepare(self):
        mn, mx = min(self.data), max(self.data)
        span = (mx - mn) or 1
        pad = self.h * 0.1
        n = max(len(self.data) - 1, 1)
        self.pts = []
        for i, v in enumerate(self.data):
            px = self.x + int(i / n * self.w)
            py = self.y + self.h - pad - int((v - mn) / span * (self.h - 2 * pad))
            self.pts.append((px, py))

    def draw(self, d, p, fonts):
        self._title(d, fonts)
        # grid
        for i in range(1, 4):
            gy = self.y + int(i * self.h / 4)
            d.line([(self.x, gy), (self.x + self.w, gy)], fill=(35, 45, 65), width=1)
        self._axes(d)

        n = max(2, int(round(len(self.pts) * ease_out(p))))
        n = min(n, len(self.pts))
        pts = self.pts[:n]

        if self.fill_area and len(pts) >= 2:
            poly = pts + [(pts[-1][0], self.y + self.h),
                          (pts[0][0], self.y + self.h)]
            d.polygon(poly, fill=tuple(c // 6 for c in self.color))

        if len(pts) >= 2:
            d.line(pts, fill=self.color, width=8, joint="curve")

        # current-value bubble
        if pts:
            lx, ly = pts[-1]
            d.ellipse([lx - 14, ly - 14, lx + 14, ly + 14], fill=self.color)
            val = self.data[n - 1]
            d.text((lx + 20, ly - 45), f"{val:,.1f}", font=fonts["label"], fill=self.color)


class BarChart(Chart):
    def __init__(self, spec, rect):
        super().__init__(spec, rect)
        self.data = [float(v) for v in (self.spec.get("data") or [10, 20, 15, 30])]
        self.labels = self.spec.get("labels") or [str(i + 1) for i in range(len(self.data))]

    def draw(self, d, p, fonts):
        self._title(d, fonts)
        self._axes(d)
        n = len(self.data)
        mn = min(0, min(self.data))
        mx = max(self.data) or 1
        span = (mx - mn) or 1
        slot = self.w / n
        bw = slot * 0.62
        zero_y = self.y + int(self.h * (mx / span))

        for i, v in enumerate(self.data):
            delay = i / n * 0.6
            local = max(0.0, min(1.0, (p - delay) / 0.4))
            local = ease_out(local)
            if local <= 0:
                continue
            bx = self.x + int(i * slot + (slot - bw) / 2)
            bh = int((v / span) * self.h * local)
            if v >= 0:
                color = self.color
                d.rectangle([bx, zero_y - bh, bx + int(bw), zero_y], fill=color)
                vy = zero_y - bh - 40
            else:
                color = RED
                bh = abs(bh)
                d.rectangle([bx, zero_y, bx + int(bw), zero_y + bh], fill=color)
                vy = zero_y + bh + 8
            label = self.labels[i] if i < len(self.labels) else ""
            lb = d.textbbox((0, 0), label, font=fonts["label"])
            lw = lb[2] - lb[0]
            d.text((bx + (bw - lw) // 2, self.y + self.h + 20),
                   label, font=fonts["label"], fill=DIM)
            vt = f"{v:+.1f}" if abs(v) < 100 else f"{v:,.0f}"
            vb = d.textbbox((0, 0), vt, font=fonts["label"])
            vw = vb[2] - vb[0]
            d.text((bx + (bw - vw) // 2, vy), vt, font=fonts["label"], fill=WHITE)


class CandlestickChart(Chart):
    def __init__(self, spec, rect):
        super().__init__(spec, rect)
        raw = self.spec.get("data") or []
        # Accept either [[o,h,l,c], ...] or [{o,h,l,c}, ...]
        self.candles = []
        for c in raw:
            if isinstance(c, dict):
                self.candles.append((float(c["o"]), float(c["h"]),
                                     float(c["l"]), float(c["c"])))
            elif len(c) == 4:
                self.candles.append(tuple(float(v) for v in c))

    def draw(self, d, p, fonts):
        self._title(d, fonts)
        self._axes(d)
        if not self.candles:
            return
        highs = [c[1] for c in self.candles]
        lows = [c[2] for c in self.candles]
        top, bot = max(highs), min(lows)
        span = (top - bot) or 1
        n = len(self.candles)
        slot = self.w / n
        cw = slot * 0.6

        def yv(v):
            return self.y + int((top - v) / span * self.h)

        for i, (o, hi, lo, c) in enumerate(self.candles):
            local = max(0.0, min(1.0, (p - i / n * 0.7) / 0.3))
            if local <= 0:
                break
            cx = self.x + int(i * slot + slot / 2)
            up = c >= o
            col = GREEN if up else RED
            # wick
            wy1, wy2 = yv(hi), yv(lo)
            d.line([(cx, wy1), (cx, wy2)], fill=col, width=3)
            # body
            bo, bc = yv(o), yv(c)
            top_body = min(bo, bc)
            body_h = max(4, int(abs(bc - bo) * local))
            d.rectangle([cx - int(cw / 2), top_body, cx + int(cw / 2), top_body + body_h],
                        fill=col)


class DonutChart(Chart):
    def __init__(self, spec, rect):
        super().__init__(spec, rect)
        raw = self.spec.get("data") or []
        self.items = []
        for it in raw:
            if isinstance(it, dict):
                self.items.append((it.get("label", ""), float(it.get("value", 0))))
        self.total = sum(v for _, v in self.items) or 1

    def draw(self, d, p, fonts):
        self._title(d, fonts)
        cx = self.x + self.w // 2
        cy = self.y + self.h // 2
        r = min(self.w, self.h) // 2 - 60
        # draw ring segments
        colors = [GREEN, GOLD, PURPLE, BLUE, RED, (200, 200, 255)]
        start = -90
        for idx, (label, v) in enumerate(self.items):
            sweep = (v / self.total) * 360 * ease_out(p)
            if sweep <= 0:
                continue
            end = start + sweep
            col = colors[idx % len(colors)]
            d.arc([cx - r, cy - r, cx + r, cy + r],
                  start=start, end=end, fill=col, width=60)
            start = end
        # center label
        if self.items:
            biggest = max(self.items, key=lambda kv: kv[1])
            pct = biggest[1] / self.total * 100
            f1 = get_font(96); f2 = get_font(38)
            t = f"{pct:.0f}%"
            b = d.textbbox((0, 0), t, font=f1)
            d.text((cx - (b[2] - b[0]) // 2, cy - 55), t, font=f1, fill=WHITE)
            b2 = d.textbbox((0, 0), biggest[0], font=f2)
            d.text((cx - (b2[2] - b2[0]) // 2, cy + 45),
                   biggest[0], font=f2, fill=DIM)


class HistogramChart(Chart):
    def __init__(self, spec, rect):
        super().__init__(spec, rect)
        self.mean = float(self.spec.get("mean", 0))
        self.std = float(self.spec.get("std", 1)) or 1
        self.bins = int(self.spec.get("bins", 20))
        rng = random.Random(42)
        self.samples = [rng.gauss(self.mean, self.std) for _ in range(400)]
        lo, hi = min(self.samples), max(self.samples)
        span = (hi - lo) or 1
        self.hist = [0] * self.bins
        for s in self.samples:
            b = min(int((s - lo) / span * self.bins), self.bins - 1)
            self.hist[b] += 1
        self.max_count = max(self.hist) or 1

    def draw(self, d, p, fonts):
        self._title(d, fonts)
        self._axes(d)
        slot = self.w / self.bins
        bw = slot * 0.9
        for i, c in enumerate(self.hist):
            local = max(0.0, min(1.0, (p - i / self.bins * 0.7) / 0.3))
            if local <= 0:
                continue
            bh = int(c / self.max_count * self.h * 0.95 * ease_out(local))
            bx = self.x + int(i * slot + (slot - bw) / 2)
            d.rectangle([bx, self.y + self.h - bh, bx + int(bw), self.y + self.h],
                        fill=self.color)


class MonteCarloChart(Chart):
    def __init__(self, spec, rect):
        super().__init__(spec, rect)
        self.start = float(self.spec.get("start", 10000))
        self.years = int(self.spec.get("years", 10))
        self.n_paths = min(int(self.spec.get("paths", 15)), 30)
        rng = np.random.default_rng(7)
        mu, sigma = 0.10, 0.20
        dt = 1.0
        steps = self.years * 4
        paths = np.zeros((self.n_paths, steps + 1))
        paths[:, 0] = self.start
        for i in range(1, steps + 1):
            shock = rng.normal((mu - 0.5 * sigma ** 2) * dt / 4,
                               sigma * math.sqrt(dt / 4), self.n_paths)
            paths[:, i] = paths[:, i - 1] * np.exp(shock)
        self.paths = paths
        self.median_path = np.median(paths, axis=0)
        self.mn = float(paths.min())
        self.mx = float(paths.max())

    def draw(self, d, p, fonts):
        self._title(d, fonts)
        self._axes(d)
        span = (self.mx - self.mn) or 1
        steps = self.paths.shape[1]
        n_show = max(2, int(steps * ease_out(p)))

        def px(i):
            return self.x + int(i / (steps - 1) * self.w)

        def py(v):
            return self.y + self.h - int((v - self.mn) / span * self.h)

        # background paths (dim)
        for row in self.paths:
            pts = [(px(i), py(row[i])) for i in range(n_show)]
            if len(pts) >= 2:
                d.line(pts, fill=(35, 70, 90), width=3)
        # median path
        med_pts = [(px(i), py(self.median_path[i])) for i in range(n_show)]
        if len(med_pts) >= 2:
            d.line(med_pts, fill=self.color, width=8)
        # terminal value
        if med_pts:
            lx, ly = med_pts[-1]
            d.ellipse([lx - 12, ly - 12, lx + 12, ly + 12], fill=self.color)
            d.text((lx + 18, ly - 40), f"${self.median_path[n_show - 1]:,.0f}",
                   font=fonts["label"], fill=self.color)


CHART_TYPES = {
    "counter": CounterChart,
    "line": LineChart,
    "bars": BarChart,
    "candles": CandlestickChart,
    "donut": DonutChart,
    "histogram": HistogramChart,
    "monte_carlo": MonteCarloChart,
}


# ---------------------------------------------------------------------------
# AI script → scenes with charts
# ---------------------------------------------------------------------------
SCHEMA_PROMPT = """You generate a 30-second quant/finance education Reel.
Return ONLY valid JSON, no markdown, no prose.

Schema:
{"scenes": [
  {"narration": "one punchy sentence, 10-16 words",
   "chart": { "type": "counter|line|bars|candles|donut|histogram|monte_carlo", ... }}
]}

Chart fields per type:
- counter:     {"type":"counter","from":100,"to":10000,"prefix":"$","suffix":"","label":"Compounded from $100","title":""}
- line:        {"type":"line","title":"Portfolio Growth","data":[100,130,170,230,310],"labels":["Y1","Y2","Y3","Y4","Y5"]}
- bars:        {"type":"bars","title":"Annual Returns %","data":[12,-8,22,15,-5,30],"labels":["19","20","21","22","23","24"]}
- candles:     {"type":"candles","title":"S&P 500","data":[[o,h,l,c],[o,h,l,c],[o,h,l,c],[o,h,l,c],[o,h,l,c],[o,h,l,c],[o,h,l,c],[o,h,l,c]]}
- donut:       {"type":"donut","title":"Portfolio Split","data":[{"label":"Stocks","value":60},{"label":"Bonds","value":30},{"label":"Cash","value":10}]}
- histogram:   {"type":"histogram","title":"Daily Returns Distribution","mean":0.05,"std":1.2,"bins":18}
- monte_carlo: {"type":"monte_carlo","title":"10-Year Projection","start":10000,"years":10,"paths":15}

Rules:
- Produce exactly 4 scenes.
- First scene should hook (use counter or candles).
- Mix chart types; do not repeat the same type twice.
- All numbers must be realistic for finance (prices, returns %, allocations).
- Narration flows as one continuous 30-second script.
"""


def _extract_json(raw: str):
    raw = (raw or "").strip()
    if raw.startswith("```"):
        parts = raw.split("\n")
        if parts[0].startswith("```"): parts = parts[1:]
        if parts and parts[-1].startswith("```"): parts = parts[:-1]
        raw = "\n".join(parts)
    i, j = raw.find("{"), raw.rfind("}")
    if i >= 0 and j > i:
        try:
            return json.loads(raw[i:j + 1])
        except Exception:
            return None
    return None


def _fallback_scenes(idea: str) -> list:
    low = idea.lower()
    rng = random.Random(hash(idea) & 0xFFFFFFFF)
    scenes = []
    if "compound" in low or "interest" in low or "growth" in low:
        scenes = [
            {"narration": f"Most people completely misunderstand how {idea} actually works.",
             "chart": {"type": "counter", "from": 100, "to": 10000, "prefix": "$",
                       "label": "10 Years at 8%", "title": ""}},
            {"narration": "A single deposit, left alone, becomes a compounding monster.",
             "chart": {"type": "line", "title": "Compounding Curve",
                       "data": [100, 147, 216, 317, 466, 685, 1006, 1478],
                       "labels": ["0", "3", "6", "9", "12", "15", "18", "20"]}},
            {"narration": "But the real risk isn't the market. It's you quitting early.",
             "chart": {"type": "bars", "title": "Investor Returns vs Market",
                       "data": [10.5, 3.2], "labels": ["Market", "You"]}},
            {"narration": "Stay invested. Boring beats brilliant almost every time.",
             "chart": {"type": "monte_carlo", "title": "10-Year Projection",
                       "start": 10000, "years": 10, "paths": 15}},
        ]
    elif "risk" in low or "volatil" in low or "drawdown" in low:
        scenes = [
            {"narration": f"What they never tell you about {idea}.",
             "chart": {"type": "candles", "title": "Daily Price",
                       "data": [[100, 108, 97, 105], [105, 112, 103, 109],
                                [109, 115, 106, 108], [108, 110, 100, 102],
                                [102, 108, 101, 107], [107, 118, 106, 116],
                                [116, 120, 111, 113]]}},
            {"narration": "Volatility isn't the enemy. It's the entry ticket.",
             "chart": {"type": "histogram", "title": "Daily Returns",
                       "mean": 0.04, "std": 1.3, "bins": 18}},
            {"narration": "Every crash has been followed by a recovery. Every single time.",
             "chart": {"type": "line", "title": "S&P 500 Drawdowns",
                       "data": [100, 85, 70, 90, 105, 120, 140],
                       "labels": ["2020", "", "2021", "", "2022", "", "2024"]}},
            {"narration": "If you can't handle a drawdown, you don't deserve the upside.",
             "chart": {"type": "bars", "title": "Drawdown Depth %",
                       "data": [-34, -19, -27, -10],
                       "labels": ["2008", "2011", "2020", "2022"]}},
        ]
    else:
        scenes = [
            {"narration": f"Here's the uncomfortable truth about {idea}.",
             "chart": {"type": "counter", "from": 0, "to": 90, "suffix": "%",
                       "label": "Fail Within 5 Years", "title": ""}},
            {"narration": "The math is brutal. Most people don't even see it.",
             "chart": {"type": "donut", "title": "Where Money Goes",
                       "data": [{"label": "Lifestyle", "value": 65},
                                {"label": "Debt", "value": 25},
                                {"label": "Investing", "value": 10}]}},
            {"narration": "But the ones who get it right compound quietly for decades.",
             "chart": {"type": "line", "title": "Equity Curve",
                       "data": [10, 15, 22, 34, 51, 78, 120, 185],
                       "labels": ["Y1", "", "Y5", "", "Y10", "", "Y15", "Y20"]}},
            {"narration": "Start small. Stay consistent. Let the math do the work.",
             "chart": {"type": "monte_carlo", "title": "10-Year Projection",
                       "start": 5000, "years": 10, "paths": 12}},
        ]
    return scenes


def free_ai_expand_idea(idea: str) -> tuple[str, str, list]:
    """Return (script, caption, scenes)."""
    idea = idea.strip()
    prompt = f"{SCHEMA_PROMPT}\nIdea: {idea}"
    scenes = None
    try:
        r = requests.post(
            "https://text.pollinations.ai/openai",
            json={"model": "openai",
                  "messages": [{"role": "user", "content": prompt}],
                  "temperature": 0.8},
            timeout=30,
        )
        r.raise_for_status()
        content = r.json()["choices"][0]["message"]["content"]
        parsed = _extract_json(content)
        if parsed and isinstance(parsed.get("scenes"), list) and parsed["scenes"]:
            scenes = parsed["scenes"]
    except Exception:
        pass

    if not scenes:
        scenes = _fallback_scenes(idea)

    # Normalise
    cleaned = []
    for s in scenes:
        n = (s.get("narration") or "").strip()
        c = s.get("chart") or {}
        if not n:
            continue
        if c.get("type") not in CHART_TYPES:
            c = {"type": "line", "title": "Trend",
                 "data": [1, 2, 3, 4, 5]}
        cleaned.append({"narration": n, "chart": c})

    if not cleaned:
        cleaned = _fallback_scenes(idea)

    script = " ".join(s["narration"] for s in cleaned)
    caption = f"{idea[:80].capitalize()} — watch till the end! #quant #finance #reels #investing #ai"
    return script, caption, cleaned


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------
async def _tts(text, voice, audio_path):
    comm = edge_tts.Communicate(text, voice)
    timings = []
    with open(audio_path, "wb") as f:
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start = chunk["offset"] / 10_000_000
                dur = chunk["duration"] / 10_000_000
                timings.append({"text": chunk["text"],
                                "start": start, "end": start + dur})
    return timings


def tts_with_timings(text, voice, audio_path):
    return asyncio.run(_tts(text, voice, audio_path))


def audio_duration(path):
    try:
        from mutagen.mp3 import MP3
        return MP3(path).info.length
    except Exception:
        try:
            out = subprocess.run([get_ffmpeg_exe(), "-i", path, "-f", "null", "-"],
                                 capture_output=True, text=True, timeout=10)
            m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", out.stderr)
            if m:
                h, mn, s = m.groups()
                return int(h) * 3600 + int(mn) * 60 + float(s)
        except Exception:
            pass
    return 30.0


# ---------------------------------------------------------------------------
# Style presets (3 visual themes — charts render on all of them)
# ---------------------------------------------------------------------------
STYLES = {
    "Quant Terminal": {
        "bg": (8, 12, 20),
        "grid": (22, 30, 48),
        "accent": GREEN,
        "topbar": (0, 0, 0),
        "caption": WHITE,
    },
    "Editorial Data": {
        "bg": (246, 243, 236),
        "grid": (220, 214, 200),
        "accent": (225, 55, 55),
        "topbar": (30, 30, 30),
        "caption": (24, 24, 24),
    },
    "Aurora Charts": {
        "bg": (25, 18, 48),
        "grid": (55, 40, 85),
        "accent": GOLD,
        "topbar": (10, 6, 25),
        "caption": WHITE,
    },
}


def _make_bg(style_name):
    s = STYLES[style_name]
    img = Image.new("RGB", (W, H), s["bg"])
    d = ImageDraw.Draw(img)
    # faint grid
    for x in range(0, W, 90):
        d.line([(x, 0), (x, H)], fill=s["grid"], width=1)
    for y in range(0, H, 90):
        d.line([(0, y), (W, y)], fill=s["grid"], width=1)
    return img


@st.cache_resource(show_spinner=False)
def cached_backgrounds():
    return {name: _make_bg(name) for name in STYLES}


# ---------------------------------------------------------------------------
# Ticker tape
# ---------------------------------------------------------------------------
def draw_ticker(d, t, style):
    s = STYLES[style]
    d.rectangle([0, TICK_Y, W, TICK_Y + TICK_H], fill=s["topbar"])
    items = [
        ("SPY", "+1.24%", GREEN), ("QQQ", "+2.10%", GREEN),
        ("AAPL", "-0.56%", RED), ("NVDA", "+3.42%", GREEN),
        ("VIX", "14.2", GOLD),   ("DXY", "104.1", DIM),
        ("BTC", "+4.10%", GREEN),
    ]
    f = get_font(30, bold=True)
    # build one long line
    total = ""
    for sym, val, _ in items:
        total += f"   {sym} {val}   |"
    bbox = d.textbbox((0, 0), total, font=f)
    tw = bbox[2] - bbox[0]
    offset = int((t * 90) % (tw + W))
    x = -offset
    for sym, val, col in items:
        seg = f"   {sym} "
        d.text((x, TICK_Y + 14), seg, font=f, fill=WHITE)
        xb = d.textbbox((0, 0), seg, font=f)
        x += xb[2] - xb[0]
        d.text((x, TICK_Y + 14), val, font=f, fill=col)
        xb = d.textbbox((0, 0), val, font=f)
        x += xb[2] - xb[0] + 30
        d.text((x, TICK_Y + 14), "|", font=f, fill=DIM)
        x += 40
        if x > W:
            x -= (tw + W)


def draw_topbar(d, style, scene_title):
    s = STYLES[style]
    d.rectangle([0, TOP_Y, W, TOP_Y + TOP_H], fill=s["topbar"])
    d.text((60, 30), "QUANT INSIGHTS", font=get_font(52, bold=True), fill=s["accent"])
    d.text((60, 90), "FINANCIAL EDUCATION", font=get_font(24, bold=False), fill=DIM)
    # indicator
    d.ellipse([W - 130, 50, W - 90, 90], fill=GREEN)
    d.text((W - 220, 55), "LIVE", font=get_font(32, bold=True), fill=GREEN)
    if scene_title:
        # scene number in top-right corner
        pass


# ---------------------------------------------------------------------------
# Caption renderer (word-karaoke, same technique as before)
# ---------------------------------------------------------------------------
def draw_caption(d, t, word_timings, style, scene_start, scene_end):
    if not word_timings:
        return
    active = [w for w in word_timings
              if scene_start <= w["start"] <= scene_end]
    if not active:
        return
    # find current 3-word chunk
    idx = -1
    for i, w in enumerate(active):
        if w["start"] <= t <= w["end"] + 0.1:
            idx = i
            break
    if idx == -1:
        # last visible if past end
        if t > active[-1]["end"]:
            idx = len(active) - 1
        else:
            return
    start = (idx // 3) * 3
    chunk = active[start:start + 3]

    font = get_font(72, bold=True)
    s = STYLES[style]
    text = " ".join(w["text"].upper() for w in chunk)
    bbox = d.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    cx = (W - tw) // 2
    cy = CAP_Y
    # shadow
    for w in chunk:
        word = w["text"].upper() + " "
        active_word = w["start"] <= t <= w["end"] + 0.1
        col = s["accent"] if active_word else s["caption"]
        d.text((cx + 3, cy + 3), word, font=font, fill=(0, 0, 0))
        d.text((cx, cy), word, font=font, fill=col)
        wb = d.textbbox((0, 0), word, font=font)
        cx += wb[2] - wb[0]


# ---------------------------------------------------------------------------
# Frame renderer
# ---------------------------------------------------------------------------
def render_video(script, word_timings, audio_path, output_path, style_name, scenes):
    dur = audio_duration(audio_path) + 0.3

    if not word_timings:
        words = script.split()
        step = dur / max(len(words), 1)
        word_timings = [{"text": w, "start": i * step, "end": (i + 1) * step}
                        for i, w in enumerate(words)]

    # Scene durations proportional to word counts
    total_words = sum(len(s["narration"].split()) for s in scenes) or 1
    cum = 0.0
    for s in scenes:
        w = len(s["narration"].split())
        d_scene = (w / total_words) * dur
        s["_start"] = cum
        s["_end"] = cum + d_scene
        cum += d_scene
    scenes[-1]["_end"] = dur

    # Prepare chart objects
    rect = (CHART_X, CHART_Y, CHART_W, CHART_H)
    for s in scenes:
        cls = CHART_TYPES.get(s["chart"].get("type"), LineChart)
        obj = cls(s["chart"], rect)
        if hasattr(obj, "prepare"):
            obj.prepare()
        s["_chart"] = obj

    bg = cached_backgrounds()[style_name].copy()
    fonts = {"title": get_font(44, bold=True),
             "label": get_font(32, bold=True),
             "small": get_font(26, bold=False)}
    s_preset = STYLES[style_name]

    def frame(t: float) -> np.ndarray:
        img = bg.copy()
        d = ImageDraw.Draw(img)

        # find scene
        cur = None
        for s in scenes:
            if s["_start"] <= t < s["_end"]:
                cur = s
                break
        if cur is None:
            cur = scenes[-1]

        # draw chart with local progress
        local = (t - cur["_start"]) / max(0.001, (cur["_end"] - cur["_start"]))
        cur["_chart"].draw(d, ease_out(local), fonts)

        # text + chrome
        draw_topbar(d, style_name, cur["chart"].get("title", ""))
        draw_ticker(d, t, style_name)
        draw_caption(d, t, word_timings, style_name, cur["_start"], cur["_end"])

        # style tag bottom
        d.text((W // 2 - 130, TAG_Y), style_name.upper(),
               font=get_font(30, bold=True), fill=s_preset["accent"])

        return np.array(img)

    # --- ffmpeg pipe ---
    cmd = [
        get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
        "-i", audio_path,
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
        "-shortest", "-movflags", "+faststart", output_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    total = int(dur * FPS)
    try:
        for i in range(total):
            proc.stdin.write(frame(i / FPS).tobytes())
        proc.stdin.close()
        proc.wait(timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.read().decode()[-2000:])
    except Exception:
        proc.kill()
        raise
    finally:
        try: proc.stderr.close()
        except Exception: pass
    return output_path


# ---------------------------------------------------------------------------
# Instagram upload
# ---------------------------------------------------------------------------
def _load_session():
    raw = st.session_state.get("ig_session_json")
    if raw:
        try: return json.loads(raw)
        except Exception: pass
    if SESSION_FILE.exists():
        try: return json.loads(SESSION_FILE.read_text())
        except Exception: return None
    return None


def _save_session(s):
    st.session_state["ig_session_json"] = json.dumps(s)
    try: SESSION_FILE.write_text(json.dumps(s))
    except Exception: pass


def upload_to_instagram(video_path, caption, user, pwd):
    if not IG_OK:
        raise RuntimeError("instagrapi not installed.")
    cl = Client(with_challenge_flow=False)
    cached = _load_session()
    if cached:
        try: cl.set_settings(cached)
        except Exception: pass
    try:
        cl.login(user, pwd)
    except ChallengeRequired as e:
        raise RuntimeError("Instagram challenge required — approve login on phone.") from e
    except LoginRequired as e:
        raise RuntimeError("Instagram rejected the credentials.") from e
    _save_session(cl.get_settings())
    media = cl.clip_upload(path=Path(video_path), caption=caption)
    return media.code


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Quant Reel Studio", page_icon="📈", layout="wide")
st.title("📈 Quant Reel Studio — Animated Financial Charts")
st.caption("AI scene planner · 7 animated chart types · neural TTS · Instagram upload")

for k, v in [("videos", {}), ("script", ""), ("caption", ""), ("scenes", [])]:
    st.session_state.setdefault(k, v)

with st.form("idea"):
    idea = st.text_input("Your financial / quant idea",
        placeholder="e.g., Why compounding turns $100 into $10,000 in 20 years")
    voice = st.selectbox("Voice", [
        "en-US-ChristopherNeural", "en-US-AriaNeural",
        "en-IN-PrabhatNeural", "en-IN-NeerjaNeural", "en-GB-RyanNeural"])
    go = st.form_submit_button("✨ Generate 3 Styled Reels", use_container_width=True)

if go:
    if not idea.strip():
        st.error("Enter an idea first.")
    else:
        prog = st.progress(0, "Planning scenes with Free AI...")
        script, caption, scenes = free_ai_expand_idea(idea)
        st.session_state.script = script
        st.session_state.caption = caption
        st.session_state.scenes = scenes

        prog.progress(15, "Generating voiceover...")
        work = Path(tempfile.mkdtemp())
        audio = str(work / "voice.mp3")
        try:
            timings = tts_with_timings(script, voice, audio)
        except Exception as e:
            prog.empty(); st.error(f"TTS failed: {e}"); st.stop()

        videos = {}
        for i, style in enumerate(STYLES.keys(), 1):
            prog.progress(15 + i * 28, f"Rendering {i}/3: {style}...")
            out = str(work / f"reel_{style.lower().replace(' ', '_')}.mp4")
            try:
                render_video(script, timings, audio, out, style, scenes)
                videos[style] = out
            except Exception as e:
                prog.empty(); st.error(f"Render failed '{style}': {e}"); st.stop()

        st.session_state.videos = videos
        prog.progress(100, "Done!")
        st.success("All 3 reels ready.")

if st.session_state.videos:
    st.divider()
    st.subheader("📝 Script")
    st.info(st.session_state.script)

    st.subheader("🎬 Planned Scenes")
    for i, s in enumerate(st.session_state.scenes, 1):
        st.markdown(f"**Scene {i}** · `{s['chart'].get('type')}` — {s['narration']}")

    st.subheader("🎥 Preview")
    cols = st.columns(3)
    for col, (name, path) in zip(cols, st.session_state.videos.items()):
        with col:
            st.markdown(f"**{name}**")
            st.video(path)
            with open(path, "rb") as f:
                st.download_button(f"⬇️ {name}", data=f,
                    file_name=f"{name.lower().replace(' ', '_')}.mp4",
                    mime="video/mp4", key=f"dl_{name}")

    st.divider()
    st.subheader("📤 Upload to Instagram")
    if not IG_OK:
        st.warning("Add `instagrapi` to requirements.txt to enable upload.")
    else:
        chosen = st.selectbox("Style", list(st.session_state.videos.keys()))
        u = st.text_input("IG username", value=os.getenv("IG_USERNAME", ""))
        p = st.text_input("IG password", type="password", value=os.getenv("IG_PASSWORD", ""))
        cap = st.text_area("Caption", value=st.session_state.caption, height=80)
        if st.button(f"🚀 Upload '{chosen}'", type="primary"):
            if not u or not p:
                st.error("Enter credentials.")
            else:
                with st.spinner("Uploading..."):
                    try:
                        code = upload_to_instagram(
                            st.session_state.videos[chosen], cap, u, p)
                        st.success(f"https://www.instagram.com/reel/{code}/")
                    except Exception as e:
                        st.error(f"Upload failed: {e}")
