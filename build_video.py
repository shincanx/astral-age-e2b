#!/usr/bin/env python3
"""Seven Sigils - The Traveller Opens the Star Door.

Builder program for the Astral Age Sprint entry. Renders a 60-second
vertical (1080x1920) MP4, 8 shots of 7.5 seconds, from fully procedural
original art and synthesised audio: no borrowed images, footage, music
or characters. Everything is drawn with numpy + PIL and encoded with
ffmpeg; the soundtrack is synthesised sine pads and plucks.

Run on your own machine (needs numpy, Pillow, ffmpeg):
    MAKEFUN_OUTPUT_DIR=<dir> python3 build_video.py
It writes video.mp4 and audio.wav into $MAKEFUN_OUTPUT_DIR, and prints
the video path. The contact sheet keyframes.jpg is made afterwards with
the exact ffmpeg commands from the bounty rules.
"""

import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageChops

W, H = 540, 960          # render resolution; ffmpeg upscales to 1080x1920
FPS = 24
SHOT_LEN = 7.5           # seconds per shot
N_SHOTS = 8
DURATION = SHOT_LEN * N_SHOTS   # 60 seconds
OUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


# ---------------------------------------------------------------- helpers
def smooth_noise(rng, w, h, cells):
    """Low-frequency value noise in [0, 1], made by upsampling a random grid."""
    gw, gh = max(2, w // cells), max(2, h // cells)
    grid = rng.random((gh, gw)).astype(np.float32)
    img = Image.fromarray((grid * 255).astype(np.uint8)).resize(
        (w, h), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def lerp_color(c1, c2, t):
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1, c2))


def vertical_gradient(top, bottom):
    t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    a = np.array(top, dtype=np.float32)[None, None, :]
    b = np.array(bottom, dtype=np.float32)[None, None, :]
    grad = a + (b - a) * t
    return np.repeat(np.repeat(grad, W, axis=1), 1, axis=2).astype(np.uint8)


def make_background(seed, top, bottom, neb_colors):
    """Sky gradient + soft tinted nebula clouds + dark vignette."""
    rng = np.random.default_rng(seed)
    base = vertical_gradient(top, bottom).astype(np.float32)
    for color, cells, strength in neb_colors:
        n = smooth_noise(rng, W, H, cells)
        n = np.clip((n - 0.35) * 2.2, 0, 1) ** 1.6 * strength
        tint = np.array(color, dtype=np.float32)[None, None, :]
        base = base + n[:, :, None] * tint
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = (xx - W / 2) / (W * 0.62), (yy - H / 2) / (H * 0.62)
    vig = np.clip(1.0 - (dx * dx + dy * dy) * 0.55, 0.35, 1.0)
    base = base * vig[:, :, None]
    return np.clip(base, 0, 255).astype(np.uint8)


def make_stars(seed, count, y_max=1.0):
    rng = np.random.default_rng(seed)
    stars = []
    for _ in range(count):
        stars.append((
            float(rng.uniform(0, W)), float(rng.uniform(0, H * y_max)),
            float(rng.uniform(0.6, 2.4)), float(rng.uniform(0.4, 1.0)),
            float(rng.uniform(0, math.tau)),
            float(rng.uniform(0.5, 2.0)),
        ))
    return stars


def draw_stars(draw, stars, t, color=(255, 255, 255)):
    for x, y, r, bright, phase, speed in stars:
        a = bright * (0.55 + 0.45 * math.sin(t * speed + phase))
        v = int(140 + 115 * a)
        c = (v, v, min(255, v + 20))
        draw.ellipse([x - r, y - r, x + r, y + r], fill=c)
        if r > 1.8 and a > 0.75:
            draw.line([x - r * 2.2, y, x + r * 2.2, y], fill=c, width=1)
            draw.line([x, y - r * 2.2, x, y + r * 2.2], fill=c, width=1)


def glow_layer(size, draw_fn, blur=18):
    """Draw bright shapes on black, blur, return RGB image for screen blend."""
    layer = Image.new("RGB", size, (0, 0, 0))
    d = ImageDraw.Draw(layer)
    draw_fn(d)
    return layer.filter(ImageFilter.GaussianBlur(blur))


def screen_blend(base_img, glow_img, strength=1.0):
    if strength < 1.0:
        glow_img = Image.blend(Image.new("RGB", glow_img.size, (0, 0, 0)),
                               glow_img, strength)
    return ImageChops.screen(base_img, glow_img)


def chrome_gradient_poly(base_img, pts, bands):
    """Fill a polygon with horizontal chrome bands (silver/cyan/violet)."""
    mask = Image.new("L", base_img.size, 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    grad = Image.new("RGB", base_img.size)
    gd = ImageDraw.Draw(grad)
    n = len(bands)
    for i, col in enumerate(bands):
        y0 = int(i * H / n)
        y1 = int((i + 1) * H / n)
        gd.rectangle([0, y0, W, y1], fill=col)
    grad = grad.filter(ImageFilter.GaussianBlur(6))
    base_img.paste(grad, (0, 0), mask)
    return base_img


def heptagram_points(cx, cy, r, rot=0.0):
    """Seven-pointed star (step 3) as a polyline of 7 outer points."""
    pts = []
    for k in range(7):
        ang = rot + k * 3 * math.tau / 7 - math.pi / 2
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    pts.append(pts[0])
    return pts


def draw_sigil(draw, cx, cy, r, color, rot, width=4):
    """Concentric rings + heptagram + tick marks, glowing sigil."""
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=width)
    draw.ellipse([cx - r * 0.82, cy - r * 0.82, cx + r * 0.82, cy + r * 0.82],
                 outline=color, width=max(2, width - 2))
    draw.line(heptagram_points(cx, cy, r * 0.82, rot), fill=color, width=width)
    for k in range(14):
        ang = rot * 0.5 + k * math.tau / 14
        x0 = cx + r * 1.06 * math.cos(ang)
        y0 = cy + r * 1.06 * math.sin(ang)
        x1 = cx + r * 1.16 * math.cos(ang)
        y1 = cy + r * 1.16 * math.sin(ang)
        draw.line([x0, y0, x1, y1], fill=color, width=3)
    draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=color)


# ------------------------------------------------------------- the traveller
# One hooded figure, the same silhouette in every shot: deep-violet cloak
# with a cyan trim, face in shadow, two small glowing eyes. Scale and
# pose vary; the character is always recognisable.
CLOAK = (44, 26, 82)
CLOAK_DARK = (24, 14, 48)
TRIM = (55, 230, 255)
EYE = (140, 245, 255)
GOLD = (255, 205, 110)


def draw_traveller(draw, x, y, s, staff=False, arms_up=False, bob=0.0):
    """Draw the hooded traveller centred at (x, y), height ~ s pixels."""
    y += bob
    hip_y = y + s * 0.42
    # cloak: tapered, flaring to a hem
    cloak = [(x - s * 0.16, y + s * 0.10), (x + s * 0.16, y + s * 0.10),
             (x + s * 0.30, y + s * 0.98), (x - s * 0.30, y + s * 0.98)]
    draw.polygon(cloak, fill=CLOAK)
    # cloak fold shading
    draw.polygon([(x - s * 0.05, y + s * 0.12), (x + s * 0.05, y + s * 0.12),
                  (x + s * 0.12, y + s * 0.96), (x - s * 0.12, y + s * 0.96)],
                 fill=CLOAK_DARK)
    # cyan hem trim
    draw.line([(x - s * 0.29, y + s * 0.94), (x + s * 0.29, y + s * 0.94)],
              fill=TRIM, width=max(2, int(s * 0.02)))
    # hood: pointed, face in shadow
    draw.ellipse([x - s * 0.17, y - s * 0.14, x + s * 0.17, y + s * 0.16],
                 fill=CLOAK)
    draw.polygon([(x - s * 0.15, y - s * 0.02), (x, y - s * 0.24),
                  (x + s * 0.15, y - s * 0.02)], fill=CLOAK)
    draw.ellipse([x - s * 0.10, y - s * 0.06, x + s * 0.10, y + s * 0.12],
                 fill=(6, 4, 14))
    # glowing eyes
    ey, eo = y + s * 0.015, s * 0.038
    r = max(1.5, s * 0.012)
    draw.ellipse([x - eo - r, ey - r, x - eo + r, ey + r], fill=EYE)
    draw.ellipse([x + eo - r, ey - r, x + eo + r, ey + r], fill=EYE)
    # gold clasp at the neck
    draw.ellipse([x - s * 0.03, y + s * 0.10, x + s * 0.03, y + s * 0.16],
                 fill=GOLD)
    if arms_up:
        draw.line([x - s * 0.14, hip_y - s * 0.22, x - s * 0.42, y - s * 0.30],
                  fill=CLOAK, width=max(3, int(s * 0.05)))
        draw.line([x + s * 0.14, hip_y - s * 0.22, x + s * 0.42, y - s * 0.30],
                  fill=CLOAK, width=max(3, int(s * 0.05)))
    if staff:
        sx = x + s * 0.34
        draw.line([sx, y - s * 0.30, sx, y + s * 0.95], fill=(120, 90, 60),
                  width=max(3, int(s * 0.03)))
        draw.ellipse([sx - s * 0.07, y - s * 0.42, sx + s * 0.07, y - s * 0.28],
                     fill=(255, 240, 190), outline=GOLD, width=2)


def draw_text_spaced(draw, cx, y, text, font, fill, spacing=14):
    """Centred, letter-spaced capitals."""
    widths = [draw.textlength(ch, font=font) for ch in text]
    total = sum(widths) + spacing * (len(text) - 1)
    x = cx - total / 2
    for ch, w in zip(text, widths):
        draw.text((x, y), ch, font=font, fill=fill)
        x += w + spacing


# ------------------------------------------------------------------- shots
# Each shot returns a finished 540x960 frame for local time t (0..7.5).
# Shot order (the Seven Sigils arc): 1 first sigil on a chrome cliff,
# 2 bridge of light, 3 storm triangle, 4 galaxy spiral, 5 portal rings,
# 6 twin moons, 7 door of light, 8 inside the star + title.

def shot_1(t):
    img = Image.fromarray(BG[0])
    draw = ImageDraw.Draw(img, "RGBA")
    img = screen_blend(img, GLOW[0])
    draw = ImageDraw.Draw(img, "RGBA")
    draw_stars(draw, STARS[0], t)
    # chrome cliff along the bottom: dark rock with a cyan-lit rim
    cliff = [(0, 960), (0, 800), (120, 760), (260, 830), (400, 780),
             (540, 840), (540, 960)]
    draw.polygon(cliff, fill=(14, 18, 42))
    draw.line(cliff[1:-1], fill=(120, 240, 255), width=3)
    # first sigil: big glowing heptagram in the sky, slowly turning
    rot = t * 0.12
    sig = glow_layer((W, H), lambda d: draw_sigil(
        d, 330, 330, 150, (90, 240, 255), rot, width=5), blur=14)
    img = screen_blend(img, sig)
    draw = ImageDraw.Draw(img, "RGBA")
    draw_sigil(draw, 330, 330, 150, (200, 250, 255), rot, width=3)
    # traveller on the cliff edge, staff in hand
    draw_traveller(draw, 150, 640, 150, staff=True, bob=math.sin(t * 1.4) * 2)
    return img


def shot_2(t):
    img = Image.fromarray(BG[1])
    img = screen_blend(img, GLOW[1])
    draw = ImageDraw.Draw(img, "RGBA")
    draw_stars(draw, STARS[1], t)
    # bridge of light: a glowing arc across the frame
    arc = [(60, 700), (180, 560), (270, 520), (360, 560), (480, 700)]
    bridge = glow_layer((W, H), lambda d: d.line(
        arc, fill=(255, 120, 220), width=16, joint="curve"), blur=16)
    img = screen_blend(img, bridge)
    draw = ImageDraw.Draw(img, "RGBA")
    draw.line(arc, fill=(255, 220, 245), width=5, joint="curve")
    # small sigils floating along the bridge
    for i, fx in enumerate((0.22, 0.5, 0.78)):
        bx = 60 + fx * 420
        by = 700 - math.sin(fx * math.pi) * 180 + math.sin(t * 1.2 + i) * 6
        draw_sigil(draw, bx, by - 40, 26, (255, 180, 230), t * 0.3 + i, width=2)
    draw_traveller(draw, 270, 470, 120, staff=False,
                   bob=math.sin(t * 1.4) * 2)
    return img


def shot_3(t):
    img = Image.fromarray(BG[2])
    img = screen_blend(img, GLOW[2])
    draw = ImageDraw.Draw(img, "RGBA")
    draw_stars(draw, STARS[2], t)
    # storm triangle: huge chrome triangle, lightning zigzag
    tri = [(270, 180), (90, 640), (450, 640)]
    chrome_gradient_poly(img, tri,
                         [(255, 120, 90), (255, 200, 120), (120, 40, 60),
                          (255, 170, 100)])
    draw = ImageDraw.Draw(img, "RGBA")
    draw.polygon(tri, outline=(255, 230, 180), width=5)
    bolt = [(270, 200), (240, 320), (285, 380), (250, 520), (270, 600)]
    flash = 0.6 + 0.4 * math.sin(t * 7.0)
    if flash > 0.55:
        img = screen_blend(img, glow_layer(
            (W, H), lambda d: d.line(bolt, fill=(255, 240, 200), width=10),
            blur=12))
        draw = ImageDraw.Draw(img, "RGBA")
        draw.line(bolt, fill=(255, 250, 230), width=3)
    draw_sigil(draw, 270, 430, 70, (255, 190, 120), -t * 0.2, width=3)
    draw_traveller(draw, 270, 700, 130, staff=True, bob=math.sin(t * 1.4) * 2)
    return img


def shot_4(t):
    img = Image.fromarray(BG[3])
    img = screen_blend(img, GLOW[3])
    draw = ImageDraw.Draw(img, "RGBA")
    draw_stars(draw, STARS[3], t)
    # galaxy spiral: two glowing arms winding out from the core
    cx, cy = 270, 380
    for arm in (0.0, math.pi):
        pts = []
        for k in range(90):
            a = arm + k * 0.055
            r = 12 + k * 2.1
            pts.append((cx + r * math.cos(a + t * 0.15),
                        cy + r * math.sin(a + t * 0.15) * 0.62))
        img = screen_blend(img, glow_layer(
            (W, H), lambda d, p=pts: d.line(p, fill=(170, 140, 255), width=12),
            blur=14))
        draw = ImageDraw.Draw(img, "RGBA")
        draw.line(pts, fill=(230, 220, 255), width=3)
    draw.ellipse([cx - 34, cy - 22, cx + 34, cy + 22], fill=(255, 245, 220))
    draw_traveller(draw, 270, 660, 170, staff=False,
                   bob=math.sin(t * 1.4) * 2)
    return img


def shot_5(t):
    img = Image.fromarray(BG[4])
    img = screen_blend(img, GLOW[4])
    draw = ImageDraw.Draw(img, "RGBA")
    draw_stars(draw, STARS[4], t)
    # portal rings: concentric circles, the middle one breathing
    cx, cy = 270, 400
    pulse = 1.0 + 0.05 * math.sin(t * 1.8)
    for k, r in enumerate((210, 165, 120)):
        col = [(110, 255, 190), (255, 215, 130), (190, 255, 220)][k]
        rr = r * (pulse if k == 1 else 1.0)
        img = screen_blend(img, glow_layer(
            (W, H), lambda d, rr=rr: d.ellipse(
                [cx - rr, cy - rr, cx + rr, cy + rr], outline=col, width=8),
            blur=14))
        draw = ImageDraw.Draw(img, "RGBA")
        draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=col,
                     width=4)
    draw_sigil(draw, cx, cy, 58, (230, 255, 210), t * 0.25, width=3)
    draw_traveller(draw, 270, 690, 150, staff=True, bob=math.sin(t * 1.4) * 2)
    return img


def shot_6(t):
    img = Image.fromarray(BG[5])
    img = screen_blend(img, GLOW[5])
    draw = ImageDraw.Draw(img, "RGBA")
    draw_stars(draw, STARS[5], t)
    # twin moons: one rose, one pale gold, with crater shading
    for (mx, my, mr, base, shade) in (
            (170, 300, 105, (255, 190, 205), (225, 140, 165)),
            (390, 210, 78, (255, 235, 200), (230, 195, 150))):
        draw.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=base)
        for (ox, oy, cr) in ((-0.3, -0.2, 0.22), (0.25, 0.15, 0.16),
                             (0.05, 0.35, 0.12)):
            draw.ellipse([mx + ox * mr - cr * mr, my + oy * mr - cr * mr,
                          mx + ox * mr + cr * mr, my + oy * mr + cr * mr],
                         fill=shade)
        draw.ellipse([mx - mr, my - mr, mx + mr, my + mr],
                     outline=(255, 255, 255), width=3)
    # dune ridge along the bottom
    ridge = [(0, 960), (0, 830), (150, 790), (300, 840), (430, 800),
             (540, 850), (540, 960)]
    draw.polygon(ridge, fill=(52, 22, 58))
    draw.line(ridge[1:-1], fill=(255, 170, 200), width=3)
    draw_traveller(draw, 300, 700, 140, staff=False,
                   bob=math.sin(t * 1.4) * 2)
    return img


def shot_7(t):
    img = Image.fromarray(BG[6])
    img = screen_blend(img, GLOW[6])
    draw = ImageDraw.Draw(img, "RGBA")
    draw_stars(draw, STARS[6], t)
    # door of light: tall bright rectangle, rays fanning out
    cx, top, bot = 270, 240, 780
    dw = 130 + 14 * math.sin(t * 1.6)
    rays = glow_layer((W, H), lambda d: [
        d.line([cx, top + 40, cx + dx, bot + 60], fill=(255, 240, 200),
               width=10) for dx in (-260, -150, -60, 60, 150, 260)], blur=18)
    img = screen_blend(img, rays)
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle([cx - dw, top, cx + dw, bot], fill=(255, 246, 220))
    draw.rectangle([cx - dw - 12, top - 12, cx + dw + 12, bot + 12],
                   outline=(255, 215, 130), width=5)
    draw.rectangle([cx - dw, top, cx + dw, bot], outline=(255, 255, 255),
                   width=3)
    draw_sigil(draw, cx, (top + bot) / 2, 52, (255, 225, 150), t * 0.2,
               width=3)
    draw_traveller(draw, cx, 700, 170, staff=True, bob=math.sin(t * 1.4) * 2)
    return img


def shot_8(t):
    img = Image.fromarray(BG[7])
    img = screen_blend(img, GLOW[7])
    draw = ImageDraw.Draw(img, "RGBA")
    draw_stars(draw, STARS[7], t)
    # halo heptagram behind the traveller, turning slowly
    cx, cy = 270, 430
    halo = glow_layer((W, H), lambda d: draw_sigil(
        d, cx, cy, 190, (255, 220, 130), t * 0.15, width=6), blur=16)
    img = screen_blend(img, halo)
    draw = ImageDraw.Draw(img, "RGBA")
    draw_sigil(draw, cx, cy, 190, (255, 240, 190), t * 0.15, width=3)
    # traveller large, arms raised, inside the star
    draw_traveller(draw, cx, 330, 300, staff=False, arms_up=True,
                   bob=math.sin(t * 1.4) * 3)
    # title card, sized to fit the frame
    title_font = ImageFont.truetype(FONT_BOLD, 58)
    sub_font = ImageFont.truetype(FONT_REG, 26)
    probe = ImageDraw.Draw(img)
    while True:
        widths = [probe.textlength(ch, font=title_font) for ch in "ASTRAL AGE"]
        if sum(widths) + 16 * 9 <= 500 or title_font.size <= 30:
            break
        title_font = ImageFont.truetype(FONT_BOLD, title_font.size - 4)
    glow = glow_layer((W, H), lambda d: draw_text_spaced(
        d, cx, 790, "ASTRAL AGE", title_font, (255, 215, 120), spacing=16),
        blur=10)
    img = screen_blend(img, glow)
    draw = ImageDraw.Draw(img, "RGBA")
    draw_text_spaced(draw, cx, 790, "ASTRAL AGE", title_font,
                     (255, 245, 215), spacing=16)
    draw_text_spaced(draw, cx, 880, "S E V E N   S I G I L S", sub_font,
                     (200, 235, 255), spacing=6)
    return img


SHOTS = [shot_1, shot_2, shot_3, shot_4, shot_5, shot_6, shot_7, shot_8]

# Per-shot palettes: sky top/bottom + nebula (color, cell size, strength).
PALETTES = [
    ((10, 12, 46), (4, 26, 40), [((0, 180, 170), 90, 0.55),
                                 ((90, 60, 160), 130, 0.5)]),
    ((46, 10, 52), (16, 6, 40), [((255, 60, 180), 90, 0.5),
                                 ((120, 60, 200), 130, 0.5)]),
    ((58, 10, 14), (30, 8, 10), [((255, 90, 40), 90, 0.55),
                                 ((255, 160, 60), 140, 0.45)]),
    ((16, 10, 58), (6, 8, 36), [((120, 80, 255), 90, 0.55),
                                ((60, 140, 255), 130, 0.5)]),
    ((6, 34, 26), (4, 18, 16), [((0, 220, 150), 90, 0.5),
                                ((255, 210, 110), 140, 0.4)]),
    ((56, 16, 40), (28, 10, 34), [((255, 120, 160), 90, 0.5),
                                  ((255, 180, 120), 140, 0.4)]),
    ((58, 46, 18), (30, 22, 10), [((255, 220, 140), 90, 0.55),
                                  ((255, 255, 230), 140, 0.45)]),
    ((58, 40, 10), (26, 14, 6), [((255, 200, 90), 90, 0.6),
                                 ((255, 240, 200), 130, 0.5)]),
]


def build_layers():
    """Precompute each shot's static background, glow and star field."""
    global BG, GLOW, STARS
    BG, GLOW, STARS = [], [], []
    for i, (top, bottom, neb) in enumerate(PALETTES):
        BG.append(make_background(1000 + i * 7, top, bottom, neb))
        rng = np.random.default_rng(5000 + i * 13)
        # soft radial glow in the sky, tinted per shot
        cx, cy = float(rng.uniform(180, 360)), float(rng.uniform(220, 420))
        col = {"0": (0, 200, 200), "1": (255, 90, 200), "2": (255, 140, 60),
               "3": (140, 120, 255), "4": (0, 230, 170), "5": (255, 140, 180),
               "6": (255, 230, 150), "7": (255, 210, 110)}[str(i)]
        glow = glow_layer((W, H), lambda d, cx=cx, cy=cy, col=col: d.ellipse(
            [cx - 200, cy - 140, cx + 200, cy + 140], fill=col), blur=60)
        GLOW.append(glow)
        STARS.append(make_stars(9000 + i * 17, 150))


# -------------------------------------------------------------------- audio
def synth_audio(path):
    """60 seconds of original synth pads: slow chord pads, sub drone,
    pentatonic plucks. Deterministic, no samples."""
    sr = 44100
    n = int(DURATION * sr)
    t = np.arange(n, dtype=np.float32) / sr
    chords = [  # (root, notes) each 15 s: Am9, Fmaj7, Cmaj7, Gadd9
        (55.0, [110.0, 130.81, 164.81, 246.94]),
        (43.65, [87.31, 130.81, 164.81, 246.94]),
        (65.41, [130.81, 164.81, 196.0, 246.94]),
        (49.0, [98.0, 146.83, 196.0, 220.0]),
    ]
    mix = np.zeros(n, dtype=np.float32)
    for ci, (root, notes) in enumerate(chords):
        seg = slice(ci * 15 * sr, (ci + 1) * 15 * sr)
        tt = t[seg]
        env = np.minimum(1.0, (tt - ci * 15) / 3.0) * np.minimum(
            1.0, ((ci + 1) * 15 - tt) / 3.0)
        pad = np.zeros_like(tt)
        for f in notes:
            pad += 0.20 * np.sin(2 * np.pi * f * tt)
            pad += 0.12 * np.sin(2 * np.pi * f * 1.005 * tt + 0.7)
            pad += 0.08 * np.sin(2 * np.pi * f * 2.0 * tt)
        pad *= 0.5 + 0.5 * np.sin(2 * np.pi * 0.07 * tt + ci)
        mix[seg] += pad * env
        mix[seg] += 0.16 * np.sin(2 * np.pi * root * tt) * env
    # pentatonic plucks, deterministic pattern
    rng = np.random.default_rng(42)
    scale = [220.0, 261.63, 293.66, 329.63, 392.0, 440.0, 523.25]
    for k in range(48):
        start = int(rng.uniform(0.5, DURATION - 1.5) * sr)
        f = scale[int(rng.integers(0, len(scale)))]
        length = int(1.6 * sr)
        end = min(n, start + length)
        tt = np.arange(end - start, dtype=np.float32) / sr
        pluck = 0.22 * np.sin(2 * np.pi * f * tt) * np.exp(-tt * 2.4)
        pluck += 0.08 * np.sin(2 * np.pi * f * 3 * tt) * np.exp(-tt * 4.0)
        mix[start:end] += pluck
    mix /= np.max(np.abs(mix)) / 0.85
    stereo = np.stack([mix, mix], axis=1)
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


# --------------------------------------------------------------------- main
def main():
    build_layers()
    audio_path = os.path.join(OUT_DIR, "audio.wav")
    synth_audio(audio_path)
    video_path = os.path.join(OUT_DIR, "video.mp4")
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-",
           "-i", audio_path,
           "-vf", "scale=1080:1920:flags=lanczos",
           "-c:v", "libx264", "-preset", "medium", "-crf", "26",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
           "-shortest", video_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = FPS * int(DURATION)
    for f in range(total):
        shot = min(N_SHOTS - 1, int(f / (FPS * SHOT_LEN)))
        local_t = f / FPS - shot * SHOT_LEN
        frame = SHOTS[shot](local_t)
        # gentle push-in: crop a slowly shrinking window, resize back
        zoom = 1.0 + 0.05 * (local_t / SHOT_LEN)
        cw, ch = int(W / zoom), int(H / zoom)
        x0, y0 = (W - cw) // 2, (H - ch) // 2
        frame = frame.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H),
                                                              Image.LANCZOS)
        proc.stdin.write(frame.tobytes())
        if f % 240 == 0:
            print(f"frame {f}/{total}", flush=True)
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        sys.exit(f"ffmpeg failed with code {proc.returncode}")
    print(video_path)


if __name__ == "__main__":
    main()
