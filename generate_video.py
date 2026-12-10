#!/usr/bin/env python3
"""Generate the Astral Age Sprint pilot video.

Everything in the video is generated here from code: no borrowed footage,
art, music or characters. A 30-second vertical (720x1280, 24fps) 80s New Age
space magic fantasy pilot in 8 shots of 3.75 s each, with a hooded traveller
who opens the film and returns for the finale. Audio is a synthesised pad
(chord progression + sparkle arpeggio + low drone), also generated here.

Outputs (into the same directory as this script, unless --out given):
  frames/frame-XXXX.png   rendered frames (deleted after encode)
  audio.wav               synthesised soundtrack
  video.mp4               H.264 + AAC, via ffmpeg

Deterministic: the random generator is seeded, so re-running this script
reproduces the same frames and the same audio.
"""
import argparse
import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 720, 1280
FPS = 24
DUR = 30.0
NFRAMES = int(FPS * DUR)
SHOTS = 8
SHOT_FRAMES = NFRAMES // SHOTS
SEED = 20261210


# ---------------------------------------------------------------- palette
def nebula_base(top, mid, bottom, blobs, seed):
    """Vertical gradient + a few soft coloured gaussian blobs. Returns a
    float32 (H, W, 3) array in 0..255."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    t = (yy / H)[..., None]
    # smooth three-stop vertical gradient
    base = np.zeros((H, W, 3), np.float32)
    for c in range(3):
        base[..., c] = (top[c] * (1 - t[..., 0]) ** 1.5
                        + mid[c] * np.sin(np.clip(t[..., 0], 0, 1) * math.pi) * 0.55
                        + bottom[c] * t[..., 0] ** 1.5)
    for (cx, cy, r, colour, amp) in blobs:
        g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))
        base += g[..., None] * np.array(colour, np.float32)[None, None, :] * amp
    return np.clip(base, 0, 255)


def starfield(rng, n, ymax=H):
    xs = rng.uniform(0, W, n)
    ys = rng.uniform(0, ymax, n)
    rs = rng.uniform(0.6, 2.2, n)
    ph = rng.uniform(0, 2 * math.pi, n)
    return list(zip(xs, ys, rs, ph))


# Shot backgrounds (all original, generated from the palette below).
SHOT_DEFS = [
    dict(top=(8, 4, 26), mid=(38, 12, 72), bottom=(4, 2, 14),
         blobs=[(360, 500, 300, (150, 60, 220), 0.55),
                (120, 900, 220, (60, 40, 160), 0.45),
                (620, 300, 180, (220, 120, 200), 0.35)]),
    dict(top=(20, 2, 30), mid=(90, 10, 70), bottom=(6, 2, 16),
         blobs=[(360, 640, 340, (220, 40, 130), 0.55),
                (600, 200, 200, (140, 60, 220), 0.4)]),
    dict(top=(2, 14, 26), mid=(8, 60, 80), bottom=(2, 6, 14),
         blobs=[(360, 640, 320, (40, 200, 220), 0.5),
                (150, 300, 200, (30, 120, 180), 0.4),
                (580, 1000, 220, (60, 220, 180), 0.35)]),
    dict(top=(4, 4, 20), mid=(20, 10, 60), bottom=(2, 2, 10),
         blobs=[(360, 640, 260, (120, 80, 220), 0.4)]),
    dict(top=(30, 8, 20), mid=(120, 40, 60), bottom=(10, 4, 10),
         blobs=[(360, 700, 380, (255, 120, 80), 0.6),
                (200, 350, 220, (220, 90, 160), 0.45),
                (560, 1050, 240, (255, 170, 90), 0.35)]),
    dict(top=(6, 4, 28), mid=(30, 16, 90), bottom=(4, 2, 12),
         blobs=[(360, 500, 300, (100, 60, 240), 0.5),
                (620, 1000, 220, (200, 80, 200), 0.35)]),
    dict(top=(10, 6, 30), mid=(50, 20, 100), bottom=(4, 2, 12),
         blobs=[(360, 640, 300, (180, 140, 255), 0.55),
                (360, 200, 180, (120, 80, 220), 0.4)]),
    dict(top=(26, 10, 16), mid=(110, 50, 30), bottom=(8, 4, 8),
         blobs=[(360, 600, 360, (255, 180, 90), 0.6),
                (150, 300, 220, (220, 120, 60), 0.4),
                (580, 1050, 240, (255, 200, 120), 0.35)]),
]


def vignette():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = (xx - W / 2) / (W / 2)
    dy = (yy - H / 2) / (H / 2)
    d = np.sqrt(dx * dx + dy * dy)
    v = np.clip(1.0 - 0.45 * np.clip(d - 0.55, 0, None) ** 2, 0.55, 1.0)
    return (v * 255).astype(np.uint8)


VIGNETTE = vignette()


# ---------------------------------------------------------------- drawing
def draw_traveller(draw, glow, cx, base_y, scale, rim, phase):
    """Hooded traveller silhouette: cloak + hood, with a coloured rim light.
    `phase` sways the cloak slightly."""
    s = scale
    sway = math.sin(phase) * 6 * s
    # rim light: same silhouette shifted a touch, in the rim colour
    def cloak(cx_off, fill):
        pts = [
            (cx + cx_off - 52 * s + sway, base_y),
            (cx + cx_off - 88 * s + sway * 1.6, base_y - 300 * s),
            (cx + cx_off - 58 * s, base_y - 430 * s),
            (cx + cx_off - 30 * s, base_y - 470 * s),
            (cx + cx_off + 30 * s, base_y - 470 * s),
            (cx + cx_off + 58 * s, base_y - 430 * s),
            (cx + cx_off + 88 * s + sway * 1.6, base_y - 300 * s),
            (cx + cx_off + 52 * s + sway, base_y),
        ]
        draw.polygon(pts, fill=fill)
        # hood
        draw.ellipse([cx + cx_off - 42 * s, base_y - 560 * s,
                      cx + cx_off + 42 * s, base_y - 440 * s], fill=fill)
        # face shadow: a darker hood opening
        draw.ellipse([cx + cx_off - 24 * s, base_y - 540 * s,
                      cx + cx_off + 24 * s, base_y - 462 * s],
                     fill=(2, 2, 8, 255))
    cloak(3, rim + (90,))
    cloak(0, (5, 4, 14, 255))
    # staff: a thin line with a glowing tip
    x0 = cx + 78 * s + sway
    draw.line([(x0, base_y - 20), (x0, base_y - 520 * s)], fill=(10, 8, 20, 255), width=max(2, int(5 * s)))
    glow.ellipse([x0 - 14 * s, base_y - 548 * s, x0 + 14 * s, base_y - 520 * s],
                 fill=(255, 220, 140, 220))


def project(points, angle_x, angle_y, cx, cy, size):
    rx, ry = angle_x, angle_y
    out = []
    for (x, y, z) in points:
        # rotate around Y then X
        x1 = x * math.cos(ry) + z * math.sin(ry)
        z1 = -x * math.sin(ry) + z * math.cos(ry)
        y1 = y * math.cos(rx) - z1 * math.sin(rx)
        z2 = y * math.sin(rx) + z1 * math.cos(rx)
        persp = 1.0 / (2.6 + z2 * 0.55)
        out.append((cx + x1 * size * persp, cy - y1 * size * persp))
    return out


def draw_tetrahedron(draw, glow, cx, cy, size, angle, colour):
    v = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    pts = project(v, angle * 0.6, angle, cx, cy, size)
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    for a, b in edges:
        glow.line([pts[a], pts[b]], fill=colour + (160,), width=10)
        draw.line([pts[a], pts[b]], fill=(255, 255, 255, 235), width=3)
    for p in pts:
        glow.ellipse([p[0] - 12, p[1] - 12, p[0] + 12, p[1] + 12], fill=colour + (200,))
        draw.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=(255, 255, 255, 255))


def draw_sigil(draw, glow, cx, cy, radius, angle, colour):
    for r, wdt in ((radius, 4), (radius * 0.72, 3), (radius * 0.45, 2)):
        glow.ellipse([cx - r, cy - r, cx + r, cy + r], outline=colour + (170,), width=12)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 255, 255, 220), width=wdt)
    for k in range(12):
        a = angle + k * math.pi / 6
        x0 = cx + math.cos(a) * radius * 0.72
        y0 = cy + math.sin(a) * radius * 0.72
        x1 = cx + math.cos(a) * radius
        y1 = cy + math.sin(a) * radius
        draw.line([(x0, y0), (x1, y1)], fill=(255, 255, 255, 200), width=3)
        # rune tick: short perpendicular stroke at the outer end
        px, py = -math.sin(a), math.cos(a)
        draw.line([(x1 - px * 14, y1 - py * 14), (x1 + px * 14, y1 + py * 14)],
                  fill=colour + (200,), width=4)
    # centre star
    for k in range(4):
        a = angle * 1.7 + k * math.pi / 2
        x1 = cx + math.cos(a) * radius * 0.45
        y1 = cy + math.sin(a) * radius * 0.45
        glow.line([(cx, cy), (x1, y1)], fill=colour + (180,), width=8)
        draw.line([(cx, cy), (x1, y1)], fill=(255, 255, 255, 230), width=3)


def draw_stars(draw, stars, t):
    for (x, y, r, ph) in stars:
        a = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(t * 2.0 + ph))
        v = int(200 * a + 55)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=(v, v, min(255, v + 20), int(255 * a)))


def draw_corridor(draw, glow, cx, cy, t, colour):
    for k in range(48):
        a = k * math.pi * 2 / 48 + 0.13 * k
        speed = 0.35 + (k % 5) * 0.12
        p = ((t * speed + (k % 7) * 0.13) % 1.0)
        r0 = 30 + p * 520
        r1 = r0 + 40 + p * 90
        x0, y0 = cx + math.cos(a) * r0, cy + math.sin(a) * r0
        x1, y1 = cx + math.cos(a) * r1, cy + math.sin(a) * r1
        alpha = int(220 * (1 - p) + 30)
        glow.line([(x0, y0), (x1, y1)], fill=colour + (alpha // 2,), width=6)
        draw.line([(x0, y0), (x1, y1)], fill=(255, 255, 255, alpha), width=2)


def draw_grid(draw, glow, t, colour):
    horizon = 760
    for k in range(1, 14):
        y = horizon + (k * k) * 3.2 + ((t * 90) % 42)
        if y > H:
            continue
        alpha = int(60 + 140 * k / 14)
        draw.line([(0, y), (W, y)], fill=colour + (alpha,), width=2)
    for k in range(-8, 9):
        x_bottom = W / 2 + k * 150
        draw.line([(W / 2 + k * 18, horizon), (x_bottom, H)], fill=colour + (90,), width=2)


def render_frame(idx, outdir, backgrounds, stars_per_shot):
    shot = idx // SHOT_FRAMES
    local = idx % SHOT_FRAMES
    ft = local / SHOT_FRAMES  # 0..1 within the shot
    t = idx / FPS
    base = backgrounds[shot]
    # slow zoom into the shot
    z = 1.0 + 0.05 * ft
    zw, zh = int(W / z), int(H / z)
    x0, y0 = (W - zw) // 2, (H - zh) // 2
    img = Image.fromarray(base.astype(np.uint8)).crop((x0, y0, x0 + zw, y0 + zh)).resize((W, H), Image.LANCZOS)
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    g = ImageDraw.Draw(glow)
    draw_stars(d, stars_per_shot[shot], t)

    if shot == 0:
        # Opening: the hooded traveller under the nebula, staff lit.
        draw_traveller(d, g, W // 2, 1180, 1.05, (150, 90, 255), t * 0.8)
        g.ellipse([W // 2 - 90, 300, W // 2 + 90, 480], fill=(200, 140, 255, 60))
    elif shot == 1:
        draw_tetrahedron(d, g, W // 2, 620, 260, t * 0.9, (255, 60, 160))
        draw_sigil(d, g, W // 2, 620, 330, t * 0.25, (255, 90, 180))
    elif shot == 2:
        draw_sigil(d, g, W // 2, 640, 300, t * 0.35, (60, 220, 255))
        draw_sigil(d, g, W // 2, 640, 190, -t * 0.5, (120, 240, 255))
    elif shot == 3:
        draw_corridor(d, g, W // 2, 640, t, (170, 120, 255))
    elif shot == 4:
        # A ringed planet rising over the nebula.
        px, py, pr = W // 2, 520, 210
        g.ellipse([px - pr - 30, py - pr - 30, px + pr + 30, py + pr + 30], fill=(255, 150, 90, 70))
        d.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(250, 170, 110, 255))
        d.ellipse([px - pr, py - pr, px + pr, py + pr], outline=(255, 230, 190, 220), width=3)
        d.ellipse([px - pr - 70, py - 30, px + pr + 70, py + 30], outline=(255, 210, 150, 200), width=5)
    elif shot == 5:
        draw_grid(d, g, t, (120, 90, 255))
        draw_tetrahedron(d, g, W // 2, 480, 170, -t * 0.8, (140, 90, 255))
        draw_tetrahedron(d, g, W // 2 - 220, 900, 90, t * 1.1, (255, 120, 220))
        draw_tetrahedron(d, g, W // 2 + 220, 950, 90, -t * 1.0, (90, 200, 255))
    elif shot == 6:
        # The portal: a bright vertical slit, the traveller walking to it.
        cx = W // 2
        for k, a in enumerate((26, 46, 70, 110)):
            wdt = 130 - k * 28
            g.rectangle([cx - wdt, 120, cx + wdt, 1160], fill=(200, 180, 255, a))
        d.rectangle([cx - 26, 120, cx + 26, 1160], fill=(255, 250, 255, 255))
        trav_x = int(W // 2 - 260 + 130 * ft)
        draw_traveller(d, g, trav_x, 1180, 0.95, (200, 170, 255), t * 1.2)
    else:
        # Finale: traveller remembered, sigil overhead, golden nebula.
        draw_sigil(d, g, W // 2, 430, 240, t * 0.3, (255, 200, 110))
        draw_traveller(d, g, W // 2, 1180, 1.15, (255, 190, 110), t * 0.8)

    glow = glow.filter(ImageFilter.GaussianBlur(6))
    img = Image.alpha_composite(img.convert("RGBA"), glow)
    img = Image.alpha_composite(img, overlay)
    arr = np.asarray(img.convert("RGB")).astype(np.float32)
    arr *= (VIGNETTE / 255.0)[..., None]
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    out.save(os.path.join(outdir, f"frame-{idx:04d}.png"))
    return out


# ---------------------------------------------------------------- audio
def synth_audio(path):
    sr = 44100
    n = int(sr * DUR)
    t = np.arange(n) / sr
    # Four chords, 7.5 s each: Am9 - Fmaj7 - Cmaj7 - Gadd9
    chords = [
        [110.00, 130.81, 164.81, 196.00, 246.94],
        [87.31, 110.00, 130.81, 164.81, 329.63],
        [130.81, 164.81, 196.00, 246.94, 261.63],
        [98.00, 123.47, 146.83, 220.00, 293.66],
    ]
    sig = np.zeros(n)
    for ci, freqs in enumerate(chords):
        s0, s1 = int(ci * 7.5 * sr), int((ci + 1) * 7.5 * sr)
        seg = t[s0:s1]
        env = np.minimum(1.0, (seg - seg[0]) / 1.2) * np.minimum(1.0, (seg[-1] - seg) / 1.5 + 0.25)
        env = np.clip(env, 0, 1)
        for f in freqs:
            for det in (-1.0, 1.0):
                sig[s0:s1] += 0.10 * np.sin(2 * np.pi * f * (1 + det * 0.0012) * seg) * env
            sig[s0:s1] += 0.05 * np.sin(2 * np.pi * f * 2 * seg) * env
    # low drone
    sig += 0.12 * np.sin(2 * np.pi * 55.0 * t) * (0.7 + 0.3 * np.sin(2 * np.pi * t / 15))
    # slow swell
    sig *= 0.75 + 0.25 * np.sin(2 * np.pi * t / DUR)
    # sparkle arpeggio: seeded plucks from the current chord tones
    rng = np.random.default_rng(SEED + 7)
    tones = [440.0, 523.25, 587.33, 659.25, 698.46, 783.99, 880.0, 1046.5]
    for start in np.arange(0.5, DUR - 0.5, 0.5):
        f = tones[rng.integers(0, len(tones))]
        i0 = int(start * sr)
        L = int(0.45 * sr)
        tt = np.arange(L) / sr
        sig[i0:i0 + L] += 0.16 * np.sin(2 * np.pi * f * tt) * np.exp(-tt * 7)
    sig = sig / np.max(np.abs(sig)) * 0.85
    stereo = np.stack([sig, sig], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    outdir = args.out or here
    frames_dir = os.path.join(outdir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)
    backgrounds = []
    stars_per_shot = []
    for i, sd in enumerate(SHOT_DEFS):
        backgrounds.append(nebula_base(sd["top"], sd["mid"], sd["bottom"], sd["blobs"], SEED + i))
        stars_per_shot.append(starfield(rng, 170))
    for idx in range(NFRAMES):
        render_frame(idx, frames_dir, backgrounds, stars_per_shot)
        if idx % 120 == 0:
            print(f"frame {idx}/{NFRAMES}", flush=True)
    audio = synth_audio(os.path.join(outdir, "audio.wav"))
    video = os.path.join(outdir, "video.mp4")
    subprocess.run([
        "ffmpeg", "-v", "error", "-y",
        "-framerate", str(FPS), "-i", os.path.join(frames_dir, "frame-%04d.png"),
        "-i", audio,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        "-c:a", "aac", "-b:a", "128k", "-shortest", video,
    ], check=True)
    print("wrote", video, os.path.getsize(video), "bytes")


if __name__ == "__main__":
    main()
