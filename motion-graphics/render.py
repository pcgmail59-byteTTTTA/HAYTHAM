import json
import math
import re
import subprocess
from pathlib import Path

import arabic_reshaper
import imageio_ffmpeg
import numpy as np
from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
WIDTH = 1280
HEIGHT = 720
FPS = 24
FONT_REGULAR = ROOT / "assets" / "fonts" / "Amiri-Regular.ttf"
FONT_BOLD = ROOT / "assets" / "fonts" / "Amiri-Bold.ttf"
OUTPUT = ROOT / "output" / "kac_motion_graphics_draft.mp4"


def shape_text(text):
    return get_display(arabic_reshaper.reshape(text), base_dir="R")


def wrap_text(text, font, max_width):
    tokens = []
    for part in re.split(r"(\(\[.*?\]\))", text):
        if not part:
            continue
        if part.startswith("(["):
            tokens.append(part)
        else:
            tokens.extend(part.split())
    lines = []
    current = ""
    for token in tokens:
        candidate = token if not current else f"{current} {token}"
        if font.getlength(shape_text(candidate)) <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = token
    if current:
        lines.append(current)
    return lines


def make_text_layer(text):
    for size in range(58, 35, -2):
        font = ImageFont.truetype(str(FONT_BOLD), size)
        lines = wrap_text(text, font, 1060)
        line_height = int(size * 1.42)
        if len(lines) * line_height <= 330:
            break
    layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    total_height = len(lines) * line_height
    start_y = (HEIGHT - total_height) // 2 - 12
    for index, line in enumerate(lines):
        y = start_y + index * line_height + line_height // 2
        draw.text((WIDTH // 2, y), shape_text(line), font=font, fill=(246, 244, 238, 255), anchor="mm")
    return layer


def make_background(scene_index, accent):
    y = np.linspace(0, 1, HEIGHT, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, WIDTH, dtype=np.float32)[None, :]
    base = np.array([10, 14, 20] if scene_index < 3 else [18, 12, 15], dtype=np.float32)
    pixels = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    for channel in range(3):
        pixels[:, :, channel] = base[channel] + (1 - y) * 9 + (1 - x) * 4
    radial = np.exp(-(((x - 0.5) ** 2 + (y - 0.42) ** 2) / 0.16))
    pixels += radial[:, :, None] * np.array(accent, dtype=np.float32) * 0.12
    pixels = np.clip(pixels, 0, 255).astype(np.uint8)
    image = Image.fromarray(pixels, "RGB").convert("RGBA")
    draw = ImageDraw.Draw(image, "RGBA")
    for radius in (150, 240, 340):
        draw.ellipse((WIDTH // 2 - radius, HEIGHT // 2 - radius, WIDTH // 2 + radius, HEIGHT // 2 + radius), outline=(*accent, 24), width=2)
    draw.rectangle((0, 0, WIDTH, 34), fill=(0, 0, 0, 255))
    draw.rectangle((0, HEIGHT - 34, WIDTH, HEIGHT), fill=(0, 0, 0, 255))
    return image


def smoothstep(value):
    value = max(0.0, min(1.0, value))
    return value * value * (3 - 2 * value)


def render_frame(background, text_layer, accent, local_time, duration):
    frame = background.copy()
    draw = ImageDraw.Draw(frame, "RGBA")
    offset = (local_time * 42) % 180
    for x in range(-240, WIDTH + 240, 180):
        draw.line((x + offset, 0, x + 430 + offset, HEIGHT), fill=(*accent, 15), width=2)
    pulse = 1 + 0.025 * math.sin(local_time * 1.4)
    radius = int(210 * pulse)
    draw.ellipse((WIDTH // 2 - radius, HEIGHT // 2 - radius, WIDTH // 2 + radius, HEIGHT // 2 + radius), outline=(*accent, 30), width=2)
    appear = smoothstep(local_time / 1.2)
    opacity = appear
    if opacity < 1:
        alpha = text_layer.getchannel("A").point([int(value * opacity) for value in range(256)])
        layer = text_layer.copy()
        layer.putalpha(alpha)
    else:
        layer = text_layer
    y_offset = int(26 * (1 - smoothstep(local_time / 1.2)))
    frame.paste(layer, (0, y_offset), layer)
    line_width = int(180 * smoothstep(local_time / 1.5))
    draw.rectangle((WIDTH // 2 - line_width // 2, 574, WIDTH // 2 + line_width // 2, 578), fill=(*accent, 150))
    fade = min(1.0, local_time / 0.6, (duration - local_time) / 0.6)
    if fade < 1:
        frame = Image.blend(Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 255)), frame, max(0.0, fade))
    return np.asarray(frame.convert("RGB"), dtype=np.uint8)


def main():
    scenes = json.loads((ROOT / "scenes.json").read_text(encoding="utf-8"))
    script = (ROOT / "script.txt").read_text(encoding="utf-8")
    assert sum(scene["duration"] for scene in scenes) == 70
    assert all(scene["text"] in script for scene in scenes)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(OUTPUT),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for scene_index, scene in enumerate(scenes):
            accent = (212, 175, 55) if scene_index < 3 else (176, 70, 70)
            background = make_background(scene_index, accent)
            text_layer = make_text_layer(scene["text"])
            duration = scene["duration"]
            for frame_index in range(duration * FPS):
                local_time = frame_index / FPS
                frame = render_frame(background, text_layer, accent, local_time, duration)
                process.stdin.write(frame.tobytes())
            print(f"Rendered scene {scene_index + 1}/{len(scenes)}", flush=True)
    finally:
        process.stdin.close()
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"ffmpeg exited with code {return_code}")
    print(OUTPUT)


if __name__ == "__main__":
    main()
