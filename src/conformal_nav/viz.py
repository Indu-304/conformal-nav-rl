"""Episode replay recording (GIF) for highway-env scenarios, with optional shield overlays."""

from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from conformal_nav.evaluation import Policy
from conformal_nav.shield import HALF_L, HALF_W

Overlay = Callable[[np.ndarray, gym.Env], np.ndarray]


class _FrameCollector:
    """Plugs into highway-env's video hook to grab intermediate simulation frames.

    The agent acts at 1 Hz but physics runs at 15 Hz; without this, replays jump 1 s per frame.
    """

    def __init__(self, env: gym.Env, overlay: Overlay | None = None):
        self.env = env
        self.overlay = overlay
        self.frames: list[np.ndarray] = []
        self.frames_per_sec = None  # set by highway-env
        env.unwrapped.set_record_video_wrapper(self)

    def _capture_frame(self):
        frame = self.env.unwrapped.render()
        self.frames.append(self.overlay(frame, self.env) if self.overlay else frame)


def record_episode(
    policy: Policy, env: gym.Env, seed: int, overlay: Overlay | None = None
) -> list[np.ndarray]:
    """Roll out one episode and return every simulation frame. `env` needs render_mode='rgb_array'."""
    collector = _FrameCollector(env, overlay)
    obs, _ = env.reset(seed=seed)
    collector._capture_frame()
    terminated = truncated = False
    while not (terminated or truncated):
        obs, _, terminated, truncated, _ = env.step(policy(obs))
        # Final frame of each step; also re-arms auto-rendering for the next step.
        collector._capture_frame()
    return collector.frames


def save_gif(frames: list[np.ndarray], path: str | Path, fps: int = 15) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(f) for f in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=1000 // fps, loop=0)
    return path


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def add_label(frame: np.ndarray, text: str, color=(255, 255, 255), size: int = 16) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    font = _font(size)
    box = draw.textbbox((8, 6), text, font=font)
    draw.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=(20, 20, 20))
    draw.text((8, 6), text, fill=color, font=font)
    return np.asarray(img)


def outcome_label(env: gym.Env) -> str:
    return "COLLISION" if env.unwrapped.vehicle.crashed else ""


class ShieldOverlay:
    """Draws the shield's latest decision: forecast tubes, the ego's planned path, and status."""

    TUBE = (255, 140, 0)
    PATH = (40, 120, 255)

    def __init__(self, shield, title: str):
        self.shield, self.title = shield, title

    def __call__(self, frame: np.ndarray, env: gym.Env) -> np.ndarray:
        last = self.shield.last
        img = Image.fromarray(frame).convert("RGBA")
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        surface = env.unwrapped.viewer.sim_surface

        if last:
            n_h = len(last["centers"][0]) if len(last["centers"]) else 0
            per_vehicle = np.asarray(last["half_widths"]).ndim == 3  # normalized tubes
            for i, (centers, heading) in enumerate(zip(last["centers"], last["headings"])):
                widths = last["half_widths"][i] if per_vehicle else last["half_widths"]
                c, s = np.cos(heading), np.sin(heading)
                for k, (center, (hx, hy)) in enumerate(zip(centers, widths)):
                    if k % 2:  # every other horizon (0.4, 1.2, 2.0 s) keeps the view readable
                        continue
                    ax, ay = HALF_L + hx, HALF_W + hy
                    corners = [center + np.array([c * dx - s * dy, s * dx + c * dy])
                               for dx, dy in ((ax, ay), (ax, -ay), (-ax, -ay), (-ax, ay))]
                    alpha = int(150 * (1 - k / (n_h + 1)))
                    draw.polygon([surface.pos2pix(*p) for p in corners],
                                 outline=(*self.TUBE, alpha), width=2)
                draw.line([surface.pos2pix(*p) for p in centers], fill=(*self.TUBE, 220), width=2)
            path = last["ego_paths"].get(last["chosen"])
            if path is not None:
                for p in path:
                    x, y = surface.pos2pix(*p)
                    draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(*self.PATH, 230))

        out = np.asarray(Image.alpha_composite(img, layer).convert("RGB"))
        if last and last["override"]:
            status, color = f"SHIELD OVERRIDE: {last['proposed']} -> {last['chosen']}", (255, 90, 90)
        else:
            status, color = "RL ACTIVE", (120, 230, 120)
        crash = outcome_label(env)
        text = f"{self.title} | {status}" + (f" | {crash}" if crash else "")
        return add_label(out, text, color)


def stack_frames(top: list[np.ndarray], bottom: list[np.ndarray]) -> list[np.ndarray]:
    """Stack two replays vertically, holding the last frame of the shorter one."""
    n = max(len(top), len(bottom))
    pad = lambda fs: fs + [fs[-1]] * (n - len(fs))  # noqa: E731
    return [np.vstack([a, b]) for a, b in zip(pad(top), pad(bottom))]
