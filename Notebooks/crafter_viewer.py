from base64 import b64encode
from io import BytesIO
from time import monotonic, sleep
from uuid import uuid4

from google.colab.output import eval_js
from IPython.display import HTML, display
from PIL import Image


def watch_policy(env, policy, *, max_steps=100, fps=5):
    """Display a live Crafter rollout in Colab and return its stats."""
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if fps <= 0:
        raise ValueError("fps must be positive")

    size = 288
    canvas_id = f"crafter-{uuid4().hex}"

    def draw_frame():
        with BytesIO() as buffer:
            Image.fromarray(env.render((size, size))).save(buffer, format="PNG")
            encoded = b64encode(buffer.getvalue()).decode("ascii")

        # Wait for each draw so slow connections cannot queue stale frames.
        eval_js(f"""
            (async () => {{
                const canvas = document.getElementById("{canvas_id}");
                const image = new Image();
                image.src = "data:image/png;base64,{encoded}";
                await image.decode();
                canvas.getContext("2d").drawImage(image, 0, 0);
                return true;
            }})()
        """, timeout_sec=15)

    observation = env.reset()
    display(HTML(
        f'<canvas id="{canvas_id}" width="{size}" height="{size}" '
        'role="img" aria-label="Live Crafter rollout" '
        'style="display:block; max-width:100%; height:auto; image-rendering:pixelated">'
        '</canvas>'
    ))
    draw_frame()
    next_step = monotonic() + 1 / fps
    total_reward = 0.0

    for steps in range(1, max_steps + 1):
        sleep(max(0.0, next_step - monotonic()))
        next_step = monotonic() + 1 / fps
        action = int(policy(observation))
        observation, reward, done, info = env.step(action)
        total_reward += reward
        draw_frame()
        if done:
            break

    return {
        "steps": steps,
        "total_reward": total_reward,
        "unlocked_achievements": {
            name: count for name, count in info["achievements"].items() if count > 0
        },
    }
