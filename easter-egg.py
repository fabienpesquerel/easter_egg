import math
import random
import struct
import sys
import time
import os
import zlib

# ─── Terminal helpers ────────────────────────────────────────────────────────


def _supports_color():
    if os.getenv("NO_COLOR"):
        return False
    if os.getenv("FORCE_COLOR"):
        return True
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def _get_terminal_size():
    try:
        cols, rows = os.get_terminal_size()
        return max(40, cols), max(20, rows)
    except OSError:
        return 80, 24


# ─── ANSI helpers ────────────────────────────────────────────────────────────

USE_COLOR = _supports_color()


def _ansi(code):
    return f"\033[{code}m" if USE_COLOR else ""


RESET = _ansi(0)
BOLD = _ansi(1)
DIM = _ansi(2)

FG_RED = _ansi(31)
FG_GREEN = _ansi(32)
FG_YELLOW = _ansi(33)
FG_BLUE = _ansi(34)
FG_MAGENTA = _ansi(35)
FG_CYAN = _ansi(36)
FG_WHITE = _ansi(37)
BG_BLACK = _ansi(40)


def _rgb_fg(r, g, b):
    return f"\033[38;2;{r};{g};{b}m" if USE_COLOR else ""


def _clear_screen():
    sys.stdout.write("\033[2J\033[H")


def _hide_cursor():
    sys.stdout.write("\033[?25l")


def _show_cursor():
    sys.stdout.write("\033[?25h")


# ─── Fog of war ──────────────────────────────────────────────────────────────

_VISION_RADIUS = 2
_FOG_MEMORY = 5


def _update_fog(fog, px, py, grid_w, grid_h, current_step):
    # Reveal cells within vision radius with the current step timestamp.
    # Cells store the step number when they were last seen.
    # A value of 0 means never seen.
    r = _VISION_RADIUS
    ix, iy = int(round(px)), int(round(py))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                cx = ix + dx
                cy = iy + dy
                if 0 <= cx < grid_w and 0 <= cy < grid_h:
                    fog[cy][cx] = current_step


def _is_visible(fog, col, row, current_step):
    # A cell is visible if it was seen within the last _FOG_MEMORY steps.
    last_seen = fog[row][col]
    if last_seen == 0:
        return False
    return (current_step - last_seen) <= _FOG_MEMORY


def _was_ever_seen(fog, col, row):
    return fog[row][col] > 0


# ─── Loss landscape ─────────────────────────────────────────────────────────


def _loss_fn(x, y, w, h):
    nx = (x / w - 0.5) * 6.0
    ny = (y / h - 0.5) * 6.0
    z = 0.0
    z += 2.0 * math.sin(nx * 1.2) * math.cos(ny * 0.9)
    z += 1.5 * math.cos(nx * 0.7 + ny * 1.1)
    z += 1.0 * math.sin(nx * 2.0 - ny * 0.5)
    z += 0.8 * math.cos(ny * 2.3)
    z += 0.5 * (nx * nx + ny * ny) * 0.08
    return z


def _gradient(x, y, w, h, eps=0.01):
    dx = (_loss_fn(x + eps, y, w, h) - _loss_fn(x - eps, y, w, h)) / (2 * eps)
    dy = (_loss_fn(x, y + eps, w, h) - _loss_fn(x, y - eps, w, h)) / (2 * eps)
    return dx, dy


# ─── Find egg positions ─────────────────────────────────────────────────────


def _find_egg_positions(w, h, count=5):
    candidates = []
    for sx in range(2, w - 2, 3):
        for sy in range(1, h - 1, 2):
            cx, cy = float(sx), float(sy)
            for _ in range(150):
                gx, gy = _gradient(cx, cy, w, h)
                cx -= gx * 0.5
                cy -= gy * 0.5
                if abs(gx) < 0.001 and abs(gy) < 0.001:
                    break
            cx = max(1, min(w - 2, cx))
            cy = max(1, min(h - 2, cy))
            is_dup = any(
                math.hypot(c["x"] - cx, c["y"] - cy) < 4 for c in candidates
            )
            if not is_dup:
                gx, gy = _gradient(cx, cy, w, h)
                if abs(gx) < 0.1 and abs(gy) < 0.1:
                    candidates.append(
                        {"x": cx, "y": cy, "loss": _loss_fn(cx, cy, w, h)}
                    )
    candidates.sort(key=lambda c: c["loss"])
    eggs = candidates[:count]
    while len(eggs) < count:
        eggs.append({
            "x": random.uniform(3, w - 3),
            "y": random.uniform(2, h - 2),
            "loss": 0,
        })
    eggs[-1]["saddle"] = True
    return eggs


# ─── Optimal solver ─────────────────────────────────────────────────────────


def _compute_optimal_steps(eggs, grid_w, grid_h):
    # Simulate an ideal solver that knows egg locations.
    # For each egg (greedy nearest order):
    #   1. Walk in a straight line toward the egg's position
    #   2. Then run a few gradient descent steps to converge into the minimum
    # This reflects what a skilled player would do: navigate to the area,
    # then let gradient descent finish the job.
    cx, cy = grid_w / 2.0, grid_h / 2.0
    found = [False] * len(eggs)
    total_steps = 0

    for _ in range(len(eggs)):
        # Greedy: pick nearest unfound egg
        best_idx = -1
        best_dist = float("inf")
        for i, egg in enumerate(eggs):
            if found[i]:
                continue
            d = math.hypot(cx - egg["x"], cy - egg["y"])
            if d < best_dist:
                best_dist = d
                best_idx = i
        if best_idx == -1:
            break

        target = eggs[best_idx]
        found[best_idx] = True

        # Phase 1: Walk straight toward the egg
        dist = math.hypot(cx - target["x"], cy - target["y"])
        walk_steps = int(math.ceil(dist))
        total_steps += max(walk_steps, 1)

        # Arrive near the egg
        cx, cy = target["x"], target["y"]

        if not target.get("saddle"):
            # Phase 2: A few GD steps to converge precisely into the minimum
            sx, sy = cx, cy
            for _ in range(10):
                gx, gy = _gradient(sx, sy, grid_w, grid_h)
                sx -= 0.08 * gx * 8
                sy -= 0.08 * gy * 8
                sx = max(0, min(grid_w - 1, sx))
                sy = max(0, min(grid_h - 1, sy))
                total_steps += 1
                if math.hypot(sx - target["x"], sy - target["y"]) < 2.0:
                    break
            cx, cy = sx, sy

    return int(math.ceil(total_steps * 1.5))


# ─── Scoring & rank ─────────────────────────────────────────────────────────

_RANKS = [
    (0.8, "Adam-level",         "You outperformed the optimal solver. Legendary."),
    (1.2, "SGD + Momentum",     "Near-optimal convergence. Very impressive!"),
    (1.8, "Vanilla SGD",        "Solid gradient descent. Room for momentum?"),
    (2.5, "Learning rate 1e-1", "A bit wobbly but you got there."),
    (4.0, "Random search",      "More exploration than exploitation..."),
    (999, "Grid search",        "Brute force works too! (Eventually.)"),
]


def _get_rank(player_steps, optimal_steps):
    if optimal_steps <= 0:
        optimal_steps = 1
    ratio = player_steps / optimal_steps
    for threshold, name, comment in _RANKS:
        if ratio <= threshold:
            return name, comment, ratio
    last = _RANKS[-1]
    return last[1], last[2], ratio


# ─── Loss history sparkline graph ────────────────────────────────────────────

_BRAILLE_BASE = 0x2800
_BRAILLE_DOTS = [
    [0x01, 0x08],
    [0x02, 0x10],
    [0x04, 0x20],
    [0x40, 0x80],
]


def _render_loss_graph(loss_history, width, height, egg_steps):
    if len(loss_history) < 2:
        lines = [f" {DIM}Loss history{RESET}"]
        lines.append(f" {DIM}(take a step to see the graph){RESET}")
        for _ in range(height - 1):
            lines.append("")
        return lines

    n = len(loss_history)
    res_x = width * 2
    res_y = height * 4

    y_min = min(loss_history)
    y_max = max(loss_history)
    y_pad = max((y_max - y_min) * 0.1, 0.1)
    y_lo = y_min - y_pad
    y_hi = y_max + y_pad
    y_range = y_hi - y_lo if y_hi != y_lo else 1.0

    pixels = set()
    egg_pixel_cols = set()

    for px_col in range(res_x):
        t = px_col / max(res_x - 1, 1)
        data_idx = t * (n - 1)
        idx_lo = int(math.floor(data_idx))
        idx_hi = min(idx_lo + 1, n - 1)
        frac = data_idx - idx_lo
        val = loss_history[idx_lo] * (1 - frac) + loss_history[idx_hi] * frac
        py_row = int((1.0 - (val - y_lo) / y_range) * (res_y - 1))
        py_row = max(0, min(res_y - 1, py_row))
        pixels.add((px_col, py_row))
        if px_col > 0:
            prev_t = (px_col - 1) / max(res_x - 1, 1)
            prev_idx = prev_t * (n - 1)
            p_lo = int(math.floor(prev_idx))
            p_hi = min(p_lo + 1, n - 1)
            p_frac = prev_idx - p_lo
            prev_val = (
                loss_history[p_lo] * (1 - p_frac)
                + loss_history[p_hi] * p_frac
            )
            prev_py = int((1.0 - (prev_val - y_lo) / y_range) * (res_y - 1))
            prev_py = max(0, min(res_y - 1, prev_py))
            for fill_y in range(min(prev_py, py_row), max(prev_py, py_row) + 1):
                pixels.add((px_col, fill_y))

    for es in egg_steps:
        px_col = int(es / max(n - 1, 1) * (res_x - 1))
        px_col = max(0, min(res_x - 1, px_col))
        egg_pixel_cols.add(px_col // 2)

    grid = [[_BRAILLE_BASE] * width for _ in range(height)]
    for px_col, py_row in pixels:
        char_col = px_col // 2
        char_row = py_row // 4
        dot_col = px_col % 2
        dot_row = py_row % 4
        if 0 <= char_col < width and 0 <= char_row < height:
            grid[char_row][char_col] |= _BRAILLE_DOTS[dot_row][dot_col]

    lines = []
    label_w = 7
    for row_idx in range(height):
        if row_idx == 0:
            label = f"{y_hi:>{label_w}.2f}"
        elif row_idx == height - 1:
            label = f"{y_lo:>{label_w}.2f}"
        else:
            label = " " * label_w
        row_chars = ""
        for col_idx in range(width):
            ch = chr(grid[row_idx][col_idx])
            if col_idx in egg_pixel_cols:
                row_chars += f"{FG_YELLOW}{ch}{RESET}"
            else:
                row_chars += f"{FG_CYAN}{ch}{RESET}"
        lines.append(f" {DIM}{label}{RESET} {DIM}|{RESET}{row_chars}")

    x_axis = " " * (label_w + 1) + " \u2514" + "\u2500" * width
    step_label_r = f"step {n - 1}"
    x_labels = (
        " " * (label_w + 2)
        + f"{DIM}0"
        + " " * max(0, width - len(step_label_r) - 1)
        + f"{step_label_r}{RESET}"
    )
    lines.append(f" {DIM}{x_axis}{RESET}")
    lines.append(f" {x_labels}")
    legend = (
        f" {DIM}\u2500\u2500\u2500{RESET} "
        f"{FG_CYAN}\u2501{RESET} loss  "
        f"{FG_YELLOW}\u2501{RESET} egg found"
    )
    lines.append(legend)
    return lines


# ─── Bunnies! ────────────────────────────────────────────────────────────────

_BUNNY_W = 14


def _pad_bunny(lines):
    return [l.ljust(_BUNNY_W) for l in lines]


_BUNNY_IDLE = _pad_bunny([
    "(\\(\\",
    "( -.-)  ",
    "o_(\")(\")",
])
_BUNNY_HAPPY = _pad_bunny([
    "(\\(\\",
    "( ^.^)  ",
    "o_(\")(\")",
])
_BUNNY_EXCITED = _pad_bunny([
    "(\\(\\",
    "( >.<)  ",
    "o_(\")(\")",
])
_BUNNY_SLEEPY = _pad_bunny([
    "(\\(\\",
    "( -._)  ",
    "o_(\")(\")",
])
_BUNNY_SEARCH = _pad_bunny([
    "(\\(\\",
    "(o.o )  ",
    "o_(\")(\")",
])
_BUNNY_CHEER = _pad_bunny([
    "\\(\\(\\",
    " (^o^)/ ",
    " (\")(\")",
])
_BUNNY_POOL = [_BUNNY_IDLE, _BUNNY_HAPPY, _BUNNY_SLEEPY, _BUNNY_SEARCH]
_BUNNY_COLORS = [FG_YELLOW, FG_CYAN, FG_MAGENTA, FG_GREEN, FG_WHITE]


def _get_bunnies(found, total):
    count = 4
    bunnies = []
    for i in range(count):
        if found == total and total > 0:
            b = _BUNNY_CHEER
        elif found > i:
            b = _BUNNY_EXCITED
        elif found == i:
            b = _BUNNY_SEARCH
        else:
            b = _BUNNY_POOL[i % len(_BUNNY_POOL)]
        bunnies.append(b)
    lines = []
    for row in range(3):
        line = ""
        for i, b in enumerate(bunnies):
            color = _BUNNY_COLORS[i % len(_BUNNY_COLORS)]
            line += f"{color}{b[row]}{RESET}  "
        lines.append(line)
    if found == 0:
        caption = f"{DIM}The bunnies are waiting for you to find some eggs...{RESET}"
    elif found == total:
        caption = f"{FG_YELLOW}{BOLD}The bunnies are celebrating! Happy Easter!{RESET}"
    else:
        caption = f"{DIM}The bunnies cheer you on! {found}/{total} eggs found.{RESET}"
    lines.append("")
    lines.append(f" {caption}")
    lines.append("")
    return lines


# ─── Rendering ───────────────────────────────────────────────────────────────

_SHADE_CHARS = "\u2591\u2591\u2592\u2593\u2588"
_SHADE_CHARS_FALLBACK = ".::-=#"
_FOG_CHAR = "\u00b7"
_FOG_CHAR_FALLBACK = "~"


def _pick_shading():
    try:
        if sys.stdout.encoding and "utf" in sys.stdout.encoding.lower():
            return _SHADE_CHARS, _FOG_CHAR
    except AttributeError:
        pass
    return _SHADE_CHARS_FALLBACK, _FOG_CHAR_FALLBACK


def _landscape_color(t):
    # High-contrast colormap: deep blue (low) -> cyan -> green -> yellow -> red (high)
    if t < 0.25:
        s = t / 0.25
        r = int(20 * (1 - s) + 0 * s)
        g = int(60 * (1 - s) + 180 * s)
        b = int(180 * (1 - s) + 220 * s)
    elif t < 0.5:
        s = (t - 0.25) / 0.25
        r = int(0 * (1 - s) + 50 * s)
        g = int(180 * (1 - s) + 200 * s)
        b = int(220 * (1 - s) + 50 * s)
    elif t < 0.75:
        s = (t - 0.5) / 0.25
        r = int(50 * (1 - s) + 240 * s)
        g = int(200 * (1 - s) + 220 * s)
        b = int(50 * (1 - s) + 30 * s)
    else:
        s = (t - 0.75) / 0.25
        r = int(240 * (1 - s) + 220 * s)
        g = int(220 * (1 - s) + 50 * s)
        b = int(30 * (1 - s) + 30 * s)
    return r, g, b


def _render_cell(col, row, loss_grid, loss_min, loss_range, shade_chars):
    t = (loss_grid[row][col] - loss_min) / loss_range
    t = max(0.0, min(1.0, t))
    ci = int(t * (len(shade_chars) - 1))
    r, g, b = _landscape_color(t)
    return f"{_rgb_fg(r, g, b)}{shade_chars[ci]}{RESET}"


def _render(state, grid_w, grid_h, loss_grid, loss_min, loss_max, loss_range,
            shade_chars, fog_char):
    buf = []

    title = f" {BOLD}Gradient Descent Egg Hunt{RESET} "
    eggs_str = f"{FG_GREEN}{BOLD}{state['found']}{RESET}/{len(state['eggs'])}"
    mom_str = f"  {FG_CYAN}[M]omentum ON{RESET}" if state["momentum"] else ""
    explored = sum(1 for row in state["fog"] for c in row if c > 0)
    total_cells = grid_w * grid_h
    explore_pct = int(explored / total_cells * 100)
    header = (
        f" {FG_CYAN}Loss:{RESET} {state['current_loss']:>7.3f}  "
        f"{FG_MAGENTA}|grad|:{RESET} {state['grad_norm']:>6.3f}  "
        f"{FG_YELLOW}LR:{RESET} {state['lr']:.3f}  "
        f"{FG_BLUE}Steps:{RESET} {state['steps']}  "
        f"Eggs: {eggs_str}"
        f"  {DIM}Par: {state['optimal_steps']}{RESET}"
        f"  {DIM}Explored: {explore_pct}%{RESET}"
        f"{mom_str}"
    )
    buf.append(title)
    buf.append(header)
    buf.append(f" {'\u2500' * (grid_w + 2)}")

    px, py = int(round(state["px"])), int(round(state["py"]))
    placed = len(state["trail"]) > 0 or state["steps"] > 0
    fog = state["fog"]
    gameWon = state["found"] == len(state["eggs"])

    graph_w = 60
    graph_h = max(10, grid_h - 2)
    graph_lines = _render_loss_graph(
        state["loss_history"], graph_w, graph_h, state["egg_steps"]
    )
    while len(graph_lines) < grid_h:
        graph_lines.append("")

    for row in range(grid_h):
        line = " \u2502"
        for col in range(grid_w):
            # Player
            if col == px and row == py:
                line += f"{FG_MAGENTA}{BOLD}@{RESET}"
                continue

            # Gradient direction indicator — single best arrow
            if placed and abs(col - px) <= 1 and abs(row - py) <= 1:
                if col != px or row != py:
                    gx, gy = _gradient(
                        state["px"], state["py"], grid_w, grid_h
                    )
                    gmag = math.hypot(gx, gy)
                    if gmag > 0.01:
                        ngx, ngy = -gx / gmag, -gy / gmag
                        # Find the neighbor direction with the best alignment
                        best_dot = -2
                        best_dir = None
                        for ddc, ddr in [
                            (-1, -1), (0, -1), (1, -1),
                            (-1, 0),           (1, 0),
                            (-1, 1),  (0, 1),  (1, 1),
                        ]:
                            dm = math.hypot(ddc, ddr)
                            d = (ngx * ddc + ngy * ddr) / dm
                            if d > best_dot:
                                best_dot = d
                                best_dir = (ddc, ddr)
                        if best_dir and (col - px, row - py) == best_dir:
                            _ARROWS = {
                                (-1, -1): "\u2196",
                                ( 0, -1): "\u25b2",
                                ( 1, -1): "\u2197",
                                (-1,  0): "\u25c0",
                                ( 1,  0): "\u25b6",
                                (-1,  1): "\u2199",
                                ( 0,  1): "\u25bc",
                                ( 1,  1): "\u2198",
                            }
                            arrow = _ARROWS.get(best_dir, "\u00b7")
                            line += f"{FG_RED}{BOLD}{arrow}{RESET}"
                            continue

            # Found eggs are always visible regardless of fog
            egg_here = None
            for i, egg in enumerate(state["eggs"]):
                ex, ey = int(round(egg["x"])), int(round(egg["y"]))
                if col == ex and row == ey:
                    egg_here = (i, egg)
                    break
            if egg_here is not None:
                idx, egg = egg_here
                if state["egg_found"][idx]:
                    if egg.get("saddle"):
                        line += f"{FG_RED}{BOLD}!{RESET}"
                    else:
                        line += f"{FG_YELLOW}{BOLD}*{RESET}"
                    continue

            # Fog of war — fading memory (disabled when game is won)
            current_step = state["steps"]
            visible = gameWon or _is_visible(fog, col, row, current_step)

            if not visible:
                line += f"{DIM}{fog_char}{RESET}"
                continue

            # Unfound egg on visible terrain (hidden)
            if egg_here is not None:
                line += _render_cell(
                    col, row, loss_grid, loss_min, loss_range, shade_chars
                )
                continue

            # Trail (last 5 steps only, bright)
            is_trail = False
            for tx, ty in state["trail"][-5:]:
                if int(round(tx)) == col and int(round(ty)) == row:
                    is_trail = True
                    break
            if is_trail:
                line += f"{FG_MAGENTA}{BOLD}\u2022{RESET}"
                continue

            # Revealed landscape
            line += _render_cell(
                col, row, loss_grid, loss_min, loss_range, shade_chars
            )

        line += "\u2502"
        if row < len(graph_lines):
            line += f"  {graph_lines[row]}"
        buf.append(line)

    buf.append(f" {'\u2500' * (grid_w + 2)}")

    # Color scale legend
    scale_label_lo = f"{loss_min:.1f}"
    scale_label_hi = f"{loss_max:.1f}"
    scale_bar_w = grid_w - len(scale_label_lo) - len(scale_label_hi) - 2
    scale_bar = ""
    for i in range(max(scale_bar_w, 1)):
        t = i / max(scale_bar_w - 1, 1)
        r, g, b = _landscape_color(t)
        scale_bar += f"{_rgb_fg(r, g, b)}\u2588{RESET}"
    buf.append(
        f" {DIM}Loss:{RESET} "
        f"{DIM}{scale_label_lo}{RESET} "
        f"{scale_bar}"
        f" {DIM}{scale_label_hi}{RESET}"
    )

    # Gradient magnitude bar
    grad_norm = state["grad_norm"]
    grad_max = 3.0  # rough upper bound for display
    grad_fill = min(grad_norm / grad_max, 1.0)
    grad_bar_w = grid_w - 16
    grad_filled = int(grad_fill * grad_bar_w)
    grad_bar = ""
    for i in range(max(grad_bar_w, 1)):
        t = i / max(grad_bar_w - 1, 1)
        if i < grad_filled:
            # Color from green (low) to yellow to red (high)
            if t < 0.5:
                s = t / 0.5
                r, g, b = int(50 + 200 * s), int(200 - 30 * s), 50
            else:
                s = (t - 0.5) / 0.5
                r, g, b = int(250 - 30 * s), int(170 - 120 * s), 50
            grad_bar += f"{_rgb_fg(r, g, b)}\u2588{RESET}"
        else:
            grad_bar += f"{DIM}\u2500{RESET}"
    buf.append(
        f" {DIM}|grad|:{RESET} "
        f"{grad_bar}"
        f" {DIM}{grad_norm:.2f}{RESET}"
    )

    buf.append(f" {state['message']}")

    if state["found"] > 0 and state["found"] < len(state["eggs"]):
        pct = min(state["steps"] / max(state["optimal_steps"], 1), 2.0)
        bar_w = min(30, grid_w - 10)
        filled = int(pct / 2.0 * bar_w)
        par_marker = min(bar_w, int(bar_w * 0.5))
        bar = ""
        for i in range(bar_w):
            if i == par_marker:
                bar += f"{FG_YELLOW}|{RESET}"
            elif i < filled:
                color = FG_GREEN if filled <= par_marker else FG_RED
                bar += f"{color}\u2501{RESET}"
            else:
                bar += f"{DIM}\u2500{RESET}"
        buf.append(
            f" Steps: [{bar}] {DIM}| = par ({state['optimal_steps']}){RESET}"
        )

    controls = (
        f" {DIM}[Arrows/WASD] move  "
        f"[Space] gradient step  "
        f"[+/-] LR  "
        f"[M] momentum  "
        f"[R] reset  "
        f"[Q] quit{RESET}"
    )
    buf.append(controls)

    # Bunnies
    buf.append("")
    buf.append("")
    bunnies = _get_bunnies(state["found"], len(state["eggs"]))
    for bline in bunnies:
        buf.append(f" {bline}")

    _clear_screen()
    sys.stdout.write("\n".join(buf))
    sys.stdout.flush()


# ─── Input handling ──────────────────────────────────────────────────────────


def _getch():
    try:
        if sys.platform == "win32":
            import msvcrt
            ch = msvcrt.getch()
            if ch in (b"\x00", b"\xe0"):
                ch2 = msvcrt.getch()
                mapping = {
                    b"H": "UP", b"P": "DOWN",
                    b"K": "LEFT", b"M": "RIGHT",
                }
                return mapping.get(ch2, "")
            return ch.decode("utf-8", errors="ignore")
        else:
            import tty
            import termios
            fd = sys.stdin.fileno()
            old = termios.tcgetattr(fd)
            try:
                tty.setraw(fd)
                ch = sys.stdin.read(1)
                if ch == "\x1b":
                    ch2 = sys.stdin.read(1)
                    if ch2 == "[":
                        ch3 = sys.stdin.read(1)
                        return {
                            "A": "UP", "B": "DOWN",
                            "C": "RIGHT", "D": "LEFT",
                        }.get(ch3, "")
                    return "ESC"
                return ch
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
    except Exception:
        return ""


# ─── PNG share card generation (zero dependencies) ──────────────────────────


def _make_png(width, height, pixels):
    # Create a PNG file from raw RGB pixel data (row-major list of (r,g,b)).

    def _chunk(chunk_type, data):
        c = chunk_type + data
        crc = struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
        return struct.pack(">I", len(data)) + c + crc

    header = b"\x89PNG\r\n\x1a\n"
    ihdr = _chunk(
        b"IHDR",
        struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0),
    )
    raw = bytearray()
    for row in pixels:
        raw.append(0)
        for r, g, b in row:
            raw.extend((r, g, b))
    compressed = zlib.compress(bytes(raw), 9)
    idat = _chunk(b"IDAT", compressed)
    iend = _chunk(b"IEND", b"")
    return header + ihdr + idat + iend


# Bitmap font: 5x7 pixel glyphs
_FONT = {}
_FONT_DATA = {
    "A": "01110,10001,10001,11111,10001,10001,10001",
    "B": "11110,10001,10001,11110,10001,10001,11110",
    "C": "01110,10001,10000,10000,10000,10001,01110",
    "D": "11110,10001,10001,10001,10001,10001,11110",
    "E": "11111,10000,10000,11110,10000,10000,11111",
    "F": "11111,10000,10000,11110,10000,10000,10000",
    "G": "01110,10001,10000,10111,10001,10001,01110",
    "H": "10001,10001,10001,11111,10001,10001,10001",
    "I": "01110,00100,00100,00100,00100,00100,01110",
    "J": "00111,00010,00010,00010,00010,10010,01100",
    "K": "10001,10010,10100,11000,10100,10010,10001",
    "L": "10000,10000,10000,10000,10000,10000,11111",
    "M": "10001,11011,10101,10101,10001,10001,10001",
    "N": "10001,11001,10101,10011,10001,10001,10001",
    "O": "01110,10001,10001,10001,10001,10001,01110",
    "P": "11110,10001,10001,11110,10000,10000,10000",
    "Q": "01110,10001,10001,10001,10101,10010,01101",
    "R": "11110,10001,10001,11110,10100,10010,10001",
    "S": "01110,10001,10000,01110,00001,10001,01110",
    "T": "11111,00100,00100,00100,00100,00100,00100",
    "U": "10001,10001,10001,10001,10001,10001,01110",
    "V": "10001,10001,10001,10001,01010,01010,00100",
    "W": "10001,10001,10001,10101,10101,11011,10001",
    "X": "10001,10001,01010,00100,01010,10001,10001",
    "Y": "10001,10001,01010,00100,00100,00100,00100",
    "Z": "11111,00001,00010,00100,01000,10000,11111",
    "a": "00000,00000,01110,00001,01111,10001,01111",
    "b": "10000,10000,10110,11001,10001,10001,11110",
    "c": "00000,00000,01110,10000,10000,10001,01110",
    "d": "00001,00001,01101,10011,10001,10001,01111",
    "e": "00000,00000,01110,10001,11111,10000,01110",
    "f": "00110,01001,01000,11100,01000,01000,01000",
    "g": "00000,00000,01111,10001,01111,00001,01110",
    "h": "10000,10000,10110,11001,10001,10001,10001",
    "i": "00100,00000,01100,00100,00100,00100,01110",
    "j": "00010,00000,00110,00010,00010,10010,01100",
    "k": "10000,10000,10010,10100,11000,10100,10010",
    "l": "01100,00100,00100,00100,00100,00100,01110",
    "m": "00000,00000,11010,10101,10101,10001,10001",
    "n": "00000,00000,10110,11001,10001,10001,10001",
    "o": "00000,00000,01110,10001,10001,10001,01110",
    "p": "00000,00000,11110,10001,11110,10000,10000",
    "q": "00000,00000,01111,10001,01111,00001,00001",
    "r": "00000,00000,10110,11001,10000,10000,10000",
    "s": "00000,00000,01110,10000,01110,00001,11110",
    "t": "01000,01000,11100,01000,01000,01001,00110",
    "u": "00000,00000,10001,10001,10001,10011,01101",
    "v": "00000,00000,10001,10001,10001,01010,00100",
    "w": "00000,00000,10001,10001,10101,10101,01010",
    "x": "00000,00000,10001,01010,00100,01010,10001",
    "y": "00000,00000,10001,10001,01111,00001,01110",
    "z": "00000,00000,11111,00010,00100,01000,11111",
    "0": "01110,10001,10011,10101,11001,10001,01110",
    "1": "00100,01100,00100,00100,00100,00100,01110",
    "2": "01110,10001,00001,00010,00100,01000,11111",
    "3": "01110,10001,00001,00110,00001,10001,01110",
    "4": "00010,00110,01010,10010,11111,00010,00010",
    "5": "11111,10000,11110,00001,00001,10001,01110",
    "6": "00110,01000,10000,11110,10001,10001,01110",
    "7": "11111,00001,00010,00100,01000,01000,01000",
    "8": "01110,10001,10001,01110,10001,10001,01110",
    "9": "01110,10001,10001,01111,00001,00010,01100",
    " ": "00000,00000,00000,00000,00000,00000,00000",
    ".": "00000,00000,00000,00000,00000,00000,00100",
    ",": "00000,00000,00000,00000,00000,00100,01000",
    "!": "00100,00100,00100,00100,00100,00000,00100",
    "?": "01110,10001,00001,00110,00100,00000,00100",
    ":": "00000,00100,00000,00000,00000,00100,00000",
    "/": "00001,00010,00010,00100,01000,01000,10000",
    "-": "00000,00000,00000,11111,00000,00000,00000",
    "+": "00000,00100,00100,11111,00100,00100,00000",
    "(": "00010,00100,01000,01000,01000,00100,00010",
    ")": "01000,00100,00010,00010,00010,00100,01000",
    "#": "01010,01010,11111,01010,11111,01010,01010",
    "%": "11001,11010,00010,00100,01000,01011,10011",
    "=": "00000,00000,11111,00000,11111,00000,00000",
    "_": "00000,00000,00000,00000,00000,00000,11111",
    "<": "00010,00100,01000,10000,01000,00100,00010",
    ">": "01000,00100,00010,00001,00010,00100,01000",
    "*": "00000,00100,10101,01110,10101,00100,00000",
    "@": "01110,10001,10111,10101,10110,10000,01110",
}

for _ch, _data in _FONT_DATA.items():
    _FONT[_ch] = _data.split(",")

_GLYPH_W = 6
_GLYPH_H = 9


def _draw_text(pixels, x, y, text, color, scale=1):
    cx = x
    for ch in text:
        glyph = _FONT.get(ch)
        if glyph is None:
            cx += _GLYPH_W * scale
            continue
        for gy, row_str in enumerate(glyph):
            for gx, bit in enumerate(row_str):
                if bit == "1":
                    for sy in range(scale):
                        for sx in range(scale):
                            ppx = cx + gx * scale + sx
                            ppy = y + gy * scale + sy
                            if 0 <= ppy < len(pixels) and 0 <= ppx < len(pixels[0]):
                                pixels[ppy][ppx] = color
        cx += _GLYPH_W * scale


def _draw_rect(pixels, x, y, w, h, color):
    for py in range(max(0, y), min(y + h, len(pixels))):
        for px in range(max(0, x), min(x + w, len(pixels[0]))):
            pixels[py][px] = color


def _draw_rect_outline(pixels, x, y, w, h, color, thickness=1):
    for t in range(thickness):
        for px in range(x, x + w):
            if 0 <= y + t < len(pixels) and 0 <= px < len(pixels[0]):
                pixels[y + t][px] = color
            if 0 <= y + h - 1 - t < len(pixels) and 0 <= px < len(pixels[0]):
                pixels[y + h - 1 - t][px] = color
        for py in range(y, y + h):
            if 0 <= py < len(pixels) and 0 <= x + t < len(pixels[0]):
                pixels[py][x + t] = color
            if 0 <= py < len(pixels) and 0 <= x + w - 1 - t < len(pixels[0]):
                pixels[py][x + w - 1 - t] = color


def _draw_loss_curve_png(pixels, x, y, w, h, loss_history, egg_steps,
                         bg, fg, egg_color):
    if len(loss_history) < 2:
        return
    _draw_rect(pixels, x, y, w, h, bg)
    _draw_rect_outline(pixels, x, y, w, h, (80, 80, 80))
    n = len(loss_history)
    y_min = min(loss_history)
    y_max = max(loss_history)
    y_pad = max((y_max - y_min) * 0.1, 0.1)
    y_lo = y_min - y_pad
    y_hi = y_max + y_pad
    y_range = y_hi - y_lo if y_hi != y_lo else 1.0
    margin = 4
    chart_x = x + margin
    chart_y = y + margin
    chart_w = w - 2 * margin
    chart_h = h - 2 * margin
    egg_step_set = set(egg_steps)
    prev_px, prev_py = None, None
    for i in range(n):
        px_x = chart_x + int(i / max(n - 1, 1) * (chart_w - 1))
        val = loss_history[i]
        norm = (val - y_lo) / y_range
        px_y = chart_y + int((1.0 - norm) * (chart_h - 1))
        px_y = max(chart_y, min(chart_y + chart_h - 1, px_y))
        if prev_px is not None:
            ddx = px_x - prev_px
            ddy = px_y - prev_py
            steps = max(abs(ddx), abs(ddy), 1)
            for s in range(steps + 1):
                t = s / steps
                lx = int(prev_px + ddx * t)
                ly = int(prev_py + ddy * t)
                c = egg_color if i in egg_step_set else fg
                for wd in range(-1, 2):
                    if 0 <= ly + wd < len(pixels) and 0 <= lx < len(pixels[0]):
                        pixels[ly + wd][lx] = c
        prev_px, prev_py = px_x, px_y
    for es in egg_steps:
        if es < n:
            px_x = chart_x + int(es / max(n - 1, 1) * (chart_w - 1))
            val = loss_history[es]
            norm = (val - y_lo) / y_range
            px_y = chart_y + int((1.0 - norm) * (chart_h - 1))
            for ddy in range(-3, 4):
                for ddx in range(-3, 4):
                    if ddx * ddx + ddy * ddy <= 9:
                        ey = px_y + ddy
                        ex = px_x + ddx
                        if 0 <= ey < len(pixels) and 0 <= ex < len(pixels[0]):
                            pixels[ey][ex] = egg_color


def _draw_landscape_mini(pixels, x, y, w, h, fog, grid_w, grid_h,
                         eggs, egg_found, trail):
    _draw_rect(pixels, x, y, w, h, (20, 20, 20))
    _draw_rect_outline(pixels, x, y, w, h, (80, 80, 80))
    margin = 2
    inner_x = x + margin
    inner_y = y + margin
    inner_w = w - 2 * margin
    inner_h = h - 2 * margin
    bw = max(1, inner_w // grid_w)
    bh = max(1, inner_h // grid_h)
    for gy in range(grid_h):
        for gx in range(grid_w):
            px_x = inner_x + int(gx / max(grid_w, 1) * inner_w)
            px_y = inner_y + int(gy / max(grid_h, 1) * inner_h)
            if fog[gy][gx]:
                v = _loss_fn(gx, gy, grid_w, grid_h)
                vmin = _loss_fn(0, 0, grid_w, grid_h)
                t = max(0.0, min(1.0, (v + 5) / 10.0))
                r = int(40 + t * 140)
                g = int(180 - t * 120)
                b = int(80 - t * 50)
                c = (r, g, b)
            else:
                c = (30, 30, 35)
            for dy in range(bh):
                for dx in range(bw):
                    ey = px_y + dy
                    ex = px_x + dx
                    if 0 <= ey < len(pixels) and 0 <= ex < len(pixels[0]):
                        pixels[ey][ex] = c
    for tx, ty in trail:
        px_x = inner_x + int(tx / max(grid_w - 1, 1) * (inner_w - 1))
        px_y = inner_y + int(ty / max(grid_h - 1, 1) * (inner_h - 1))
        if 0 <= px_y < len(pixels) and 0 <= px_x < len(pixels[0]):
            pixels[px_y][px_x] = (180, 130, 220)
    for i, egg in enumerate(eggs):
        ex = inner_x + int(egg["x"] / max(grid_w - 1, 1) * (inner_w - 1))
        ey = inner_y + int(egg["y"] / max(grid_h - 1, 1) * (inner_h - 1))
        c = (255, 200, 50) if egg_found[i] else (100, 100, 100)
        for ddy in range(-2, 3):
            for ddx in range(-2, 3):
                if ddx * ddx + ddy * ddy <= 4:
                    py_ = ey + ddy
                    px_ = ex + ddx
                    if 0 <= py_ < len(pixels) and 0 <= px_ < len(pixels[0]):
                        pixels[py_][px_] = c


def _draw_egg_icon(pixels, cx, cy, found, scale=1):
    color = (255, 200, 50) if found else (100, 100, 100)
    for dy in range(-4 * scale, 5 * scale):
        for dx in range(-3 * scale, 4 * scale):
            ny = dy / (4.5 * scale)
            nx = dx / (3.0 * scale)
            if nx * nx + ny * ny * (1.0 + 0.3 * ny) <= 1.0:
                py_ = cy + dy
                px_ = cx + dx
                if 0 <= py_ < len(pixels) and 0 <= px_ < len(pixels[0]):
                    pixels[py_][px_] = color


def _draw_bunny_pixel(pixels, cx, cy, scale=1):
    # Draw a pixel-art bunny facing right.
    # cx, cy is the top-left anchor of the bunny area.
    bunny_rows = [
        "  .##.  .##.  ",
        "  .##.  .##.  ",
        "  .##.  .##.  ",
        "  .###..###.  ",
        "  ##########  ",
        " .##.####.##. ",
        " .##.#..#.##. ",
        " .##########. ",
        " .###.##.###. ",
        " ..########.. ",
        " ...######... ",
        "  ..######..  ",
        "   .######.   ",
        "    .####.    ",
    ]
    fur = (240, 235, 220)
    dark = (180, 170, 155)
    eye = (50, 40, 40)
    nose = (220, 150, 150)
    color_map = {"#": fur, ".": dark}
    for ry, row_str in enumerate(bunny_rows):
        for rx, ch in enumerate(row_str):
            c = color_map.get(ch)
            if c is None:
                continue
            for sy in range(scale):
                for sx in range(scale):
                    ppx = cx + rx * scale + sx
                    ppy = cy + ry * scale + sy
                    if 0 <= ppy < len(pixels) and 0 <= ppx < len(pixels[0]):
                        pixels[ppy][ppx] = c
    # Eyes
    for ey_off in [(4, 6), (9, 6)]:
        ex = cx + ey_off[0] * scale
        ey_p = cy + ey_off[1] * scale
        for sy in range(scale):
            for sx in range(scale):
                if 0 <= ey_p + sy < len(pixels) and 0 <= ex + sx < len(pixels[0]):
                    pixels[ey_p + sy][ex + sx] = eye
    # Nose
    nx = cx + 7 * scale
    ny = cy + 8 * scale
    for sy in range(scale):
        for sx in range(scale):
            if 0 <= ny + sy < len(pixels) and 0 <= nx + sx < len(pixels[0]):
                pixels[ny + sy][nx + sx] = nose


def _draw_speech_bubble(pixels, x, y, text, scale=1):
    # Draw a speech bubble with text inside.
    text_w = len(text) * _GLYPH_W * scale
    pad_x = 10
    pad_y = 6
    bw = text_w + 2 * pad_x
    bh = 7 * scale + 2 * pad_y
    bubble_color = (255, 255, 255)
    border_color = (80, 80, 90)
    text_color = (30, 30, 40)

    # Rounded-ish bubble body
    _draw_rect(pixels, x + 2, y, bw - 4, bh, bubble_color)
    _draw_rect(pixels, x, y + 2, bw, bh - 4, bubble_color)
    _draw_rect(pixels, x + 1, y + 1, bw - 2, bh - 2, bubble_color)

    # Border top/bottom
    _draw_rect(pixels, x + 2, y, bw - 4, 1, border_color)
    _draw_rect(pixels, x + 2, y + bh - 1, bw - 4, 1, border_color)
    # Border left/right
    _draw_rect(pixels, x, y + 2, 1, bh - 4, border_color)
    _draw_rect(pixels, x + bw - 1, y + 2, 1, bh - 4, border_color)

    # Tail (pointing down-left toward bunny)
    tail_x = x + 15
    tail_y = y + bh
    for i in range(8):
        px_ = tail_x - i
        py_ = tail_y + i
        for t in range(max(1, 3 - i // 3)):
            if 0 <= py_ < len(pixels) and 0 <= px_ + t < len(pixels[0]):
                pixels[py_][px_ + t] = bubble_color if i < 7 else border_color

    # Text
    _draw_text(pixels, x + pad_x, y + pad_y, text, text_color, scale=scale)


def _draw_decorated_egg(pixels, cx, cy, radius, color1, color2, stripe_color):
    # Draw a decorated easter egg with stripes.
    for dy in range(-radius, radius + 1):
        for dx in range(-(radius - 2), radius - 1):
            ny = dy / (radius * 1.0)
            nx = dx / ((radius - 2) * 1.0)
            if nx * nx + ny * ny * (1.0 + 0.25 * ny) <= 1.0:
                py_ = cy + dy
                px_ = cx + dx
                if 0 <= py_ < len(pixels) and 0 <= px_ < len(pixels[0]):
                    # Stripe pattern
                    if abs(dy) % (radius // 2 + 1) < 2:
                        pixels[py_][px_] = stripe_color
                    elif dy < 0:
                        pixels[py_][px_] = color1
                    else:
                        pixels[py_][px_] = color2


def _draw_grass_strip(pixels, y_start, height, img_w):
    # Draw a grassy strip at the bottom of the image.
    for py in range(y_start, min(y_start + height, len(pixels))):
        for px in range(img_w):
            t = (py - y_start) / max(height - 1, 1)
            r = int(30 + t * 15)
            g = int(90 + (1 - t) * 50 + random.random() * 15)
            b = int(25 + t * 10)
            if 0 <= py < len(pixels) and 0 <= px < len(pixels[0]):
                pixels[py][px] = (r, g, b)
    # Grass blades along the top edge
    for px in range(0, img_w, 3):
        blade_h = random.randint(3, 10)
        g_val = random.randint(100, 160)
        for dy in range(blade_h):
            py_ = y_start - dy
            if 0 <= py_ < len(pixels) and 0 <= px < len(pixels[0]):
                pixels[py_][px] = (30, g_val, 25)


def _draw_stars(pixels, count, x_min, x_max, y_min, y_max):
    for _ in range(count):
        sx = random.randint(x_min, x_max)
        sy = random.randint(y_min, y_max)
        brightness = random.randint(140, 255)
        c = (brightness, brightness, brightness - 20)
        if 0 <= sy < len(pixels) and 0 <= sx < len(pixels[0]):
            pixels[sy][sx] = c
            # Tiny cross shape for brighter stars
            if brightness > 200:
                for d in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ny = sy + d[1]
                    nx = sx + d[0]
                    if 0 <= ny < len(pixels) and 0 <= nx < len(pixels[0]):
                        pixels[ny][nx] = (brightness - 40, brightness - 40, brightness - 60)


def _generate_share_card(state):
    IMG_W = 800
    IMG_H = 520

    # Colors
    sky_top = (12, 12, 30)
    sky_bottom = (25, 25, 50)
    card_bg = (22, 22, 36)
    title_color = (255, 200, 50)
    text_color = (220, 220, 230)
    dim_color = (130, 130, 145)
    accent_color = (100, 200, 150)
    cyan_color = (80, 200, 220)
    chart_fg = (80, 200, 220)
    chart_bg = (18, 18, 28)
    egg_chart_color = (255, 200, 50)

    eggs = state["eggs"]
    total = len(eggs)
    found = state["found"]
    steps = state["steps"]
    optimal = state["optimal_steps"]
    loss_history = state["loss_history"]
    egg_steps_list = state["egg_steps"]
    fog = state["fog"]

    explored = sum(1 for row in fog for c in row if c)
    total_cells = len(fog) * len(fog[0]) if fog else 1
    explore_pct = int(explored / total_cells * 100)

    if found == total:
        rank = state.get("rank", "???")
        ratio = state.get("ratio", 0)
    else:
        rank = "In progress"
        ratio = steps / max(optimal, 1)

    # Create pixel buffer with gradient sky
    pixels = []
    for y in range(IMG_H):
        t = y / IMG_H
        r = int(sky_top[0] * (1 - t) + sky_bottom[0] * t)
        g = int(sky_top[1] * (1 - t) + sky_bottom[1] * t)
        b = int(sky_top[2] * (1 - t) + sky_bottom[2] * t)
        pixels.append([(r, g, b) for _ in range(IMG_W)])

    # Stars in the sky
    _draw_stars(pixels, 80, 30, IMG_W - 30, 10, 200)

    # Grass at the bottom
    _draw_grass_strip(pixels, IMG_H - 55, 55, IMG_W)

    # Decorative easter eggs scattered on the grass
    egg_defs = [
        (80, IMG_H - 65, 14, (255, 100, 100), (220, 60, 60), (255, 220, 100)),
        (160, IMG_H - 58, 11, (100, 200, 255), (60, 150, 220), (255, 255, 150)),
        (680, IMG_H - 62, 13, (200, 130, 255), (160, 80, 220), (255, 200, 100)),
        (740, IMG_H - 55, 10, (100, 255, 150), (60, 200, 100), (255, 150, 200)),
        (600, IMG_H - 58, 12, (255, 180, 80), (220, 140, 40), (255, 255, 200)),
        (35, IMG_H - 55, 9, (255, 200, 220), (220, 150, 170), (255, 255, 150)),
    ]
    for ex, ey, er, c1, c2, sc in egg_defs:
        _draw_decorated_egg(pixels, ex, ey, er, c1, c2, sc)

    # Bunny (bottom-right, on the grass)
    bunny_x = IMG_W - 130
    bunny_y = IMG_H - 105
    _draw_bunny_pixel(pixels, bunny_x, bunny_y, scale=3)

    # Speech bubble from bunny
    _draw_speech_bubble(pixels, bunny_x - 120, bunny_y - 40, "pip install skore", scale=1)

    # Main card (semi-transparent look via darker bg)
    card_x = 50
    card_y = 30
    card_w = 500
    card_h = 400
    _draw_rect(pixels, card_x, card_y, card_w, card_h, card_bg)
    _draw_rect_outline(pixels, card_x, card_y, card_w, card_h, (60, 60, 80), 2)

    # Title
    _draw_text(pixels, card_x + 20, card_y + 20, "GRADIENT DESCENT", title_color, scale=2)
    _draw_text(pixels, card_x + 20, card_y + 46, "EGG HUNT", title_color, scale=2)
    _draw_text(pixels, card_x + 20, card_y + 72, "by skore", dim_color, scale=1)

    # Divider
    _draw_rect(pixels, card_x + 20, card_y + 90, card_w - 40, 1, (60, 60, 75))

    # Stats
    y_pos = card_y + 105
    line_h = 24
    _draw_text(pixels, card_x + 20, y_pos, f"Eggs found:  {found}/{total}", text_color, scale=2)
    y_pos += line_h
    _draw_text(pixels, card_x + 20, y_pos, f"Steps:       {steps}", text_color, scale=2)
    y_pos += line_h
    _draw_text(pixels, card_x + 20, y_pos, f"Par:         {optimal}", dim_color, scale=2)
    y_pos += line_h
    _draw_text(pixels, card_x + 20, y_pos, f"Ratio:       {ratio:.2f}x", text_color, scale=2)
    y_pos += line_h
    _draw_text(pixels, card_x + 20, y_pos, f"Explored:    {explore_pct}%", dim_color, scale=2)
    y_pos += line_h + 8

    if found == total:
        _draw_text(pixels, card_x + 20, y_pos, "Rank:", dim_color, scale=2)
        _draw_text(pixels, card_x + 20 + 7 * _GLYPH_W * 2, y_pos, rank, cyan_color, scale=2)
    y_pos += line_h + 12

    # Found egg icons (decorated style inside the card)
    for i in range(total):
        ex = card_x + 35 + i * 40
        ey = y_pos + 8
        if i < found:
            c1 = [(255, 100, 100), (100, 200, 255), (200, 130, 255),
                   (100, 255, 150), (255, 180, 80)][i % 5]
            c2 = [(220, 60, 60), (60, 150, 220), (160, 80, 220),
                   (60, 200, 100), (220, 140, 40)][i % 5]
            sc = [(255, 220, 100), (255, 255, 150), (255, 200, 100),
                   (255, 150, 200), (255, 255, 200)][i % 5]
            _draw_decorated_egg(pixels, ex, ey, 10, c1, c2, sc)
        else:
            _draw_decorated_egg(pixels, ex, ey, 10, (70, 70, 80), (50, 50, 60), (90, 90, 100))
    y_pos += 30

    # Loss curve inside the card
    chart_x = card_x + 20
    chart_y = y_pos + 5
    chart_w = card_w - 40
    chart_h = card_y + card_h - chart_y - 40
    if chart_h > 30:
        _draw_loss_curve_png(
            pixels, chart_x, chart_y, chart_w, max(chart_h, 40),
            loss_history, egg_steps_list, chart_bg, chart_fg, egg_chart_color,
        )
        _draw_text(pixels, chart_x + 4, chart_y - 12, "Loss curve", dim_color, scale=1)

    # Footer hashtag
    _draw_text(
        pixels, card_x + 20, card_y + card_h - 18,
        "#skore #GradientDescentEggHunt", dim_color, scale=1,
    )

    # Write PNG
    png_data = _make_png(IMG_W, IMG_H, pixels)
    filename = "egg_hunt_score.png"
    try:
        with open(filename, "wb") as f:
            f.write(png_data)
        print(
            f"\n  {FG_GREEN}{BOLD}Share card saved!{RESET}"
            f"  {DIM}{os.path.abspath(filename)}{RESET}\n"
        )
    except OSError as e:
        print(f"\n  {DIM}Could not save share card: {e}{RESET}\n")


# ─── End-of-game summary ────────────────────────────────────────────────────


def _print_summary(state):
    # Generate shareable PNG
    try:
        _generate_share_card(state)
    except Exception as e:
        print(f"\n  {DIM}Could not generate share card: {e}{RESET}\n")

    eggs = state["eggs"]
    total = len(eggs)
    found = state["found"]
    steps = state["steps"]
    optimal = state["optimal_steps"]

    print()
    print(f"  {BOLD}{'=' * 48}{RESET}")
    print(f"  {BOLD}  GRADIENT DESCENT EGG HUNT -- RESULTS{RESET}")
    print(f"  {BOLD}{'=' * 48}{RESET}")
    print()

    fog = state["fog"]
    explored = sum(1 for row in fog for c in row if c > 0)
    total_cells = len(fog) * len(fog[0]) if fog else 1
    explore_pct = int(explored / total_cells * 100)

    if found == total:
        rank = state.get("rank", "???")
        comment = state.get("rank_comment", "")
        ratio = state.get("ratio", 0)

        print(f"  Eggs found:    {FG_GREEN}{BOLD}{found}/{total}{RESET}")
        print(f"  Your steps:    {BOLD}{steps}{RESET}")
        print(f"  Optimal (par): {DIM}{optimal}{RESET}")
        print(f"  Ratio:         {BOLD}{ratio:.2f}x{RESET} par")
        print(f"  Explored:      {DIM}{explore_pct}% of landscape{RESET}")
        print()
        print(f"  Rank: {FG_CYAN}{BOLD}{rank}{RESET}")
        print(f"  {DIM}{comment}{RESET}")
        print()

        if len(state["loss_history"]) > 2:
            print(f"  {DIM}Your loss curve:{RESET}")
            summary_graph = _render_loss_graph(
                state["loss_history"], 40, 6, state["egg_steps"]
            )
            for line in summary_graph:
                print(f"  {line}")
            print()

        print(f"  {DIM}{'-' * 40}{RESET}")
        print(f"  {DIM}How you compare:{RESET}")
        for threshold, name, _ in _RANKS:
            marker = "  "
            style_l = DIM
            if name == rank:
                marker = f"{FG_CYAN}>{RESET} "
                style_l = f"{FG_CYAN}{BOLD}"
            par_val = f"<{threshold:.1f}x" if threshold < 999 else ">4.0x"
            print(
                f"  {marker}{style_l}{name:<22}{RESET}"
                f"  {DIM}{par_val}{RESET}"
            )
        print(f"  {DIM}{'-' * 40}{RESET}")
        print()
        _print_bunny()

        print(
            f"  {BOLD}Share your score:{RESET}\n"
            f"  \"I found all 5 eggs in {steps} steps "
            f"({ratio:.1f}x par) -- rank: {rank}! "
            f"Explored {explore_pct}% of the landscape. "
            f"#skore #GradientDescentEggHunt\""
        )
        print()
    else:
        print(f"  Eggs found:  {found}/{total}")
        print(f"  Steps taken: {steps}")
        print(f"  Explored:    {DIM}{explore_pct}% of landscape{RESET}")
        print(f"  {DIM}Par was {optimal} steps. Try again!{RESET}")
        print()
        if len(state["loss_history"]) > 2:
            print(f"  {DIM}Your loss curve:{RESET}")
            summary_graph = _render_loss_graph(
                state["loss_history"], 40, 6, state["egg_steps"]
            )
            for line in summary_graph:
                print(f"  {line}")
            print()
        _print_bunny_sad()


def _print_bunny():
    print(f"{FG_YELLOW}      (\\(\\     {FG_GREEN}    ___________________________")
    print(f"{FG_YELLOW}      ( -.-)    {FG_GREEN}   / Happy Easter from skore!  \\")
    print(f"{FG_YELLOW}      o_(\")(\") {FG_GREEN}   \\ pip install skore         /")
    print(f"                   {FG_GREEN}   ---------------------------{RESET}")
    print()


def _print_bunny_sad():
    print(f"{FG_YELLOW}      (\\(\\     {FG_CYAN}    ____________________________")
    print(f"{FG_YELLOW}      ( o.o)    {FG_CYAN}   / So close! Try again?       \\")
    print(f"{FG_YELLOW}      o_(\")(\") {FG_CYAN}   \\ pip install skore          /")
    print(f"                   {FG_CYAN}   ----------------------------{RESET}")
    print()


# ─── Main game loop ─────────────────────────────────────────────────────────


def _run_game():
    term_w, term_h = _get_terminal_size()
    grid_w = min(term_w - 76, 60)
    grid_w = max(20, grid_w)
    grid_h = min(term_h - 16, 28)

    shade_chars, fog_char = _pick_shading()

    loss_grid = []
    loss_min = float("inf")
    loss_max = float("-inf")
    for row in range(grid_h):
        row_vals = []
        for col in range(grid_w):
            v = _loss_fn(col, row, grid_w, grid_h)
            row_vals.append(v)
            loss_min = min(loss_min, v)
            loss_max = max(loss_max, v)
        loss_grid.append(row_vals)
    loss_range = max(loss_max - loss_min, 1e-6)

    eggs = _find_egg_positions(grid_w, grid_h, count=5)
    optimal_steps = _compute_optimal_steps(eggs, grid_w, grid_h)

    fog = [[0] * grid_w for _ in range(grid_h)]
    start_x, start_y = grid_w / 2.0, grid_h / 2.0
    initial_loss = _loss_fn(start_x, start_y, grid_w, grid_h)
    _update_fog(fog, start_x, start_y, grid_w, grid_h, 1)

    state = {
        "px": start_x,
        "py": start_y,
        "vx": 0.0,
        "vy": 0.0,
        "lr": 0.05,
        "momentum": False,
        "steps": 0,
        "found": 0,
        "eggs": eggs,
        "egg_found": [False] * len(eggs),
        "trail": [],
        "current_loss": initial_loss,
        "grad_norm": 0.0,
        "optimal_steps": optimal_steps,
        "loss_history": [initial_loss],
        "egg_steps": [],
        "fog": fog,
        "message": (
            f"Find all 5 eggs! Par (optimal solver): "
            f"{FG_YELLOW}{BOLD}{optimal_steps}{RESET} steps. Can you beat it?"
        ),
    }

    def _update_stats():
        state["current_loss"] = _loss_fn(
            state["px"], state["py"], grid_w, grid_h
        )
        gx, gy = _gradient(state["px"], state["py"], grid_w, grid_h)
        state["grad_norm"] = math.hypot(gx, gy)

    def _record_step():
        state["loss_history"].append(state["current_loss"])
        _update_fog(fog, state["px"], state["py"], grid_w, grid_h, state["steps"])

    def _check_eggs():
        for i, egg in enumerate(state["eggs"]):
            if state["egg_found"][i]:
                continue
            dist = math.hypot(state["px"] - egg["x"], state["py"] - egg["y"])
            if dist < 2.0:
                state["egg_found"][i] = True
                state["found"] += 1
                state["egg_steps"].append(state["steps"])
                loss_here = _loss_fn(egg["x"], egg["y"], grid_w, grid_h)
                if egg.get("saddle"):
                    state["message"] = (
                        f"{FG_RED}{BOLD}Saddle point egg!{RESET} "
                        f"Gradient ~0 but not a true minimum. Classic trap!"
                    )
                else:
                    remaining = len(eggs) - state["found"]
                    state["message"] = (
                        f"{FG_GREEN}{BOLD}Egg #{state['found']}!{RESET}"
                        f" Loss = {loss_here:.3f}."
                        f" {remaining} remaining."
                    )
                if state["found"] == len(state["eggs"]):
                    rank, comment, ratio = _get_rank(
                        state["steps"], state["optimal_steps"]
                    )
                    state["message"] = (
                        f"{FG_YELLOW}{BOLD}"
                        f"All 5 eggs found in {state['steps']} steps!{RESET}"
                        f"  Rank: {FG_CYAN}{BOLD}{rank}{RESET}"
                        f"  ({state['steps']}/{state['optimal_steps']}"
                        f" = {ratio:.1f}x par)"
                    )
                    state["rank"] = rank
                    state["rank_comment"] = comment
                    state["ratio"] = ratio

    def _clamp():
        state["px"] = max(0, min(grid_w - 1, state["px"]))
        state["py"] = max(0, min(grid_h - 1, state["py"]))

    def _do_move():
        _clamp()
        state["trail"].append((state["px"], state["py"]))
        state["steps"] += 1
        _update_stats()
        _record_step()
        _check_eggs()

    _update_stats()
    _hide_cursor()

    try:
        while True:
            _render(
                state, grid_w, grid_h, loss_grid, loss_min, loss_max,
                loss_range, shade_chars, fog_char
            )
            key = _getch()

            if key in ("q", "Q", "\x03"):
                break
            elif key in ("r", "R"):
                initial_loss = _loss_fn(start_x, start_y, grid_w, grid_h)
                state["px"] = start_x
                state["py"] = start_y
                state["vx"] = 0.0
                state["vy"] = 0.0
                state["steps"] = 0
                state["found"] = 0
                state["egg_found"] = [False] * len(eggs)
                state["trail"] = []
                state["momentum"] = False
                state["loss_history"] = [initial_loss]
                state["egg_steps"] = []
                state.pop("rank", None)
                state.pop("rank_comment", None)
                state.pop("ratio", None)
                for r in range(grid_h):
                    for c in range(grid_w):
                        fog[r][c] = 0
                _update_fog(fog, start_x, start_y, grid_w, grid_h, 1)
                state["message"] = (
                    f"Reset! Par: {FG_YELLOW}{optimal_steps}{RESET} steps."
                )
            elif key in ("m", "M"):
                state["momentum"] = not state["momentum"]
                state["vx"] = 0.0
                state["vy"] = 0.0
                onoff = "ON" if state["momentum"] else "OFF"
                state["message"] = f"Momentum {onoff}"
            elif key in ("+", "="):
                state["lr"] = min(0.5, state["lr"] + 0.01)
                state["message"] = f"Learning rate: {state['lr']:.3f}"
            elif key in ("-", "_"):
                state["lr"] = max(0.001, state["lr"] - 0.01)
                state["message"] = f"Learning rate: {state['lr']:.3f}"
            elif key in (" ", "\r", "\n"):
                gx, gy = _gradient(
                    state["px"], state["py"], grid_w, grid_h
                )
                if state["momentum"]:
                    state["vx"] = 0.9 * state["vx"] - state["lr"] * gx * 8
                    state["vy"] = 0.9 * state["vy"] - state["lr"] * gy * 8
                    state["px"] += state["vx"]
                    state["py"] += state["vy"]
                else:
                    state["px"] -= gx * state["lr"] * 8
                    state["py"] -= gy * state["lr"] * 8
                _do_move()
            elif key in ("UP", "w", "W"):
                state["py"] -= 1
                _do_move()
            elif key in ("DOWN", "s", "S"):
                state["py"] += 1
                _do_move()
            elif key in ("LEFT", "a", "A"):
                state["px"] -= 1
                _do_move()
            elif key in ("RIGHT", "d", "D"):
                state["px"] += 1
                _do_move()

            _update_stats()

    finally:
        _show_cursor()
        _clear_screen()
        _print_summary(state)


# ─── Public API ──────────────────────────────────────────────────────────────


def easter_egg():
    """Launch the Gradient Descent Egg Hunt!

    Find 5 hidden eggs on a loss landscape by navigating with
    arrow keys or using gradient descent steps.

    One egg is hidden at a saddle point -- watch out!
    You are scored against an optimal solver. Can you beat the machine?

    The landscape is hidden under fog of war -- you only see terrain
    you have explored. A live loss curve is displayed alongside so you
    can watch your optimization trajectory in real time.
    """
    print(f"\n{FG_YELLOW}{BOLD}  Gradient Descent Egg Hunt{RESET}")
    print(f"  {DIM}Loading loss landscape...{RESET}")
    print(f"  {DIM}Computing optimal solver baseline...{RESET}\n")
    time.sleep(0.6)
    _run_game()


if __name__ == "__main__":
    easter_egg()
