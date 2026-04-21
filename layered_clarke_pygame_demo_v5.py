#!/usr/bin/env python3
"""Interactive Pygame demo for the 10-point curved-front example.

Square canvas: 600 x 600
Left panel : decision space [-2,2]^2
Right panel: objective space

Controls
--------
SPACE : take one optimization step
A     : toggle auto-run
-     : decrease step size
+/=   : increase step size
R     : reset using current initialization mode
G     : reset with regular-grid initialization
N     : reset with random initialization
Q/ESC : quit
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

try:
    import pygame  # type: ignore
    import pygame.gfxdraw  # type: ignore
except ModuleNotFoundError:
    raise SystemExit(
        "This demo requires the 'pygame' package.\n"
        "Install it with one of:\n"
        "  python -m pip install pygame\n"
        "or\n"
        "  python -m pip install pygame-ce\n"
    )

WIDTH, HEIGHT = 600, 600
FPS = 60
DEFAULT_ALPHA = 0.005
FD_STEP = 1.0e-5
EPS_LAYER = 1.0e-3
TAU_REPULSION = 2.0e-4
SIGMA_REPULSION = 0.03
NORMALIZE_PER_POINT = True
BOX_LO = 0.0
BOX_HI = 1.0
DEFAULT_INIT_MODE = "grid"
RNG = np.random.default_rng(8)

BG = (248, 248, 251)
BLACK = (15, 15, 18)
GRAY = (150, 150, 158)
LIGHTGRAY = (226, 226, 232)
BLUE = (40, 90, 220)
PANEL_BG = (255, 255, 255)

MARGIN = 18
GAP = 18
PANEL_W = 273
PANEL_H = 273
TITLE_Y = 16
PANEL_Y = 58
INFO_Y = PANEL_Y + PANEL_H + 16

DEC_RECT = pygame.Rect(MARGIN, PANEL_Y, PANEL_W, PANEL_H)
OBJ_RECT = pygame.Rect(MARGIN + PANEL_W + GAP, PANEL_Y, PANEL_W, PANEL_H)


def F(x: np.ndarray) -> np.ndarray:
    x1, x2 = float(x[0]), float(x[1])
    f1 = 0.5 * (1.0 - (x1 - 1.0) ** 2) + 0.5 * (1.0 - (x2 - 1.0) ** 2)
    f2 = 0.5 * (1.0 - x1**2) + 0.5 * (1.0 - x2**2)
    return np.array([f1, f2], dtype=float)


def weakly_dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a >= b))


def nondomination_layers(A: np.ndarray) -> List[List[int]]:
    remaining = list(range(len(A)))
    layers: List[List[int]] = []
    while remaining:
        front: List[int] = []
        for i in remaining:
            dominated = False
            for j in remaining:
                if j != i and weakly_dominates(A[j], A[i]) and np.any(A[j] > A[i]):
                    dominated = True
                    break
            if not dominated:
                front.append(i)
        layers.append(front)
        remaining = [i for i in remaining if i not in front]
    return layers


def nondominated_points(A: np.ndarray) -> np.ndarray:
    if len(A) == 0:
        return np.empty((0, 2), dtype=float)
    return np.array(A, dtype=float)[nondomination_layers(np.array(A, dtype=float))[0]]


def hv2(points: np.ndarray) -> float:
    pts = nondominated_points(points)
    if len(pts) == 0:
        return 0.0
    xs = sorted(set([0.0] + [float(p[0]) for p in pts]))
    area = 0.0
    for a, b in zip(xs[:-1], xs[1:]):
        mid = 0.5 * (a + b)
        ys = [float(y) for x, y in pts if x >= mid]
        area += (b - a) * (max(ys) if ys else 0.0)
    return float(area)


def magnitude_dom(points: np.ndarray) -> float:
    pts = nondominated_points(points)
    if len(pts) == 0:
        return 0.0
    x = float(np.max(pts[:, 0]))
    y = float(np.max(pts[:, 1]))
    return 1.0 + 0.5 * (x + y) + 0.25 * hv2(pts)


def repulsion(A_obj: np.ndarray, sigma: float) -> float:
    val = 0.0
    for i in range(len(A_obj)):
        for j in range(i + 1, len(A_obj)):
            d2 = float(np.sum((A_obj[i] - A_obj[j]) ** 2))
            val += math.exp(-d2 / (sigma * sigma))
    return val


def layered_value(A_dec: np.ndarray, eps: float, tau: float, sigma: float) -> float:
    Y = np.array([F(x) for x in A_dec], dtype=float)
    layers = nondomination_layers(Y)
    value = 0.0
    for ell, front in enumerate(layers):
        value += (eps ** ell) * magnitude_dom(Y[front])
    value -= tau * repulsion(Y, sigma)
    return float(value)


def project_box(A: np.ndarray) -> np.ndarray:
    return np.clip(A, BOX_LO, BOX_HI)


def finite_difference_gradient(A: np.ndarray, eps: float, tau: float, sigma: float, h: float) -> np.ndarray:
    grad = np.zeros_like(A)
    for i in range(A.shape[0]):
        for j in range(2):
            E = np.zeros_like(A)
            E[i, j] = h
            plus = project_box(A + E)
            minus = project_box(A - E)
            fp = layered_value(plus, eps, tau, sigma)
            fm = layered_value(minus, eps, tau, sigma)
            grad[i, j] = (fp - fm) / (2.0 * h)
    return grad


def normalize_per_point(G: np.ndarray) -> np.ndarray:
    H = G.copy()
    for i in range(len(H)):
        nrm = float(np.linalg.norm(H[i]))
        if nrm > 1.0e-12:
            H[i] /= nrm
    return H


def pareto_front_curve(m: int = 400) -> np.ndarray:
    ts = np.linspace(0.0, 1.0, m + 1)
    return np.column_stack([2.0 * ts - ts * ts, 1.0 - ts * ts])


def efficient_set_curve(m: int = 400) -> np.ndarray:
    ts = np.linspace(0.0, 1.0, m + 1)
    return np.column_stack([ts, ts])


def grid_initial_points() -> np.ndarray:
    xs = np.linspace(BOX_LO, BOX_HI, 5)
    ys = np.linspace(0.60 * BOX_HI, -0.60 * BOX_HI, 2)
    pts = []
    for y in ys:
        for x in xs:
            pts.append((x, y))
    return np.array(pts, dtype=float)


def random_initial_points() -> np.ndarray:
    pts = []
    while len(pts) < 10:
        x = RNG.uniform(0.1, 0.9)
        y = RNG.uniform(0.1, 0.9)
        pts.append((x, y))
    return np.array(pts, dtype=float)


def make_initial_points(mode: str) -> np.ndarray:
    if mode == "random":
        return random_initial_points()
    return grid_initial_points()


@dataclass
class State:
    X: np.ndarray
    history_X: List[np.ndarray]
    history_Y: List[np.ndarray]
    step_count: int
    alpha: float
    auto_run: bool
    last_value: float
    init_mode: str


def make_initial_state(mode: str = DEFAULT_INIT_MODE) -> State:
    X = project_box(make_initial_points(mode))
    Y = np.array([F(x) for x in X], dtype=float)
    return State(
        X=X,
        history_X=[X.copy()],
        history_Y=[Y.copy()],
        step_count=0,
        alpha=DEFAULT_ALPHA,
        auto_run=False,
        last_value=layered_value(X, EPS_LAYER, TAU_REPULSION, SIGMA_REPULSION),
        init_mode=mode,
    )


def do_one_step(state: State) -> None:
    G = finite_difference_gradient(state.X, EPS_LAYER, TAU_REPULSION, SIGMA_REPULSION, FD_STEP)
    if NORMALIZE_PER_POINT:
        G = normalize_per_point(G)
    if float(np.linalg.norm(G)) < 1.0e-12:
        return
    Xnew = project_box(state.X + state.alpha * G)
    val = layered_value(Xnew, EPS_LAYER, TAU_REPULSION, SIGMA_REPULSION)
    state.X = Xnew
    state.step_count += 1
    state.last_value = val
    state.history_X.append(Xnew.copy())
    state.history_Y.append(np.array([F(x) for x in Xnew], dtype=float))


def blend(c1, c2, t: float):
    return tuple(int((1 - t) * a + t * b) for a, b in zip(c1, c2))


def layer_palette(n_layers: int) -> List[Tuple[int, int, int]]:
    # dark red -> green -> blue (lowest rank/deepest layer = blue)
    red = (155, 20, 20)
    green = (35, 135, 35)
    blue = (35, 75, 180)
    if n_layers <= 1:
        return [red]
    if n_layers == 2:
        return [red, blue]
    cols = []
    mid = max(2, n_layers // 2 + 1)
    for i in range(n_layers):
        if i <= mid - 1:
            t = i / max(1, mid - 1)
            cols.append(blend(red, green, t))
        else:
            t = (i - (mid - 1)) / max(1, n_layers - mid)
            cols.append(blend(green, blue, t))
    return cols


def main() -> int:
    pygame.init()
    pygame.display.set_caption("Layered Magnitude Clarke Demo (10-point curved front)")
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("arial", 18)
    small_font = pygame.font.SysFont("arial", 14)
    tiny_font = pygame.font.SysFont("arial", 13)

    def map_decision(p: np.ndarray) -> Tuple[int, int]:
        x, y = float(p[0]), float(p[1])
        u = (x - BOX_LO) / (BOX_HI - BOX_LO)
        v = (y - BOX_LO) / (BOX_HI - BOX_LO)
        return DEC_RECT.left + int(u * DEC_RECT.width), DEC_RECT.bottom - int(v * DEC_RECT.height)

    def map_objective(p: np.ndarray) -> Tuple[int, int]:
        x, y = float(p[0]), float(p[1])
        u = max(0.0, min(1.0, x))
        v = max(0.0, min(1.0, y))
        return OBJ_RECT.left + int(u * OBJ_RECT.width), OBJ_RECT.bottom - int(v * OBJ_RECT.height)

    def draw_axes(rect: pygame.Rect, xlab: str, ylab: str):
        pygame.draw.rect(screen, PANEL_BG, rect)
        pygame.draw.rect(screen, BLACK, rect, 1)
        for k in range(1, 5):
            x = rect.left + int(k * rect.width / 5)
            y = rect.top + int(k * rect.height / 5)
            pygame.draw.line(screen, LIGHTGRAY, (x, rect.top), (x, rect.bottom), 1)
            pygame.draw.line(screen, LIGHTGRAY, (rect.left, y), (rect.right, y), 1)
        screen.blit(font.render(xlab, True, BLACK), (rect.centerx - 10, rect.bottom + 4))
        screen.blit(font.render(ylab, True, BLACK), (rect.left - 18, rect.top - 2))

    def draw_polyline(points: np.ndarray, mapper, color, width=2, aa=True):
        if len(points) >= 2:
            pts = [mapper(p) for p in points]
            if aa:
                try:
                    pygame.draw.aalines(screen, color, False, pts)
                except Exception:
                    pygame.draw.lines(screen, color, False, pts, width)
            pygame.draw.lines(screen, color, False, pts, width)

    def draw_history(history: List[np.ndarray], mapper):
        if not history:
            return
        m = history[0].shape[0]
        for i in range(m):
            pts = [mapper(H[i]) for H in history]
            if len(pts) >= 2:
                try:
                    pygame.draw.aalines(screen, (165, 165, 170), False, pts)
                except Exception:
                    pass
                pygame.draw.lines(screen, (178, 178, 184), False, pts, 2)

    def draw_points_by_layer(points_dec: np.ndarray, points_obj: np.ndarray, mapper_dec, mapper_obj):
        layers = nondomination_layers(points_obj)
        palette = layer_palette(len(layers))
        for rank, idxs in enumerate(layers):
            col = palette[rank]
            for idx in idxs:
                for mapper, p in ((mapper_dec, points_dec[idx]), (mapper_obj, points_obj[idx])):
                    x, y = mapper(p)
                    pygame.gfxdraw.filled_circle(screen, x, y, 5, col)
                    pygame.gfxdraw.aacircle(screen, x, y, 5, col)
                    pygame.gfxdraw.aacircle(screen, x, y, 6, BLACK)
        return layers, palette

    def draw_points(points: np.ndarray, mapper, color, radius=4):
        for p in points:
            x, y = mapper(p)
            pygame.gfxdraw.filled_circle(screen, x, y, radius, color)
            pygame.gfxdraw.aacircle(screen, x, y, radius, color)

    def draw_scene(state: State):
        screen.fill(BG)
        screen.blit(font.render("Layered magnitude Clarke demo: 10-point curved-front example", True, BLACK), (MARGIN, TITLE_Y))

        draw_axes(DEC_RECT, "x1", "x2")
        draw_axes(OBJ_RECT, "F1", "F2")
        draw_polyline(efficient_set_curve(), map_decision, BLUE, width=3)
        draw_polyline(pareto_front_curve(), map_objective, BLUE, width=3)
        screen.blit(small_font.render("decision space", True, BLACK), (DEC_RECT.left + 8, DEC_RECT.top + 6))
        screen.blit(small_font.render("objective space", True, BLACK), (OBJ_RECT.left + 8, OBJ_RECT.top + 6))
        screen.blit(tiny_font.render("efficient set", True, BLUE), (DEC_RECT.right - 82, DEC_RECT.top + 7))
        screen.blit(tiny_font.render("Pareto front", True, BLUE), (OBJ_RECT.right - 82, OBJ_RECT.top + 7))

        draw_history(state.history_X, map_decision)
        draw_history(state.history_Y, map_objective)

        initX, initY = state.history_X[0], state.history_Y[0]
        curX = state.X
        curY = np.array([F(x) for x in curX], dtype=float)
        draw_points(initX, map_decision, (170, 170, 176), radius=3)
        draw_points(initY, map_objective, (170, 170, 176), radius=3)
        layers, palette = draw_points_by_layer(curX, curY, map_decision, map_objective)

        # info / controls below
        mode = "ON" if state.auto_run else "OFF"
        info1 = f"steps={state.step_count}   alpha={state.alpha:.4f}   auto={mode}   init={state.init_mode}"
        info2 = f"value={state.last_value:.6f}   normalize_per_point={NORMALIZE_PER_POINT}"
        controls1 = "SPACE step   A auto   - smaller step   +/= larger step   R reset current"
        controls2 = "G grid reset   N random reset   Q/ESC quit"
        legend_y = INFO_Y
        screen.blit(small_font.render(info1, True, BLACK), (MARGIN, legend_y))
        screen.blit(small_font.render(info2, True, BLACK), (MARGIN, legend_y + 20))
        screen.blit(small_font.render(controls1, True, BLACK), (MARGIN, legend_y + 46))
        screen.blit(small_font.render(controls2, True, BLACK), (MARGIN, legend_y + 66))
        # layer legend
        lx = MARGIN
        ly = legend_y + 96
        for i, col in enumerate(palette[:8], start=1):
            pygame.draw.rect(screen, col, pygame.Rect(lx, ly, 14, 14))
            pygame.draw.rect(screen, BLACK, pygame.Rect(lx, ly, 14, 14), 1)
            screen.blit(tiny_font.render(f"layer {i}", True, BLACK), (lx + 20, ly - 1))
            lx += 76

        pygame.display.flip()

    state = make_initial_state(DEFAULT_INIT_MODE)
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return 0
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    pygame.quit()
                    return 0
                elif event.key == pygame.K_SPACE:
                    do_one_step(state)
                elif event.key == pygame.K_a:
                    state.auto_run = not state.auto_run
                elif event.key == pygame.K_r:
                    state = make_initial_state(state.init_mode)
                elif event.key == pygame.K_g:
                    state = make_initial_state("grid")
                elif event.key == pygame.K_n:
                    state = make_initial_state("random")
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    state.alpha *= 0.8
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    state.alpha *= 1.25
        if state.auto_run:
            do_one_step(state)
        draw_scene(state)
        clock.tick(FPS)


if __name__ == "__main__":
    raise SystemExit(main())
