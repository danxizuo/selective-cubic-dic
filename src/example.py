"""Reproduce the 0° band result in Table 1 on 32 textures at two noise levels."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, spline_filter
from tracker import Tracker

HEIGHT, WIDTH = 261, 361


def displacement(x, y, offset):
    x = x - (WIDTH - 1) / 2
    y = y - (HEIGHT - 1) / 2
    z = np.tanh((x - offset) / 11)
    slope = (1 - z * z) / 11
    u = .37 + .001 * x + .003 * y + .72 * z
    v = -.26 - .002 * x - .0004 * y - .22 * z
    return u, v, .001 + .72 * slope, -.002 - .22 * slope


def render(coeff, offset=None):
    """Integrate four intensity samples per pixel after inverse mapping."""
    row, col = np.indices((HEIGHT, WIDTH), dtype=float)
    image = np.zeros_like(row)
    for i, j in ((-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25)):
        tx, ty = col + i, row + j
        x, y = tx.copy(), ty.copy()
        if offset is not None:
            for _ in range(6):
                u, v, ux, vx = displacement(x, y, offset)
                rx, ry = x + u - tx, y + v - ty
                det = (1 + ux) * .9996 - vx * .003
                x -= (rx * .9996 - .003 * ry) / det
                y -= (ry * (1 + ux) - vx * rx) / det
            if max(np.max(abs(rx)), np.max(abs(ry))) > 1e-8:
                raise RuntimeError('Inverse mapping did not converge')
        image += map_coordinates(coeff, [4 * y + 1.5, 4 * x + 1.5], order=5,
                                 mode='reflect', prefilter=False) / 4
    return image


def image_pairs(x, y):
    for seed in range(31001, 31033):
        rng = np.random.default_rng(seed)
        offset = rng.uniform(-np.pi, np.pi) * 5 / np.pi
        blur = rng.uniform(1.10, 2.05)
        dots = rng.poisson(.036, (4 * HEIGHT, 4 * WIDTH)).astype(float)
        field = gaussian_filter(dots, blur * 4, mode='reflect')
        texture = .5 - .32 * np.tanh((field - field.mean()) / field.std())
        coeff = spline_filter(texture, order=5, mode='reflect')
        images = render(coeff), render(coeff, offset)
        truth = displacement(x, y, offset)[2]
        for noise in (1, 4):
            rng = np.random.default_rng([seed, 123])
            f, g = [np.clip(np.rint(255 * im + noise * rng.standard_normal(im.shape)), 0, 255)
                    for im in images]
            yield seed, noise, f / 255, g / 255, truth


def run():
    x, y = np.meshgrid(np.arange(30, WIDTH - 30, 10), np.arange(30, HEIGHT - 30, 10))
    x, y = x.ravel(), y.ravel()
    inside = (x > x.min()) & (x < x.max()) & (y > y.min()) & (y < y.max())
    start = np.zeros((x.size, 2))
    for seed, noise, f, g, truth in image_pairs(x, y):
        errors = []
        for mode in ('field', 'selected', 'dense'):
            with Tracker(f, x, y, mode) as solver:
                result = solver.frame(g, start)
                if result['status'].any():
                    raise RuntimeError(f'Fit failed for {seed}, noise {noise}, mode {mode}')
                if mode == 'selected':
                    fraction = result['selected'].mean()
                error = result['out'][inside] - truth[inside]
                errors.append(np.sqrt(np.mean(error ** 2)) * 1e6)
        yield seed, noise, *errors, fraction


if __name__ == '__main__':
    values = np.array(list(run()))
    grid, selective, dense, fraction = values[:, 2:].mean(axis=0)
    print(f'Mean axial strain RMSE (microstrain) over {len(values)} pairs')
    print(f'Grid {grid:.1f}   Selective {selective:.1f}   Dense {dense:.1f}')
    print(f'Selected points {fraction:.2%}')
