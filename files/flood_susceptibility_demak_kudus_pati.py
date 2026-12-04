import os, json, time, zipfile, urllib.request, datetime as dt
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle, Polygon as MPoly
from matplotlib.collections import LineCollection
import matplotlib.patheffects as pe
import os, urllib.request
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.transforms as mtransforms
from matplotlib.patches import Rectangle, Circle, Polygon as MPoly
from matplotlib.lines import Line2D
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from matplotlib.collections import LineCollection

SH_URL = 'https://github.com/google/fonts/raw/main/ofl/'
SH_FILES = {'tinos/Tinos-Regular.ttf': None, 'tinos/Tinos-Bold.ttf': None, 'tinos/Tinos-Italic.ttf': None,
            'arimo/Arimo%5Bwght%5D.ttf': 'Arimo-Regular.ttf'}
SERIF, SANS = 'Tinos', 'Arimo'
PAGE_W, PAGE_H = 297.0, 210.0
OUTER = (0.8, 0.8, 295.4, 208.4)
PANEL = (2.4, 3.4, 221.2, 203.2)
FRAME = (6.2, 8.1, 213.6, 193.6)
RX0, RX1 = 227.6, 293.6
RTOP, RBOT = 205.2, 4.2
BLACK = '#111111'
GREY_TXT = '#3a3a3a'
INSET_SEA = '#dcebf3'
INSET_LAND = '#f1efe9'
INSET_EDGE = '#8a8a8a'
HILITE = '#f2c879'
BOX_RED = '#d7191c'


def sheet_fonts(folder='fonts', source=None):
    from fontTools.ttLib import TTFont
    from fontTools.varLib import instancer
    os.makedirs(folder, exist_ok=True)
    for rel, out_name in SH_FILES.items():
        plain = rel.replace('%5B', '[').replace('%5D', ']')
        out = os.path.join(folder, out_name or plain.split('/')[-1])
        if not os.path.exists(out):
            if source:
                src = os.path.join(source, plain)
            else:
                src = os.path.join(folder, 'src_' + plain.split('/')[-1])
                if not os.path.exists(src):
                    urllib.request.urlretrieve(SH_URL + rel, src)
            if out_name:
                st = instancer.instantiateVariableFont(TTFont(src), {'wght': 400})
                st.save(out)
            else:
                TTFont(src).save(out)
        fm.fontManager.addfont(out)
    return SERIF, SANS


def geo_m(lat0):
    a, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    s = np.sin(np.radians(lat0))
    w = 1 - e2 * s * s
    return a / np.sqrt(w) * np.cos(np.radians(lat0)) * np.pi / 180, a * (1 - e2) / w ** 1.5 * np.pi / 180


def text_w(s, size, family=SERIF, weight='normal', style='normal'):
    if not s:
        return 0.0
    tp = TextPath((0, 0), s.replace(' ', ' '), size=size, prop=FontProperties(family=family, weight=weight, style=style))
    return tp.get_extents().x1 * 25.4 / 72


def wrap(s, width, size, family=SERIF, weight='normal', style='normal'):
    lines = []
    for para in s.split('\n'):
        cur = ''
        for word in para.split(' '):
            trial = (cur + ' ' + word) if cur else word
            if cur and text_w(trial, size, family, weight, style) > width:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        lines.append(cur)
    return lines


def dm(v, axis, step):
    hemi = ('E' if v >= 0 else 'W') if axis == 'x' else ('N' if v > 0 else ('S' if v < 0 else ''))
    a = abs(v)
    d = int(np.floor(a + 1e-9))
    mins = (a - d) * 60
    m = int(round(mins))
    sec = int(round((mins - np.floor(mins + 1e-9)) * 60))
    if m == 60:
        d, m = d + 1, 0
    if step >= 1 - 1e-9:
        return f'{d}°{hemi}'
    if abs(step * 60 - round(step * 60)) < 1e-6:
        return f'{d}°{m:02d}′{hemi}'
    return f'{d}°{int(np.floor(mins + 1e-9)):02d}′{sec:02d}″{hemi}'


class Sheet:
    def __init__(self, dpi=300):
        self.fig = plt.figure(figsize=(PAGE_W / 25.4, PAGE_H / 25.4), dpi=dpi, facecolor='white')
        self.T = mtransforms.Affine2D().scale(1 / 25.4) + self.fig.dpi_scale_trans
        self.dpi = dpi
        for (x, y, w, h), lw in ((OUTER, 0.6), (PANEL, 0.6)):
            self.box(x, y, w, h, lw=lw)
        self.y = RTOP
        self.bottom_used = RBOT
        self.overflow = []

    def box(self, x, y, w, h, fc='none', ec=BLACK, lw=0.6, z=5, **kw):
        p = Rectangle((x, y), w, h, transform=self.T, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z, **kw)
        self.fig.add_artist(p)
        return p

    def text(self, x, y, s, size=7, family=SERIF, weight='normal', style='normal', color=BLACK, ha='left', va='baseline', **kw):
        return self.fig.text(x, y, s, transform=self.T, fontsize=size, fontfamily=family, fontweight=weight, fontstyle=style,
                             color=color, ha=ha, va=va, **kw)

    def line(self, xs, ys, color=BLACK, lw=0.6, **kw):
        ln = Line2D(xs, ys, transform=self.T, color=color, linewidth=lw, **kw)
        self.fig.add_artist(ln)
        return ln

    def axes_mm(self, x, y, w, h, z=1):
        ax = self.fig.add_axes([x / PAGE_W, y / PAGE_H, w / PAGE_W, h / PAGE_H], zorder=z)
        return ax

    def main_map(self, lon_c, lat_c, scale, sea):
        x, y, w, h = FRAME
        mx, my = geo_m(lat_c)
        hx = w / 1000 * scale / mx / 2
        hy = h / 1000 * scale / my / 2
        ax = self.axes_mm(x, y, w, h)
        ax.set_xlim(lon_c - hx, lon_c + hx)
        ax.set_ylim(lat_c - hy, lat_c + hy)
        ax.set_aspect('auto')
        ax.set_facecolor(sea)
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)
        self.box(x, y, w, h, lw=1.0, z=6)
        self.ax, self.scale, self.lat_c = ax, scale, lat_c
        self.ext = (lon_c - hx, lon_c + hx, lat_c - hy, lat_c + hy)
        return ax

    def to_mm(self, lon, lat):
        x, y, w, h = FRAME
        x0, x1, y0, y1 = self.ext
        return x + (np.asarray(lon) - x0) / (x1 - x0) * w, y + (np.asarray(lat) - y0) / (y1 - y0) * h

    def to_geo(self, xm, ym):
        x, y, w, h = FRAME
        x0, x1, y0, y1 = self.ext
        return x0 + (np.asarray(xm) - x) / w * (x1 - x0), y0 + (np.asarray(ym) - y) / h * (y1 - y0)

    def graticule(self, step, size=6.4, color='#4d4d4d', lw=0.35):
        x, y, w, h = FRAME
        x0, x1, y0, y1 = self.ext
        xs = np.arange(np.ceil(x0 / step - 1e-9) * step, x1 + 1e-9, step)
        ys = np.arange(np.ceil(y0 / step - 1e-9) * step, y1 + 1e-9, step)
        for v in xs:
            self.ax.plot([v, v], [y0, y1], color=color, lw=lw, zorder=40, solid_capstyle='butt')
            xm, _ = self.to_mm(v, y0)
            lab = dm(v, 'x', step)
            half = text_w(lab, size, SANS) / 2
            if xm - x < half + 2.5 or x + w - xm < half + 2.5:
                continue
            self.text(xm, y + h + 1.15, lab, size=size, family=SANS, ha='center', va='bottom')
            self.text(xm, y - 1.15, lab, size=size, family=SANS, ha='center', va='top')
        for v in ys:
            self.ax.plot([x0, x1], [v, v], color=color, lw=lw, zorder=40, solid_capstyle='butt')
            _, ym = self.to_mm(x0, v)
            lab = dm(v, 'y', step)
            half = text_w(lab, size, SANS) / 2
            if ym - y < half + 2.5 or y + h - ym < half + 2.5:
                continue
            self.text(x - 1.15, ym, lab, size=size, family=SANS, ha='center', va='bottom', rotation=90, rotation_mode='anchor')
            self.text(x + w + 1.15, ym, lab, size=size, family=SANS, ha='center', va='top', rotation=90, rotation_mode='anchor')
        return xs, ys

    def north(self, cx, cy, r=5.2):
        self.fig.add_artist(Circle((cx, cy), r, transform=self.T, facecolor='white', edgecolor=BLACK, linewidth=0.9, zorder=50))
        tip, base, notch, half = cy + 0.86 * r, cy - 0.66 * r, cy - 0.30 * r, 0.36 * r
        self.fig.add_artist(MPoly([[cx, tip], [cx - half, base], [cx, notch]], closed=True, transform=self.T,
                                  facecolor=BLACK, edgecolor=BLACK, linewidth=0.6, zorder=51))
        self.fig.add_artist(MPoly([[cx, tip], [cx + half, base], [cx, notch]], closed=True, transform=self.T,
                                  facecolor='white', edgecolor=BLACK, linewidth=0.6, zorder=51))
        self.text(cx, cy + r + 1.0, 'N', size=11, ha='center', va='bottom', zorder=52)

    def scalebar(self, x, y, ticks, unit='Kilometers', size=7.6, bh=1.1):
        per = 1e6 / self.scale
        half = ticks[-2]
        sub = [half * i / 4 for i in range(5)] + [ticks[-1]]
        for i in range(len(sub) - 1):
            a, b = x + sub[i] * per, x + sub[i + 1] * per
            top_black = i % 2 == 0
            self.box(a, y + bh, b - a, bh, fc=BLACK if top_black else 'white', lw=0.6, z=50)
            self.box(a, y, b - a, bh, fc='white' if top_black else BLACK, lw=0.6, z=50)
        for v in ticks:
            self.text(x + v * per, y + 2 * bh + 0.9, f'{v:g}', size=size, family=SANS, ha='center', va='bottom', zorder=52)
        self.text(x + ticks[-1] * per + 2.0, y + bh, unit, size=size, family=SANS, ha='left', va='center', zorder=52)
        return ticks[-1] * per

    def scale_block(self, cx, y, ticks, north=True):
        per = 1e6 / self.scale
        L = ticks[-1] * per
        unit_w = text_w('Kilometers', 7.6, SANS) + 2.0
        x0 = cx - (L + unit_w) / 2
        self.text(x0 + L / 2, y, f'SCALE 1:{self.scale:,.0f}', size=10.5, ha='center', va='bottom', zorder=52)
        self.scalebar(x0, y + 6.2, ticks)
        if north:
            self.north(x0 + L / 2, y + 22.0)
        return x0, x0 + L + unit_w, y, y + 30.0

    def title(self, lines, size=12.6, lead=1.22):
        dy = size * lead * 25.4 / 72
        for i, s in enumerate(lines):
            self.text(RX0, self.y - size * 0.72 * 25.4 / 72 - i * dy, s, size=size)
        self.y -= size * 0.72 * 25.4 / 72 + (len(lines) - 1) * dy + 1.0

    def gap(self, mm):
        self.y -= mm

    def heading(self, s, size=10.5, weight='bold', after=1.6):
        hh = size * 0.72 * 25.4 / 72
        self.text(RX0, self.y - hh, s, size=size, weight=weight)
        self.y -= hh + after

    def info(self, rows, size=6.6, label_w=17.5, lead=1.32, after=1.4):
        lh = size * lead * 25.4 / 72
        cap = size * 0.72 * 25.4 / 72
        vx = RX0 + label_w + 2.2
        for label, values in rows:
            self.text(RX0, self.y - cap, label, size=size)
            self.text(RX0 + label_w, self.y - cap, ':', size=size)
            numbered = len(values) > 1
            for k, v in enumerate(values):
                pre = f'{k + 1}.' if numbered else ''
                indent = text_w(f'{len(values)}.', size) + 1.0 if numbered else 0
                lines = wrap(v, RX1 - vx - indent, size)
                for j, ln in enumerate(lines):
                    if j == 0 and pre:
                        self.text(vx, self.y - cap, pre, size=size)
                    self.text(vx + indent, self.y - cap, ln, size=size)
                    self.y -= lh
            self.y -= after
        self.y += after * 0.4

    def swatch(self, x, y, kind, style, w=6.4, h=3.0):
        if kind == 'fill':
            self.box(x, y - h, w, h, fc=style.get('fc'), ec=style.get('ec', '#6e6e6e'), lw=style.get('lw', 0.35), z=8,
                     hatch=style.get('hatch'))
        elif kind == 'line':
            if style.get('bg'):
                self.box(x, y - h, w, h, fc=style['bg'], ec='none', lw=0, z=8)
            self.line([x + 0.3, x + w - 0.3], [y - h / 2, y - h / 2], color=style.get('color', BLACK), lw=style.get('lw', 0.8),
                      linestyle=style.get('ls', '-'), zorder=9, solid_capstyle='butt', dash_capstyle='butt')
        elif kind == 'cap':
            self.fig.add_artist(Line2D([x + w / 2], [y - h / 2], transform=self.T, marker='o', ms=6.2, mfc='white', mec=BLACK, mew=0.8, zorder=9))
            self.fig.add_artist(Line2D([x + w / 2], [y - h / 2], transform=self.T, marker='o', ms=1.9, mfc=BLACK, mec=BLACK, mew=0, zorder=10))

    def legend(self, items, cols=2, size=6.7, sw=6.0, sh=2.9, gap=1.6, col_gap=2.6, vpad=1.3, widths=None):
        widths = widths or [(RX1 - RX0 + col_gap) / cols] * cols
        per = int(np.ceil(len(items) / cols))
        lh = size * 1.15 * 25.4 / 72
        used = []
        x = RX0
        for c in range(cols):
            yy = self.y
            for kind, style, label in items[c * per:(c + 1) * per]:
                lines = wrap(label, widths[c] - sw - gap - col_gap, size)[:3]
                hi = max(sh, len(lines) * lh)
                self.swatch(x, yy - (hi - sh) / 2, kind, style, sw, sh)
                for j, ln in enumerate(lines):
                    ty = yy - hi / 2 + (len(lines) - 1) * lh / 2 - j * lh
                    self.text(x + sw + gap, ty, ln, size=size, va='center_baseline')
                yy -= hi + vpad
            used.append(self.y - yy)
            x += widths[c]
        self.y -= max(used) - vpad + 1.0

    def table(self, header, rows, widths, size=6.4, row=3.1, aligns=None):
        aligns = aligns or ['left'] + ['right'] * (len(header) - 1)
        x = RX0
        xs = [x]
        for wd in widths[:-1]:
            xs.append(xs[-1] + wd)
        def put(vals, yy, weight='normal'):
            for v, x0, wd, al in zip(vals, xs, widths, aligns):
                tx = x0 if al == 'left' else x0 + wd
                self.text(tx, yy, v, size=size, weight=weight, ha=al, va='baseline')
        self.line([RX0, RX0 + sum(widths)], [self.y, self.y], lw=0.5)
        put(header, self.y - row + 0.75, 'bold')
        self.y -= row
        self.line([RX0, RX0 + sum(widths)], [self.y - 0.15, self.y - 0.15], lw=0.35)
        for k, r in enumerate(rows):
            put(r, self.y - row + 0.75, 'bold' if k == len(rows) - 1 and r[0].lower().startswith('total') else 'normal')
            self.y -= row
        self.line([RX0, RX0 + sum(widths)], [self.y - 0.15, self.y - 0.15], lw=0.5)
        self.y -= 1.0

    def notes(self, text, size=6.1, lead=1.3, title='Notes'):
        lh = size * lead * 25.4 / 72
        lines = wrap(text, RX1 - RX0, size)
        top = RBOT + len(lines) * lh + size * 0.72 * 25.4 / 72 + 2.6
        if top > self.y:
            self.overflow.append(f'notes block overlaps the legend by {top - self.y:.1f} mm')
        self.line([RX0, RX1], [top, top], lw=0.35, color='#7a7a7a')
        yy = top - 1.2 - size * 0.72 * 25.4 / 72
        self.text(RX0, yy, title, size=size + 0.6, weight='bold')
        yy -= lh + 0.3
        for ln in lines:
            self.text(RX0, yy, ln, size=size, color=GREY_TXT)
            yy -= lh
        return top

    def inset(self, rect, center, lon_span, step, draw, labels=True, size=4.6):
        x, y, w, h = rect
        mx, my = geo_m(center[1])
        lat_span = lon_span * (h / w) * (mx / my)
        x0, x1 = center[0] - lon_span / 2, center[0] + lon_span / 2
        y0, y1 = center[1] - lat_span / 2, center[1] + lat_span / 2
        ax = self.axes_mm(x, y, w, h, z=2)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect('auto')
        ax.set_facecolor(INSET_SEA)
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)
        draw(ax)
        self.box(x, y, w, h, lw=0.8, z=6)
        if labels:
            xs = np.arange(np.ceil(x0 / step - 1e-9) * step, x1 + 1e-9, step)
            ys = np.arange(np.ceil(y0 / step - 1e-9) * step, y1 + 1e-9, step)
            for v in xs:
                ax.plot([v, v], [y0, y1], color='#5a5a5a', lw=0.3, zorder=30)
                xm = x + (v - x0) / (x1 - x0) * w
                if 2.0 < xm - x < w - 2.0:
                    self.text(xm, y + h + 0.6, dm(v, 'x', step), size=size, family=SANS, ha='center', va='bottom')
                    self.text(xm, y - 0.6, dm(v, 'x', step), size=size, family=SANS, ha='center', va='top')
            for v in ys:
                ax.plot([x0, x1], [v, v], color='#5a5a5a', lw=0.3, zorder=30)
                ym = y + (v - y0) / (y1 - y0) * h
                if 2.0 < ym - y < h - 2.0:
                    self.text(x - 0.6, ym, dm(v, 'y', step), size=size, family=SANS, ha='right', va='center', rotation=90, rotation_mode='anchor')
                    self.text(x + w + 0.6, ym, dm(v, 'y', step), size=size, family=SANS, ha='left', va='center', rotation=90, rotation_mode='anchor')
        return ax, (x0, x1, y0, y1)

    def insets(self, draw1, draw2, h=33.0, gap=4.6):
        w = (RX1 - RX0 - gap - 3.0) / 2
        top = self.y - 3.0
        r1 = (RX0 + 2.0, top - h, w, h)
        r2 = (RX0 + 2.0 + w + gap, top - h, w, h)
        draw1(self, r1)
        draw2(self, r2)
        self.y = top - h - 3.6

    def save(self, out):
        if self.overflow:
            print('layout warning:', '; '.join(self.overflow))
        self.fig.savefig(out, dpi=self.dpi, facecolor='white')
        plt.close(self.fig)
        return out


def simplify(r, tol):
    r = np.asarray(r, float)
    if len(r) < 8:
        return r
    q = np.round(r / tol)
    keep = np.r_[True, np.any(q[1:] != q[:-1], axis=1)]
    out = q[keep] * tol
    if len(out) < 4:
        return None
    return out


def fill_rings(ax, rings, fc, ec='none', lw=0.3, z=2, **kw):
    for r in rings:
        if len(r) > 2:
            ax.add_patch(MPoly(np.asarray(r), closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z, **kw))


def line_rings(ax, rings, **kw):
    ax.add_collection(LineCollection([np.asarray(r) for r in rings if len(r) > 2], **kw))


def red_box(ax, ext, lw=0.9):
    x0, x1, y0, y1 = ext
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor='none', edgecolor=BOX_RED, linewidth=lw, zorder=35))


def free_spot(occupied, candidates, size_mm, sheet):
    best = None
    for cx, cy in candidates:
        xs = np.linspace(cx - size_mm[0] / 2, cx + size_mm[0] / 2, 9)
        ys = np.linspace(cy, cy + size_mm[1], 9)
        X, Y = np.meshgrid(xs, ys)
        lon, lat = sheet.to_geo(X.ravel(), Y.ravel())
        hit = occupied(lon, lat).mean()
        if best is None or hit < best[0] - 1e-9:
            best = (hit, (cx, cy))
        if hit == 0:
            break
    return best[1], best[0]


def fit_label(sh, mask, mlon, mlat, w_mm, h_mm, avoid=None, need=0.9, top=600, pad=1.5):
    from scipy.ndimage import distance_transform_edt
    if not mask.any():
        return None
    d = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    flat = d.ravel()
    order = np.argsort(flat)[::-1][:top]
    fx, fy, fw, fh = FRAME
    dx, dy = mlon[1] - mlon[0], mlat[0] - mlat[1]
    for idx in order:
        if flat[idx] <= 0:
            break
        i, j = np.unravel_index(idx, d.shape)
        xm, ym = sh.to_mm(mlon[j], mlat[i])
        if xm - w_mm / 2 < fx + pad or xm + w_mm / 2 > fx + fw - pad or ym - h_mm / 2 < fy + pad or ym + h_mm / 2 > fy + fh - pad:
            continue
        X, Y = np.meshgrid(np.linspace(xm - w_mm / 2, xm + w_mm / 2, 11), np.linspace(ym - h_mm / 2, ym + h_mm / 2, 3))
        lo, la = sh.to_geo(X.ravel(), Y.ravel())
        jj = np.round((lo - mlon[0]) / dx).astype(int)
        ii = np.round((mlat[0] - la) / dy).astype(int)
        ok = (jj >= 0) & (jj < mask.shape[1]) & (ii >= 0) & (ii < mask.shape[0])
        inside = np.zeros(len(lo), bool)
        inside[ok] = mask[ii[ok], jj[ok]]
        if inside.mean() < need:
            continue
        if avoid is not None and avoid[ii[ok], jj[ok]].any():
            continue
        return float(mlon[j]), float(mlat[i])
    return None


def label_h(size):
    return size * 0.3528 * 0.8


class LabelBoard:
    def __init__(self, sh):
        self.sh = sh
        self.boxes = []

    def add(self, lon, lat, w, h, pad=0.8):
        xm, ym = self.sh.to_mm(lon, lat)
        self.boxes.append((xm - w / 2 - pad, xm + w / 2 + pad, ym - h / 2 - pad, ym + h / 2 + pad))

    def add_mm(self, x0, x1, y0, y1):
        self.boxes.append((x0, x1, y0, y1))

    def mask(self, lon, lat):
        X, Y = np.meshgrid(lon, lat)
        xm, ym = self.sh.to_mm(X, Y)
        m = np.zeros(X.shape, bool)
        for x0, x1, y0, y1 in self.boxes:
            m |= (xm > x0) & (xm < x1) & (ym > y0) & (ym < y1)
        return m

    def place(self, ax, mask, lon, lat, text, size, need=1.0, pad_cells=2, **kw):
        rs, cs = np.nonzero(mask)
        if not len(rs):
            return None
        r0, r1 = max(rs.min() - pad_cells, 0), min(rs.max() + pad_cells + 1, mask.shape[0])
        c0, c1 = max(cs.min() - pad_cells, 0), min(cs.max() + pad_cells + 1, mask.shape[1])
        sub, slon, slat = mask[r0:r1, c0:c1], lon[c0:c1], lat[r0:r1]
        w = text_w(text, size, kw.get('fontfamily', SERIF), kw.get('fontweight', 'normal'), kw.get('fontstyle', 'normal')) + 1.0
        h = label_h(size) + 0.8
        pos = fit_label(self.sh, sub, slon, slat, w, h, avoid=self.mask(slon, slat), need=need)
        if pos is None:
            return None
        ax.text(pos[0], pos[1], text, ha='center', va='center', fontsize=size, **kw)
        self.add(pos[0], pos[1], w, h)
        return pos



PROJECT = 'YOUR_EE_PROJECT'
KABS = {'3321': 'Demak', '3319': 'Kudus', '3318': 'Pati'}
ORDER = ['3321', '3319', '3318']
AREA_NAME = 'Demak, Kudus and Pati'
W, S, E, N = 110.45, -7.15, 111.28, -6.40
STEP = 0.0005
FINE = 0.00025
TILE = 500
EVENTS = {'A': ('2024-02-04', '2024-03-31', 'February–March 2024'),
          'B': ('2026-01-08', '2026-02-10', 'January 2026')}
BASE_YEARS = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2025]
Z_MAX, VV_MAX, VH_MAX = -2.5, -15.0, -20.0
SLOPE_MAX, HAND_MAX, PERM, MIN_BASE = 5.0, 20.0, 75, 6
S2_GAP_DAYS, CLEAR_CS = 2, 0.65
S1 = 'COPERNICUS/S1_GRD'
S2C = 'COPERNICUS/S2_SR_HARMONIZED'
CSP = 'GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED'
DEM = 'NASA/NASADEM_HGT/001'
MERIT = 'MERIT/Hydro/v1_0_1'
GSW = 'JRC/GSW1_4/GlobalSurfaceWater'
WORLDCOVER = 'ESA/WorldCover/v200'
WORLDPOP = 'WorldPop/GP/100m/pop'
WORLDPOP_NEW = 'WorldPop/GP/100m/R2025A/v1/pop'
CHIRPS = 'UCSB-CHG/CHIRPS/DAILY'
REPORTED = {
    'A': {'3321': ['DEMAK', 'KARANGTENGAH', 'SAYUNG', 'MRANGGEN', 'WONOSALAM', 'KARANGANYAR', 'KARANGAWEN', 'KEBONAGUNG', 'GUNTUR', 'DEMPET', 'GAJAH'],
          '3319': ['KALIWUNGU', 'MEJOBO', 'JEKULO', 'JATI', 'UNDAAN']},
    'B': {'3319': ['KALIWUNGU', 'JEKULO', 'MEJOBO', 'UNDAAN', 'BAE', 'GEBOG', 'JATI', 'KOTA KUDUS'],
          '3318': ['PATI', 'WEDARIJAKSA', 'MARGOYOSO', 'TAYU', 'DUKUHSETI', 'TLOGOWUNGU', 'MARGOREJO', 'TAMBAKROMO', 'GABUS', 'WINONG',
                   'BATANGAN', 'JUWANA', 'PUCAKWANGI', 'JAKENAN', 'SUKOLILO', 'KAYEN']}}
REPORT_SOURCES = ('Districts named as flooded: Demak, Tempo English 18 March 2024; Kudus 2024, detik.com 17 March 2024; '
                  'Kudus 2026, Metro TV 13 and 15 January 2026; Pati 2026, Metro TV 13 January 2026 and Republika 26 January 2026.')
KAB_URL = 'https://github.com/Alf-Anas/batas-administrasi-indonesia/raw/master/2020/Batas%20Kabupaten%20SHP.zip'
KEC_URL = 'https://github.com/Alf-Anas/batas-administrasi-indonesia/raw/master/2020/Batas%20Kecamatan%20SHP.zip'
NE_URL = 'https://github.com/nvkelso/natural-earth-vector/raw/master/geojson/ne_50m_admin_0_countries.geojson'
FONT_URL = 'https://github.com/google/fonts/raw/main/ofl/'
M_DEG = 111320.0
POP_NEW = True

FEATURES = [('hand', 'Height above nearest drainage', 'm'),
            ('elev', 'Elevation', 'm'),
            ('slope', 'Slope', 'degrees'),
            ('d_river', 'Distance to river', 'km'),
            ('upa', 'Upstream drainage area', 'log10 km²'),
            ('gsw', 'Surface water occurrence, 1984–2021', '%'),
            ('crop', 'Cropland share', '%'),
            ('built', 'Built-up share', '%'),
            ('tree', 'Tree cover share', '%')]
FNAMES = [f[0] for f in FEATURES]
MONO = {'hand': -1, 'elev': -1, 'slope': -1, 'd_river': -1, 'upa': 1, 'gsw': 1, 'crop': 0, 'built': 0, 'tree': 0}
SHORT = {'hand': 'Height above drainage', 'elev': 'Elevation', 'slope': 'Slope', 'd_river': 'Distance to river',
         'upa': 'Upstream drainage area', 'gsw': 'Past surface water',
         'crop': 'Cropland share', 'built': 'Built-up share', 'tree': 'Tree cover share'}
CLASS_EDGES = (0.10, 0.25, 0.50)
CLASS_NAMES = ['Very high', 'High', 'Moderate', 'Low']
CLASS_NOTE = ['top 10% of the lowland', 'next 15%', 'next 25%', 'remaining 50%']
CLASS_COL = ['#b30000', '#e34a33', '#fdbb84', '#fef0d9']
FLOOD = '#1f63b5'
PERMW = '#93abbd'
LAND = '#eceae5'
UPLAND = '#e3e0d9'
CTX = '#e7e5e0'
SEA = '#cddce7'
RIVER = '#9ab8cc'
INK = '#1b2430'
SOFT = '#566270'
FAINT = '#98a2ad'
PAPER = '#f8f9fa'
INSET_PROVS = ('31', '32', '33', '34', '35', '36')
F = {}


def _fetch(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def _rename(st, name):
    for r in st['name'].names:
        if r.nameID in (1, 4, 16):
            r.string = name
        elif r.nameID == 6:
            r.string = name.replace(' ', '')
        elif r.nameID in (2, 17):
            r.string = 'Regular'
    st['OS/2'].usWeightClass = 400
    st['OS/2'].fsSelection = (st['OS/2'].fsSelection & ~0b1100001) | 0b1000000
    st['head'].macStyle = 0
    return st


def load_fonts(folder='fonts', source=None):
    from fontTools.ttLib import TTFont
    from fontTools.varLib import instancer
    os.makedirs(folder, exist_ok=True)
    static = {'title': 'spectral/Spectral-Medium.ttf', 'serif_i': 'spectral/Spectral-Italic.ttf'}
    for key, rel in static.items():
        name = f'Spectral {key}'
        out = os.path.join(folder, name.replace(' ', '') + '.ttf')
        if not os.path.exists(out):
            src = os.path.join(source, rel) if source else _fetch(FONT_URL + rel, os.path.join(folder, rel.split('/')[-1]))
            _rename(TTFont(src), name).save(out)
        fm.fontManager.addfont(out)
        F[key] = name
    rel = 'figtree/Figtree%5Bwght%5D.ttf'
    plan = [({'wght': 400}, 'text'), ({'wght': 600}, 'semi'), ({'wght': 400}, 'cond'), ({'wght': 600}, 'cond_b')]
    for axes, key in plan:
        name = f'Figtree {key}'
        out = os.path.join(folder, name.replace(' ', '') + '.ttf')
        if not os.path.exists(out):
            src = os.path.join(source, rel.replace('%5B', '[').replace('%5D', ']')) if source else \
                _fetch(FONT_URL + rel, os.path.join(folder, 'Figtree-VF.ttf'))
            st = instancer.instantiateVariableFont(TTFont(src), axes)
            for r in st['name'].names:
                if r.nameID in (1, 4, 16):
                    r.string = name
                elif r.nameID == 6:
                    r.string = name.replace(' ', '')
                elif r.nameID in (2, 17):
                    r.string = 'Regular'
            st['OS/2'].usWeightClass = 400
            st['OS/2'].fsSelection = (st['OS/2'].fsSelection & ~0b1100001) | 0b1000000
            st['head'].macStyle = 0
            st.save(out)
        fm.fontManager.addfont(out)
        F[key] = name
    sheet_fonts(folder, source)
    mpl.rcParams['font.family'] = F['text']
    mpl.rcParams['axes.unicode_minus'] = False
    return F


def _read_shp(zpath, folder):
    import shapefile
    shp = [n for n in zipfile.ZipFile(zpath).namelist() if n.lower().endswith('.shp')][0]
    if not os.path.exists(os.path.join(folder, shp)):
        zipfile.ZipFile(zpath).extractall(folder)
    return shapefile.Reader(os.path.join(folder, shp))


def _rings(shape):
    pts = np.asarray(shape.points, dtype=float)
    parts = list(shape.parts) + [len(pts)]
    return [pts[parts[i]:parts[i + 1]] for i in range(len(parts) - 1)]


def load_boundaries(folder='admin', kab_zip=None, kec_zip=None, ne_file=None):
    kz = kab_zip or _fetch(KAB_URL, os.path.join(folder, 'kab.zip'))
    cz = kec_zip or _fetch(KEC_URL, os.path.join(folder, 'kec.zip'))
    nf = ne_file or _fetch(NE_URL, os.path.join(folder, 'ne_50m_countries.geojson'))
    kabs, ctx, water, ins = [], [], [], []
    for sr in _read_shp(kz, os.path.join(folder, 'kab')).iterShapeRecords():
        b = sr.shape.bbox
        pc = str(sr.record['Kode_Kab']).strip()[:2]
        if pc in INSET_PROVS:
            rr = _rings(sr.shape)
            lo = [q for q in (simplify(r, 0.02) for r in rr) if q is not None and np.ptp(q[:, 0]) + np.ptp(q[:, 1]) > 0.08]
            hi = [q for q in (simplify(r, 0.005) for r in rr) if q is not None and np.ptp(q[:, 0]) + np.ptp(q[:, 1]) > 0.02]
            ins.append({'code': str(sr.record['Kode_Kab']).strip(), 'prov': pc, 'lo': lo, 'hi': hi})
        if b[2] < W - 0.6 or b[0] > E + 0.6 or b[3] < S - 0.6 or b[1] > N + 0.6:
            continue
        code = str(sr.record['Kode_Kab']).strip()
        item = {'code': code, 'name': str(sr.record['Kab_Kota']).strip(), 'rings': _rings(sr.shape)}
        if not code:
            water.append(item)
        else:
            (kabs if code in KABS else ctx).append(item)
    if sorted(k['code'] for k in kabs) != sorted(KABS):
        raise RuntimeError('Expected regencies ' + ', '.join(KABS) + ' in the boundary file')
    kabs = sorted(kabs, key=lambda k: ORDER.index(k['code']))
    kec = []
    for sr in _read_shp(cz, os.path.join(folder, 'kec')).iterShapeRecords():
        code = str(sr.record['Kode_Kab']).strip()
        if code in KABS:
            kec.append({'code': str(sr.record['Kode_Kec']).strip(), 'kab': code, 'name': str(sr.record['Kecamatan']).strip(),
                        'rings': _rings(sr.shape)})
    gj = json.load(open(nf, encoding='utf-8'))
    world = []
    for ft in gj['features']:
        g = ft['geometry']
        for poly in (g['coordinates'] if g['type'] == 'MultiPolygon' else [g['coordinates']]):
            r = np.asarray(poly[0], dtype=float)
            if r[:, 0].max() > 100 and r[:, 0].min() < 120 and r[:, 1].max() > -12 and r[:, 1].min() < 0:
                world.append(r)
    return {'kabs': kabs, 'ctx': ctx, 'water': water, 'kec': sorted(kec, key=lambda k: k['code']), 'world': world, 'ins': ins}


def grid(step=STEP):
    nx = int(np.ceil((E - W) / step - 1e-9))
    ny = int(np.ceil((N - S) / step - 1e-9))
    lon = W + step * (np.arange(nx) + 0.5)
    lat = N - step * (np.arange(ny) + 0.5)
    return nx, ny, lon, lat


def rasterize(rings, step=STEP):
    nx, ny, lon, lat = grid(step)
    out = np.zeros((ny, nx), bool)
    for r in rings:
        r = np.asarray(r, dtype=float)
        if len(r) < 3:
            continue
        if not np.allclose(r[0], r[-1]):
            r = np.vstack([r, r[:1]])
        x1, y1, x2, y2 = r[:-1, 0], r[:-1, 1], r[1:, 0], r[1:, 1]
        i0 = max(0, int(np.floor((N - r[:, 1].max()) / step)) - 1)
        i1 = min(ny, int(np.ceil((N - r[:, 1].min()) / step)) + 1)
        for i in range(i0, i1):
            yc = lat[i]
            m = (y1 <= yc) != (y2 <= yc)
            if not m.any():
                continue
            xs = np.sort(x1[m] + (yc - y1[m]) * (x2[m] - x1[m]) / (y2[m] - y1[m]))
            for a, b in zip(xs[0::2], xs[1::2]):
                j0 = max(int(np.ceil((a - W) / step - 0.5)), 0)
                j1 = min(int(np.floor((b - W) / step - 0.5)), nx - 1)
                if j1 >= j0:
                    out[i, j0:j1 + 1] ^= True
    return out


def cell_ha():
    nx, ny, lon, lat = grid()
    return ((STEP * M_DEG) ** 2 * np.cos(np.radians(lat)) / 1e4)[:, None] * np.ones((1, nx))


def _ring_area(r):
    x, y = r[:, 0], r[:, 1]
    return 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])


def _ee_geometry(ee, rings):
    from matplotlib.path import Path
    outers, holes = [], []
    for r in rings:
        r = np.asarray(r, dtype=float)
        if len(r) >= 4:
            (holes if _ring_area(r) > 0 else outers).append(r)
    polys = [[o.tolist()] for o in outers]
    for h in holes:
        for k, o in enumerate(outers):
            if Path(o).contains_point(h[0]):
                polys[k].append(h.tolist())
                break
    return ee.Geometry.MultiPolygon(polys, 'EPSG:4326', False)


def _gridspec(x0, y0, nx, ny, step):
    return {'dimensions': {'width': int(nx), 'height': int(ny)},
            'affineTransform': {'scaleX': step, 'shearX': 0, 'translateX': round(x0, 7),
                                'shearY': 0, 'scaleY': -step, 'translateY': round(y0, 7)},
            'crsCode': 'EPSG:4326'}


def _pull(ee, img, x0, y0, nx, ny, step=STEP, depth=0):
    for k in range(3):
        try:
            a = ee.data.computePixels({'expression': img, 'fileFormat': 'NUMPY_NDARRAY', 'grid': _gridspec(x0, y0, nx, ny, step)})
            return {n: np.array(a[n]) for n in a.dtype.names}
        except Exception as ex:
            msg = str(ex)
            heavy = any(s in msg.lower() for s in ('request size', 'too large', 'memory', 'timed out', 'deadline', 'capacity', 'too many', 'computation'))
            if heavy and depth < 3 and min(nx, ny) > 64:
                print(f'    splitting {nx}x{ny} block: {msg[:100]}')
                hx, hy = nx // 2, ny // 2
                q = {}
                for ox, oy, sx, sy in [(0, 0, hx, hy), (hx, 0, nx - hx, hy), (0, hy, hx, ny - hy), (hx, hy, nx - hx, ny - hy)]:
                    q[(ox, oy)] = _pull(ee, img, x0 + ox * step, y0 - oy * step, sx, sy, step, depth + 1)
                return {n: np.vstack([np.hstack([q[(0, 0)][n], q[(hx, 0)][n]]), np.hstack([q[(0, hy)][n], q[(hx, hy)][n]])]) for n in q[(0, 0)]}
            if k == 2:
                raise
            print(f'    retry {k + 1}: {msg[:140]}')
            time.sleep(20 * (k + 1))


def _projs(ee):
    return (ee.Projection('EPSG:4326', [STEP, 0, W, 0, -STEP, N]),
            ee.Projection('EPSG:4326', [FINE, 0, W, 0, -FINE, N]))


def _s1(ee, region):
    return (ee.ImageCollection(S1).filterBounds(region)
            .filter(ee.Filter.eq('instrumentMode', 'IW'))
            .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
            .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
            .select(['VV', 'VH']))


def _lowland(ee):
    _, p28 = _projs(ee)
    slope = ee.Terrain.slope(ee.Image(DEM).select('elevation'))
    hand = ee.Image(MERIT).select('hnd').resample('bilinear')
    occ = ee.Image(GSW).select('occurrence').unmask(0)
    return slope.lte(SLOPE_MAX).And(hand.lte(HAND_MAX)).And(occ.lt(PERM)).reproject(p28)


def _day_after(s):
    return (dt.date.fromisoformat(s) + dt.timedelta(days=1)).isoformat()


def list_passes(ee, region, key):
    start, end, _ = EVENTS[key]
    col = _s1(ee, region).filterDate(start, _day_after(end))
    rows = col.reduceColumns(ee.Reducer.toList(3), ['system:time_start', 'relativeOrbitNumber_start', 'orbitProperties_pass']).get('list').getInfo()
    passes = sorted({(dt.datetime.fromtimestamp(t / 1000, dt.timezone.utc).strftime('%Y-%m-%d'), int(o), str(p)) for t, o, p in rows})
    out = []
    area = region.area(1).getInfo()
    for d, o, p in passes:
        c = col.filterDate(d, _day_after(d)).filter(ee.Filter.eq('relativeOrbitNumber_start', o))
        cover = c.geometry().intersection(region, 1).area(1).getInfo() / area
        md0, md1 = start[5:], _day_after(end)[5:]
        flt = ee.Filter.Or(*[ee.Filter.date(f'{y}-{md0}', f'{y}-{md1}') for y in BASE_YEARS])
        nb = _s1(ee, region).filter(ee.Filter.eq('relativeOrbitNumber_start', o)).filter(ee.Filter.eq('orbitProperties_pass', p)).filter(flt).size().getInfo()
        out.append({'date': d, 'orbit': o, 'pass': p, 'cover': round(cover, 3), 'n_base': nb})
        print(f'  {key} {d} orbit {o} {p.lower():<10} covers {cover * 100:5.1f}% of the area, {nb} baseline images')
    return [r for r in out if r['cover'] >= 0.25 and r['n_base'] >= MIN_BASE]


def _baseline(ee, region, key, orbit, pas):
    _, p28 = _projs(ee)
    start, end, _ = EVENTS[key]
    md0, md1 = start[5:], _day_after(end)[5:]
    flt = ee.Filter.Or(*[ee.Filter.date(f'{y}-{md0}', f'{y}-{md1}') for y in BASE_YEARS])
    b = _s1(ee, region).filter(ee.Filter.eq('relativeOrbitNumber_start', orbit)).filter(ee.Filter.eq('orbitProperties_pass', pas)).filter(flt)
    med = b.reduce(ee.Reducer.median()).rename(['VV', 'VH']).reproject(p28)
    mad = b.map(lambda i: i.subtract(med).abs()).reduce(ee.Reducer.median()).rename(['VV', 'VH']).reproject(p28)
    n = b.select('VV').reduce(ee.Reducer.count()).rename('n').reproject(p28)
    return med, mad, n


def _pass_image(ee, region, p):
    _, p28 = _projs(ee)
    c = (_s1(ee, region).filterDate(p['date'], _day_after(p['date']))
         .filter(ee.Filter.eq('relativeOrbitNumber_start', p['orbit'])).filter(ee.Filter.eq('orbitProperties_pass', p['pass'])))
    return c.mosaic().reproject(p28)


def _flood(ee, region, key, p, low, base):
    med, mad, n = base
    img = _pass_image(ee, region, p)
    vv, vh = img.select('VV'), img.select('VH')
    sig = mad.select('VV').multiply(1.4826).max(0.75)
    z = vv.subtract(med.select('VV')).divide(sig)
    obs = vv.mask().gt(0).And(vv.gt(-30)).And(n.gte(MIN_BASE)).And(low).unmask(0)
    fl = z.lte(Z_MAX).And(vv.lte(VV_MAX)).And(vh.lte(VH_MAX)).unmask(0).And(obs)
    water = vv.lte(VV_MAX).And(vh.lte(VH_MAX)).unmask(0).And(vv.mask().gt(0)).unmask(0)
    return fl, obs, water


def _frac(ee, img):
    p55, p28 = _projs(ee)
    return img.unmask(0).toFloat().reproject(p28).reduceResolution(ee.Reducer.mean(), maxPixels=16).reproject(p55).multiply(4).round().toUint8()


def event_image(ee, region, key, passes):
    low = _lowland(ee)
    bases = {}
    bands, fls, obss = [], [], []
    for k, p in enumerate(passes):
        bk = (p['orbit'], p['pass'])
        if bk not in bases:
            bases[bk] = _baseline(ee, region, key, *bk)
        fl, obs, _ = _flood(ee, region, key, p, low, bases[bk])
        fls.append(fl)
        obss.append(obs)
        bands.append(_frac(ee, fl).rename(f'f{k}'))
    _, p28 = _projs(ee)
    fany = ee.ImageCollection(fls).max().reproject(p28)
    oany = ee.ImageCollection(obss).max().reproject(p28)
    return ee.Image.cat([_frac(ee, fany).rename('any'), _frac(ee, oany).rename('obs')] + bands)


def static_image(ee):
    p55, p28 = _projs(ee)
    dem = ee.Image(DEM).select('elevation')
    elev = dem.toFloat().reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject(p55)
    slope = ee.Terrain.slope(dem).reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject(p55)
    merit = ee.Image(MERIT)
    hand = merit.select('hnd').resample('bilinear').reproject(p55)
    upa = merit.select('upa').reproject(p55)
    gsw = ee.Image(GSW).select('occurrence').unmask(0).toFloat().reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject(p55)
    wc = ee.ImageCollection(WORLDCOVER).first().select('Map')
    def share(v):
        return wc.eq(v).toFloat().reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject(p55).multiply(250).round().unmask(0).toUint8()
    old = ee.ImageCollection(WORLDPOP).filter(ee.Filter.eq('country', 'IDN')).filter(ee.Filter.eq('year', 2020))
    if POP_NEW:
        new = ee.ImageCollection(WORLDPOP_NEW).filter(ee.Filter.eq('country', 'IDN')).filter(ee.Filter.eq('year', 2025))
        pop = ee.Image(ee.Algorithms.If(new.size().gt(0), new.first(), old.first())).select('population')
    else:
        pop = old.first().select('population')
    popc = pop.reduceResolution(ee.Reducer.sum(), maxPixels=64).reproject(p55)
    return ee.Image.cat([
        elev.round().unmask(0).toInt16().rename('elev'),
        slope.multiply(10).round().unmask(0).toUint16().rename('slope'),
        hand.multiply(10).round().unmask(0).min(65535).toUint16().rename('hand'),
        upa.max(0.001).log10().multiply(1000).add(3000).round().unmask(0).toUint16().rename('upa'),
        gsw.round().toUint8().rename('gsw'),
        share(40).rename('crop'), share(50).rename('built'), share(10).rename('tree'),
        popc.multiply(10).round().unmask(0).min(65535).toUint16().rename('pop')])


def s2_check(ee, region, key, passes):
    start, end, _ = EVENTS[key]
    s2 = (ee.ImageCollection(S2C).filterBounds(region).filterDate(start, _day_after(end))
          .linkCollection(ee.ImageCollection(CSP), ['cs_cdf']))
    days = sorted({dt.datetime.fromtimestamp(t / 1000, dt.timezone.utc).strftime('%Y-%m-%d')
                   for t in s2.aggregate_array('system:time_start').getInfo()})
    low = _lowland(ee)
    best = None
    for d in days:
        near = [p for p in passes if abs((dt.date.fromisoformat(p['date']) - dt.date.fromisoformat(d)).days) <= S2_GAP_DAYS]
        if not near:
            continue
        m = s2.filterDate(d, _day_after(d)).mosaic()
        clear = m.select('cs_cdf').gte(CLEAR_CS).unmask(0)
        cf = clear.reduceRegion(ee.Reducer.mean(), region, 300, maxPixels=1e9, tileScale=4).get('cs_cdf').getInfo()
        cf = float(cf or 0)
        print(f'  {key} Sentinel-2 {d}: {cf * 100:.0f}% of the area clear')
        if best is None or cf > best[1]:
            best = (d, cf, min(near, key=lambda p: abs((dt.date.fromisoformat(p['date']) - dt.date.fromisoformat(d)).days)))
    if best is None or best[1] < 0.2:
        return None
    d, cf, p = best
    m = s2.filterDate(d, _day_after(d)).mosaic()
    clear = m.select('cs_cdf').gte(CLEAR_CS).unmask(0)
    mndwi = m.normalizedDifference(['B3', 'B11'])
    s2w = mndwi.gt(0).unmask(0).And(clear)
    base = _baseline(ee, region, key, p['orbit'], p['pass'])
    fl, obs, water = _flood(ee, region, key, p, low, base)
    normal = base[0].select('VV').lte(VV_MAX).unmask(0)
    img = ee.Image.cat([_frac(ee, s2w).rename('s2w'), _frac(ee, clear).rename('s2c'),
                        _frac(ee, water).rename('s1w'), _frac(ee, fl).rename('s1f'), _frac(ee, normal).rename('s1b')])
    return {'img': img, 's2_date': d, 's1_date': p['date'], 'clear': cf}


def rainfall(ee, region, key):
    start, end, _ = EVENTS[key]
    a = (dt.date.fromisoformat(start) - dt.timedelta(days=30)).isoformat()
    b = (dt.date.fromisoformat(end) + dt.timedelta(days=10)).isoformat()
    ch = ee.ImageCollection(CHIRPS).filterDate(a, b)
    fc = ee.FeatureCollection(ch.map(lambda i: ee.Feature(None, {'t': i.get('system:time_start'),
                                                                 'p': i.reduceRegion(ee.Reducer.mean(), region, 5000).get('precipitation')})))
    rows = fc.reduceColumns(ee.Reducer.toList(2), ['t', 'p']).get('list').getInfo()
    return [(dt.datetime.fromtimestamp(t / 1000, dt.timezone.utc).strftime('%Y-%m-%d'), float(p)) for t, p in rows if p is not None]


def check_datasets(ee):
    items = [('collection', S1), ('collection', S2C), ('collection', CSP), ('image', DEM), ('image', MERIT), ('image', GSW),
             ('collection', WORLDCOVER), ('collection', WORLDPOP), ('collection', WORLDPOP_NEW), ('collection', CHIRPS)]
    ok = {}
    for kind, name in items:
        try:
            if kind == 'image':
                ee.Image(name).bandNames().getInfo()
            else:
                ee.ImageCollection(name).limit(1).size().getInfo()
            ok[name] = True
        except Exception as ex:
            ok[name] = False
            print(f'  cannot open {name}: {str(ex)[:120]}')
    missing = [n for n, v in ok.items() if not v and n not in (WORLDPOP, WORLDPOP_NEW)]
    if missing or not (ok[WORLDPOP] or ok[WORLDPOP_NEW]):
        raise RuntimeError('Earth Engine datasets not available: ' + ', '.join(missing or [WORLDPOP]))
    print('all Earth Engine datasets open')
    return ok


def ee_extract(bounds, out='flood_raw.npz', project=PROJECT):
    import ee
    global POP_NEW
    ee.Initialize(project=project)
    POP_NEW = check_datasets(ee)[WORLDPOP_NEW]
    nx, ny, lon, lat = grid()
    region = _ee_geometry(ee, [r for k in bounds['kabs'] for r in k['rings']])
    aoi = np.zeros((ny, nx), bool)
    for k in bounds['kabs']:
        aoi |= rasterize(k['rings'])
    tiles = [(tx, ty, min(TILE, nx - tx), min(TILE, ny - ty)) for ty in range(0, ny, TILE) for tx in range(0, nx, TILE)
             if aoi[ty:ty + TILE, tx:tx + TILE].any()]
    t0 = time.time()
    arrays, meta = {}, {'events': {}}
    def put(prefix, img):
        for (tx, ty, sx, sy) in tiles:
            got = _pull(ee, img, W + tx * STEP, N - ty * STEP, sx, sy)
            for b_, a in got.items():
                key = f'{prefix}_{b_}'
                if key not in arrays:
                    arrays[key] = np.zeros((ny, nx), dtype=a.dtype)
                arrays[key][ty:ty + sy, tx:tx + sx] = a
            print(f'    {prefix}: block {tiles.index((tx, ty, sx, sy)) + 1}/{len(tiles)}, {(time.time() - t0) / 60:.1f} min elapsed')
    print(f'grid {nx} x {ny} cells of {STEP} deg; {len(tiles)} blocks')
    put('static', static_image(ee))
    for key in EVENTS:
        print(f'event {key}: {EVENTS[key][2]}')
        passes = list_passes(ee, region, key)
        if not passes:
            raise RuntimeError(f'No usable Sentinel-1 pass for {EVENTS[key][2]}')
        put(key, event_image(ee, region, key, passes))
        chk = s2_check(ee, region, key, passes)
        if chk:
            print(f'  Sentinel-2 check: {chk["s2_date"]} against Sentinel-1 {chk["s1_date"]}')
            put(key + 's2', chk['img'])
        else:
            print('  no Sentinel-2 view with enough clear sky near a Sentinel-1 pass')
        rain = rainfall(ee, region, key)
        meta['events'][key] = {'passes': passes, 's2': {k: chk[k] for k in ('s2_date', 's1_date', 'clear')} if chk else None, 'rain': rain}
    meta['made'] = dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    np.savez_compressed(out, **arrays, meta=np.array(json.dumps(meta)))
    print(f'saved {out} ({os.path.getsize(out) / 1e6:.0f} MB, {(time.time() - t0) / 60:.1f} min)')
    return out


def load_raw(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d['meta'] = json.loads(str(d['meta']))
    return d


def _clean_small(frac, min_cells=5):
    from scipy.ndimage import label
    lab, n = label(frac > 0)
    if n == 0:
        return frac
    sizes = np.bincount(lab.ravel())
    small = sizes < min_cells
    small[0] = False
    out = frac.copy()
    out[small[lab]] = 0
    return out


def _sample(y, wt, n_pos=120000, n_neg=200000, seed=1):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y > 0), np.flatnonzero(y == 0)
    sp = rng.choice(pos, min(n_pos, len(pos)), replace=False)
    sn = rng.choice(neg, min(n_neg, len(neg)), replace=False)
    idx = np.concatenate([sp, sn])
    w = wt[idx] * np.concatenate([np.full(len(sp), len(pos) / max(len(sp), 1)), np.full(len(sn), len(neg) / max(len(sn), 1))])
    return idx, w / w.mean()


def fit_rf(X, y, w, n=300, seed=7):
    from sklearn.ensemble import RandomForestRegressor
    kw = dict(n_estimators=n, min_samples_leaf=30, max_features=0.5, max_samples=0.5, n_jobs=-1, random_state=seed)
    try:
        rf = RandomForestRegressor(monotonic_cst=[MONO[n_] for n_ in FNAMES], **kw)
    except TypeError:
        print('this scikit-learn has no monotonic constraints; fitting without them')
        rf = RandomForestRegressor(**kw)
    rf.fit(X, y, sample_weight=w)
    return rf


def predict(model, X, chunk=400000):
    out = np.empty(len(X), dtype=np.float32)
    for i in range(0, len(X), chunk):
        out[i:i + chunk] = model.predict(X[i:i + chunk])
    return out


def curve(score, pos, neg):
    order = np.argsort(-score, kind='mergesort')
    s, p, n = score[order], pos[order], neg[order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    cp, cn = np.add.reduceat(p, starts), np.add.reduceat(n, starts)
    tp = np.r_[0, np.cumsum(cp)] / p.sum()
    fp = np.r_[0, np.cumsum(cn)] / n.sum()
    area = np.r_[0, np.cumsum(cp + cn)] / (p.sum() + n.sum())
    trap = getattr(np, 'trapezoid', None) or np.trapz
    return {'fpr': fp, 'tpr': tp, 'area': area, 'auc': float(trap(tp, fp))}


def capture_at(c, q):
    return float(np.interp(q, c['area'], c['tpr']))


def classes(score, wt):
    order = np.argsort(-score, kind='mergesort')
    cum = (np.cumsum(wt[order]) - 0.5 * wt[order]) / wt.sum()
    cls = np.empty(len(score), dtype=np.uint8)
    cls[order] = np.searchsorted(np.array(CLASS_EDGES), cum, side='right')
    return cls


def smooth(idx, values, size=3):
    from scipy.ndimage import uniform_filter
    nx, ny, _, _ = grid()
    v = np.zeros(ny * nx, np.float32)
    m = np.zeros(ny * nx, np.float32)
    v[idx], m[idx] = values, 1
    num, den = uniform_filter(v.reshape(ny, nx), size), uniform_filter(m.reshape(ny, nx), size)
    return (num / np.maximum(den, 1e-6)).ravel()[idx].astype(np.float32)


def importance(model, X, pos, neg, repeats=3, seed=3, n=200000):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n, len(X)), replace=False)
    Xs, ps, ns = X[idx].copy(), pos[idx], neg[idx]
    base = curve(predict(model, Xs), ps, ns)['auc']
    res = []
    for j, name in enumerate(FNAMES):
        drops = []
        for r in range(repeats):
            Xp = Xs.copy()
            Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
            drops.append(base - curve(predict(model, Xp), ps, ns)['auc'])
        res.append((name, float(np.mean(drops)), float(np.std(drops))))
    return base, sorted(res, key=lambda r: -r[1])


def pdp(model, X, names, n=20000, seed=4):
    rng = np.random.default_rng(seed)
    Xs = X[rng.choice(len(X), min(n, len(X)), replace=False)]
    out = {}
    for name in names:
        j = FNAMES.index(name)
        lo, hi = np.quantile(Xs[:, j], [0.02, 0.98])
        g = np.unique(np.linspace(lo, hi, 30)) if hi > lo else np.array([lo])
        ys = []
        for v in g:
            Xp = Xs.copy()
            Xp[:, j] = v
            ys.append(float(predict(model, Xp).mean()))
        out[name] = (g, np.array(ys))
    return out


def analyse(raw_path, bounds, quick=False):
    from scipy.ndimage import distance_transform_edt
    raw = load_raw(raw_path)
    meta = raw['meta']
    nx, ny, lon, lat = grid()
    cha = cell_ha()
    kab_id = np.zeros((ny, nx), np.int16)
    for i, k in enumerate(bounds['kabs']):
        kab_id[rasterize(k['rings'])] = i + 1
    aoi = kab_id > 0
    land = aoi.copy()
    for c in bounds['ctx']:
        land |= rasterize(c['rings'])
    lakes = np.zeros((ny, nx), bool)
    for c in bounds['water']:
        lakes |= rasterize(c['rings'])
    land &= ~lakes
    kec_id = np.zeros((ny, nx), np.int16)
    for i, k in enumerate(bounds['kec']):
        kec_id[rasterize(k['rings'])] = i + 1
    kec_id[~aoi] = 0
    px = STEP * M_DEG / 1000
    d = {'elev': raw['static_elev'].astype(float), 'slope': raw['static_slope'] / 10.0, 'hand': raw['static_hand'] / 10.0,
         'upa': (raw['static_upa'].astype(float) - 3000) / 1000, 'gsw': raw['static_gsw'].astype(float),
         'crop': raw['static_crop'] / 2.5, 'built': raw['static_built'] / 2.5, 'tree': raw['static_tree'] / 2.5}
    d['d_river'] = distance_transform_edt(d['upa'] < np.log10(50)) * px
    pop = raw['static_pop'] / 10.0
    low = aoi & (d['slope'] <= SLOPE_MAX) & (d['hand'] <= HAND_MAX) & (d['gsw'] < PERM)
    fr, ob = {}, {}
    for k in EVENTS:
        fr[k] = _clean_small(np.where(low, raw[f'{k}_any'] / 4.0, 0.0))
        ob[k] = raw[f'{k}_obs'] / 4.0 >= 0.5
    dom = low & ob['A'] & ob['B']
    idx = np.flatnonzero(dom.ravel())
    for k in EVENTS:
        ha = float((fr[k] * cha).sum())
        if ha < 500:
            raise RuntimeError(f'{EVENTS[k][2]}: only {ha:,.0f} ha detected as flooded, so the flood map is not usable; no model was fitted')
    if len(idx) < 50000:
        raise RuntimeError(f'only {len(idx):,} lowland cells were observed in both events; check Sentinel-1 coverage before modelling')
    X = np.column_stack([d[n].ravel()[idx] for n in FNAMES]).astype(np.float32)
    wt = cha.ravel()[idx]
    y = {k: fr[k].ravel()[idx].astype(np.float32) for k in EVENTS}
    res = {'raw': raw, 'meta': meta, 'aoi': aoi, 'land': land, 'lakes': lakes, 'low': low, 'dom': dom, 'kab_id': kab_id, 'kec_id': kec_id,
           'cha': cha, 'd': d, 'pop': pop, 'fr': fr, 'ob': ob, 'idx': idx, 'X': X, 'wt': wt, 'y': y, 'warn': [], 'fail': []}
    res['pass_ha'] = {}
    for k in EVENTS:
        print(f'{EVENTS[k][2]}: {(fr[k] * cha).sum():,.0f} ha flooded in the lowland, {len(meta["events"][k]["passes"])} Sentinel-1 passes')
        res['pass_ha'][k] = [float((np.where(low, raw[f'{k}_f{i}'] / 4.0, 0) * cha).sum()) if f'{k}_f{i}' in raw else float('nan')
                             for i in range(len(meta['events'][k]['passes']))]
    print(f'model domain: {len(idx):,} lowland cells observed in both events')
    nt = 120 if quick else 200
    ns = (30000, 50000) if quick else (120000, 200000)
    loeo = {}
    for tr, te in (('A', 'B'), ('B', 'A')):
        si, sw = _sample(y[tr], wt, *ns, seed=1 if tr == 'A' else 2)
        m = fit_rf(X[si], y[tr][si], sw, n=nt)
        p = smooth(idx, predict(m, X))
        pos, neg = wt * y[te], wt * (1 - y[te])
        cvs = {'Random forest': curve(p, pos, neg),
               'Height above drainage': curve(-X[:, FNAMES.index('hand')], pos, neg),
               'Distance to river': curve(-X[:, FNAMES.index('d_river')], pos, neg)}
        loeo[(tr, te)] = cvs
        print(f'trained on {tr}, tested on {te}:', {k: round(v['auc'], 3) for k, v in cvs.items()})
    res['loeo'] = loeo
    target = (y['A'] + y['B']) / 2
    si, sw = _sample(target, wt, *ns, seed=3)
    rf = fit_rf(X[si], target[si], sw, n=nt, seed=9)
    pf = smooth(idx, predict(rf, X))
    res['pred'] = pf
    res['cls'] = classes(pf, wt)
    res['by_class'] = []
    for j in range(4):
        m = res['cls'] == j
        res['by_class'].append((j, float(wt[m].sum()), float((wt * y['A'])[m].sum()), float((wt * y['B'])[m].sum())))
    t = time.time()
    res['imp_base'], res['imp'] = importance(rf, X, wt * target, wt * (1 - target), repeats=1 if quick else 2, n=60000 if quick else 150000)
    res['pdp'] = pdp(rf, X, [r[0] for r in res['imp'][:6]], n=4000 if quick else 12000)
    print(f'driver importance and partial dependence ({time.time() - t:.0f} s)')
    res['kab_stats'] = {}
    for k in EVENTS:
        rows = []
        for i, kb in enumerate(bounds['kabs']):
            m = kab_id == i + 1
            rows.append((KABS[kb['code']], float((fr[k] * cha)[m].sum()), float((fr[k] * cha * d['crop'] / 100)[m].sum()),
                         float((fr[k] * cha * d['built'] / 100)[m].sum()), float((fr[k] * pop)[m].sum())))
        res['kab_stats'][k] = rows
    res['kec_stats'] = {}
    for k in EVENTS:
        rows = []
        for i, kc in enumerate(bounds['kec']):
            m = kec_id == i + 1
            rep = kc['name'] in REPORTED.get(k, {}).get(kc['kab'], [])
            rows.append((kc['kab'], kc['name'], float((fr[k] * cha)[m].sum()), rep, kc['kab'] in REPORTED.get(k, {})))
        res['kec_stats'][k] = rows
    res['kec_check'] = {}
    for k in EVENTS:
        for kab in REPORTED.get(k, {}):
            rows = [r for r in res['kec_stats'][k] if r[0] == kab]
            tot = sum(r[2] for r in rows)
            inside = sum(r[2] for r in rows if r[3])
            nrep = sum(1 for r in rows if r[3])
            found = sum(1 for r in rows if r[3] and r[2] >= 25)
            res['kec_check'][(k, kab)] = {'share_inside': inside / tot if tot else float('nan'), 'reported': nrep, 'found': found, 'total_ha': tot}
    res['s2'] = {}
    for k in EVENTS:
        if f'{k}s2_s2w' not in raw:
            res['s2'][k] = None
            continue
        s2w, s2c = raw[f'{k}s2_s2w'] / 4.0, raw[f'{k}s2_s2c'] / 4.0
        s1w, s1f = raw[f'{k}s2_s1w'] / 4.0, raw[f'{k}s2_s1f'] / 4.0
        s1b = raw[f'{k}s2_s1b'] / 4.0 if f'{k}s2_s1b' in raw else np.zeros_like(s1w)
        m = low & (s2c >= 0.99)
        a, b = s1w[m] >= 0.5, s2w[m] >= 0.5
        tp, fp, fn, tn = (a & b).sum(), (a & ~b).sum(), (~a & b).sum(), (~a & ~b).sum()
        fl = s1f[m] >= 0.5
        new = b & (d['gsw'][m] < 10) & (s1b[m] < 0.5)
        res['s2'][k] = {'cells': int(m.sum()), 'oa': float((tp + tn) / max(m.sum(), 1)), 'precision': float(tp / max(tp + fp, 1)),
                        'recall': float(tp / max(tp + fn, 1)), 'f1': float(2 * tp / max(2 * tp + fp + fn, 1)),
                        'flood_confirmed': float((fl & b).sum() / max(fl.sum(), 1)), 'flood_cells': int(fl.sum()),
                        'new_water_found': float((new & fl).sum() / max(new.sum(), 1)), 'new_water_cells': int(new.sum()),
                        **meta['events'][k]['s2']}
    qc(res)
    return res


def qc(res):
    fail, warn, meta = res['fail'], res['warn'], res['meta']
    low_ha = float(res['cha'][res['low']].sum())
    for k in EVENTS:
        ha = float((res['fr'][k] * res['cha']).sum())
        if ha < 500:
            fail.append(f'{EVENTS[k][2]}: only {ha:,.0f} ha detected as flooded')
        if ha > 0.4 * low_ha:
            fail.append(f'{EVENTS[k][2]}: {ha / low_ha * 100:.0f}% of the lowland flagged as flooded, which is not plausible')
        obs = res['ob'][k][res['low']].mean()
        if obs < 0.8:
            warn.append(f'{EVENTS[k][2]}: only {obs * 100:.0f}% of the lowland observed by Sentinel-1 with a full baseline')
    if len(res['idx']) < 100000:
        fail.append(f'model domain has only {len(res["idx"]):,} cells')
    for (tr, te), cv in res['loeo'].items():
        a = cv['Random forest']['auc']
        if a < 0.65:
            fail.append(f'trained on {tr}, tested on {te}: AUC {a:.3f} below 0.65')
        if a <= cv['Height above drainage']['auc']:
            warn.append(f'trained on {tr}, tested on {te}: random forest did not beat height above drainage')
    for k, s in res['s2'].items():
        if s is None:
            warn.append(f'{EVENTS[k][2]}: no clear Sentinel-2 view within {S2_GAP_DAYS} days of a Sentinel-1 pass')
            continue
        if s['flood_cells'] >= 200 and s['flood_confirmed'] < 0.4:
            fail.append(f'{EVENTS[k][2]}: only {s["flood_confirmed"] * 100:.0f}% of Sentinel-1 flood cells are water in Sentinel-2')
        elif s['flood_cells'] >= 200 and s['flood_confirmed'] < 0.7:
            warn.append(f'{EVENTS[k][2]}: {s["flood_confirmed"] * 100:.0f}% of Sentinel-1 flood cells are water in Sentinel-2')
    for (k, kab), c in res['kec_check'].items():
        if c['total_ha'] > 200 and c['share_inside'] < 0.6:
            warn.append(f'{EVENTS[k][2]}, {KABS[kab]}: {c["share_inside"] * 100:.0f}% of detected flood lies in reported districts')
    return fail


def _paint(res, values, fill=np.nan):
    nx, ny, _, _ = grid()
    out = np.full(ny * nx, fill, dtype=np.float32)
    out[res['idx']] = values
    return out.reshape(ny, nx)


def _hillshade(z, az=315, alt=40, zf=3.0):
    dy = STEP * M_DEG
    dx = dy * np.cos(np.radians((S + N) / 2))
    gy, gx = np.gradient(z.astype(float) * zf, dy, dx)
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    a, b = np.radians(360 - az + 90), np.radians(alt)
    return np.clip(np.sin(b) * np.sin(slope) + np.cos(b) * np.cos(slope) * np.cos(a - aspect), 0, 1)


SCALE = 450000
GRID_STEP = 1 / 6
SCALE_TICKS = (0, 5, 10, 20)
WATER = '#cfe2ee'
RIVER_MAP = '#7fa8c6'
LOW_MAP = '#f4f2ed'
UPLAND_MAP = '#d5c9ae'
NEIGH_FILL = '#e4e1db'
NEIGH_EDGE = '#a19b93'
DIST_LINE = '#5b554f'
REG_LINE = '#262321'
EV_A = '#5ab4e0'
EV_B = '#9b6fc2'
EV_AB = '#16397f'
NOOBS = '#8b8b8b'
OUT_MAP = '#e2e2e2'
NAME_EN = {'JAWA TENGAH': 'Central Java', 'JAWA TIMUR': 'East Java', 'JAWA BARAT': 'West Java'}
SOURCES = ['Sentinel-1 and Sentinel-2 (Copernicus, ESA); Cloud Score+',
           'NASADEM; MERIT Hydro; JRC Global Surface Water; ESA WorldCover 2021',
           'Administrative boundaries: Kemendagri (2020); Natural Earth']


def en_name(n):
    n = str(n).strip().upper()
    if n in NAME_EN:
        return NAME_EN[n]
    if n.startswith('KOTA '):
        return n[5:].title() + ' City'
    return n.title()


def _pole(mask, lon=None, lat=None):
    from scipy.ndimage import distance_transform_edt
    if lon is None:
        nx, ny, lon, lat = grid()
    rs, cs = np.nonzero(mask)
    r0, r1, c0, c1 = rs.min(), rs.max() + 1, cs.min(), cs.max() + 1
    d = distance_transform_edt(np.pad(mask[r0:r1, c0:c1], 1))[1:-1, 1:-1]
    rr, cc = np.unravel_index(np.argmax(d), d.shape)
    return lon[c0 + cc], lat[r0 + rr], float(d.max())


def _coarse_mask(rings_list, ext, res_deg):
    from matplotlib.path import Path
    x0, x1, y0, y1 = ext
    lon = np.arange(x0 + res_deg / 2, x1, res_deg)
    lat = np.arange(y1 - res_deg / 2, y0, -res_deg)
    X, Y = np.meshgrid(lon, lat)
    pts = np.c_[X.ravel(), Y.ravel()]
    m = np.zeros(len(pts), bool)
    for r in rings_list:
        r = np.asarray(r)
        if len(r) < 3 or r[:, 0].max() < x0 or r[:, 0].min() > x1 or r[:, 1].max() < y0 or r[:, 1].min() > y1:
            continue
        m ^= Path(r).contains_points(pts)
    return m.reshape(X.shape), lon, lat


def _center(bounds):
    allr = np.vstack([np.asarray(r) for k in bounds['kabs'] for r in k['rings']])
    return (allr[:, 0].min() + allr[:, 0].max()) / 2, (allr[:, 1].min() + allr[:, 1].max()) / 2


def _base_rgba(res):
    nx, ny, _, _ = grid()
    aoi = res['aoi']
    img = np.zeros((ny, nx, 4))
    img[aoi, :3] = to_rgb(UPLAND_MAP)
    img[res['low'], :3] = to_rgb(LOW_MAP)
    hs = _hillshade(res['d']['elev'])
    shade = 0.84 + 0.16 * hs
    img[aoi, :3] *= shade[aoi][:, None]
    perm = aoi & (res['d']['gsw'] >= PERM)
    img[perm, :3] = to_rgb(WATER)
    riv = aoi & (res['d']['upa'] >= np.log10(300))
    img[riv, :3] = to_rgb(RIVER_MAP)
    img[aoi, 3] = 1.0
    return img


def _main_sheet(res, bounds, img):
    sh = Sheet()
    lon_c, lat_c = _center(bounds)
    ax = sh.main_map(lon_c, lat_c, SCALE, WATER)
    for c in bounds['ctx']:
        fill_rings(ax, c['rings'], NEIGH_FILL, ec=NEIGH_EDGE, lw=0.35, z=2)
    for c in bounds['water']:
        fill_rings(ax, c['rings'], WATER, ec=NEIGH_EDGE, lw=0.3, z=2)
    ax.imshow(img, extent=(W, E, S, N), interpolation='nearest', zorder=3)
    line_rings(ax, [r for k in bounds['kec'] for r in k['rings']], colors=DIST_LINE, linewidths=0.4, linestyles=[(0, (2.6, 1.6))], zorder=5)
    line_rings(ax, [r for k in bounds['kabs'] for r in k['rings']], colors=REG_LINE, linewidths=0.8, zorder=6)
    sh.graticule(GRID_STEP)
    ext = sh.ext
    step = 0.004
    aoi_m, mlon, mlat = _coarse_mask([r for k in bounds['kabs'] for r in k['rings']], ext, step)
    land_m, _, _ = _coarse_mask([r for k in bounds['kabs'] for r in k['rings']] + [r for c in bounds['ctx'] for r in c['rings']], ext, step)

    def occupied(lon, lat):
        j = np.clip(((lon - ext[0]) / step).astype(int), 0, aoi_m.shape[1] - 1)
        i = np.clip(((ext[3] - lat) / step).astype(int), 0, aoi_m.shape[0] - 1)
        return aoi_m[i, j]
    fx, fy, fw, fh = FRAME
    cands = [(fx + fw - 34, fy + 4.0), (fx + 34, fy + 4.0), (fx + fw - 34, fy + fh - 36), (fx + 34, fy + fh - 36)]
    (bx, by), hit = free_spot(occupied, cands, (64, 32), sh)
    blk = sh.scale_block(bx, by, SCALE_TICKS)
    BX, BY = np.meshgrid(mlon, mlat)
    bxm, bym = sh.to_mm(BX, BY)
    bmask = (bxm > blk[0] - 3) & (bxm < blk[1] + 3) & (bym > blk[2] - 3) & (bym < blk[3] + 3)
    board = LabelBoard(sh)
    board.add_mm(blk[0] - 3, blk[1] + 3, blk[2] - 3, blk[3] + 3)
    halo = [pe.withStroke(linewidth=2.4, foreground='white', alpha=0.9)]
    for i, k in enumerate(bounds['kabs']):
        m, _, _ = _coarse_mask(k['rings'], ext, step)
        board.place(ax, m, mlon, mlat, KABS[k['code']].upper(), 10.5, need=0.97, color=BLACK, fontfamily=SERIF, fontweight='bold',
                    path_effects=halo, zorder=25)
    thin = [pe.withStroke(linewidth=1.6, foreground='white', alpha=0.85)]
    nx, ny, lon, lat = grid()
    for i, k in enumerate(bounds['kec']):
        board.place(ax, res['kec_id'] == i + 1, lon, lat, en_name(k['name']), 5.7, need=0.85, color='#3b3631', fontfamily=SERIF, path_effects=thin, zorder=24)
    for c in bounds['ctx']:
        m, _, _ = _coarse_mask(c['rings'], ext, step)
        board.place(ax, m & ~bmask, mlon, mlat, en_name(c['name']).upper(), 7.6, color='#6f6a63', fontfamily=SERIF, zorder=20)
    board.place(ax, ~land_m & ~bmask, mlon, mlat, 'Java Sea', 9.5, color='#3f6f95', fontfamily=SERIF, fontstyle='italic', zorder=20)
    if hit > 0:
        sh.overflow.append(f'scale block overlaps the study area ({hit * 100:.0f}% of its area)')
    return sh


def _insets(sh, bounds):
    java = [k for k in bounds['ins'] if k['prov'] in ('31', '32', '33', '34', '35', '36')]
    study = set(KABS)

    def island(sh_, rect):
        def draw(ax):
            fill_rings(ax, bounds['world'], INSET_LAND, ec=INSET_EDGE, lw=0.25)
            fill_rings(ax, [r for k in java if k['prov'] == '33' for r in k['lo']], HILITE, ec=HILITE, lw=0.2, z=3)
            red_box(ax, sh.ext, lw=0.8)
            kw = dict(fontsize=4.2, color='#3f6f95', fontfamily=SERIF, fontstyle='italic', ha='center', va='center', zorder=40, clip_on=True)
            ax.text(110.6, -4.9, 'Java Sea', **kw)
            ax.text(109.6, -10.2, 'Indian Ocean', **kw)
        sh_.inset(rect, (110.0, -7.3), 11.0, 5.0, draw)

    def province(sh_, rect):
        def draw(ax):
            fill_rings(ax, bounds['world'], INSET_LAND, ec=INSET_EDGE, lw=0.25)
            for k in java:
                if k['prov'] in ('32', '33', '34', '35'):
                    fill_rings(ax, k['lo'] if k['code'] not in study else k['hi'], HILITE if k['code'] in study else INSET_LAND,
                               ec='#b3b3b3', lw=0.12, z=3)
            red_box(ax, sh.ext, lw=0.8)
            kw = dict(fontsize=4.0, color='#5a5a5a', fontfamily=SERIF, ha='center', va='center', zorder=40, clip_on=True)
            ax.text(109.75, -7.55, 'CENTRAL JAVA', **kw)
            ax.text(109.4, -6.25, 'Java Sea', fontsize=4.2, color='#3f6f95', fontfamily=SERIF, fontstyle='italic', ha='center', va='center',
                    zorder=40, clip_on=True)
        sh_.inset(rect, (110.1, -7.0), 3.6, 1.0, draw)
    sh.insets(island, province)


def _std_parallel(lat):
    d = abs(lat)
    deg = int(d)
    mins = int(round((d - deg) * 60))
    if mins == 60:
        deg, mins = deg + 1, 0
    return f'{deg}°{mins:02d}′{"N" if lat >= 0 else "S"}'


def _info(sh):
    sh.info([('Data sources', SOURCES), ('Grid system', ['Geographic grid, WGS 84']),
             ('Projection', [f'Equidistant cylindrical, standard parallel {_std_parallel(sh.lat_c)}'])])


def map_events(res, bounds, out):
    img = _base_rgba(res)
    fa, fb = res['fr']['A'] >= 0.25, res['fr']['B'] >= 0.25
    low = res['low']
    nobs = low & ~(res['ob']['A'] & res['ob']['B'])
    show_nobs = nobs.sum() > 0.002 * low.sum()
    if show_nobs:
        nx, ny, _, _ = grid()
        ii, jj = np.indices((ny, nx))
        stripe = nobs & ((ii + jj) % 7 == 0)
        img[stripe, :3] = to_rgb(NOOBS)
    for m, col in ((fa & ~fb, EV_A), (fb & ~fa, EV_B), (fa & fb, EV_AB)):
        img[m, :3] = to_rgb(col)
    sh = _main_sheet(res, bounds, img)
    sh.title(['FLOOD EXTENT IN DEMAK,', 'KUDUS AND PATI REGENCIES,', 'CENTRAL JAVA', '2024 AND 2026'])
    _insets(sh, bounds)
    _info(sh)
    sh.gap(1.2)
    sh.heading('LEGEND')
    items = [('fill', {'fc': EV_A}, f'Flooded in {EVENTS["A"][2]} only'), ('fill', {'fc': EV_B}, f'Flooded in {EVENTS["B"][2]} only'),
             ('fill', {'fc': EV_AB}, 'Flooded in both events')]
    if show_nobs:
        items.append(('fill', {'fc': LOW_MAP, 'hatch': '////', 'ec': NOOBS}, 'Lowland not observed in one of the events'))
    sh.legend(items, cols=1, size=6.8, vpad=1.9)
    sh.gap(0.4)
    items = [('fill', {'fc': LOW_MAP}, 'Lowland, not flooded'), ('fill', {'fc': UPLAND_MAP}, 'Upland, not checked'),
             ('fill', {'fc': WATER}, 'Permanent water, sea'), ('line', {'color': RIVER_MAP, 'lw': 1.6, 'bg': LOW_MAP}, 'River'),
             ('line', {'color': REG_LINE, 'lw': 0.9}, 'Regency boundary'), ('line', {'color': DIST_LINE, 'lw': 0.5, 'ls': (0, (2.6, 1.6))}, 'District boundary'),
             ('fill', {'fc': NEIGH_FILL, 'ec': NEIGH_EDGE}, 'Neighbouring regency'), ('fill', {'fc': 'none', 'ec': BOX_RED, 'lw': 0.8}, 'Extent of the main map')]
    sh.legend(items, size=6.8, vpad=1.9)
    rows = []
    ta = tb = 0.0
    for (name, ha_a, *_), (_, ha_b, *__) in zip(res['kab_stats']['A'], res['kab_stats']['B']):
        rows.append((name, f'{ha_a:,.0f}', f'{ha_b:,.0f}'))
        ta += ha_a
        tb += ha_b
    rows.append(('Total', f'{ta:,.0f}', f'{tb:,.0f}'))
    sh.gap(0.4)
    sh.heading('Flooded lowland (ha)', size=7.2, after=1.0)
    sh.table(['Regency', EVENTS['A'][2].replace('February–March', 'Feb–Mar'), EVENTS['B'][2].replace('January', 'Jan')], rows, [22.0, 22.0, 22.0])
    chk = []
    for k in EVENTS:
        s = res['s2'].get(k)
        yr = EVENTS[k][0][:4]
        if s and s.get('flood_cells', 0) >= 200:
            chk.append(f'{s["flood_confirmed"] * 100:.0f}% ({yr})')
    tot_in, tot_all = {}, {}
    for (k, kab), c in res['kec_check'].items():
        if c['total_ha'] > 0:
            tot_in[k] = tot_in.get(k, 0) + c['share_inside'] * c['total_ha']
            tot_all[k] = tot_all.get(k, 0) + c['total_ha']
    rep = [f'{tot_in[k] / tot_all[k] * 100:.0f}% ({EVENTS[k][0][:4]})' for k in EVENTS if tot_all.get(k)]
    vv = f'{"−" if VV_MAX < 0 else ""}{abs(VV_MAX):.0f}'
    txt = (f'Flooded: Sentinel-1 VV backscatter at least {abs(Z_MAX)} robust standard deviations below the same weeks of '
           f'{BASE_YEARS[0]}–{BASE_YEARS[-1]} (2024 excluded) and below {vv} dB, checked only on lowland (slope up to {SLOPE_MAX:.0f}°, '
           f'up to {HAND_MAX:.0f} m above drainage). Areas sum the flooded share of 0.0005° cells; the map shows cells at least a quarter flooded. ')
    if chk:
        txt += f'Sentinel-2 check: {" and ".join(chk)} of the flood cells were water in a clear image taken within {S2_GAP_DAYS} days. '
    if rep:
        txt += f'News check: {" and ".join(rep)} of the detected flood lay in districts named in news reports. '
    txt += 'Radar misses water among buildings and under trees, so areas are lower bounds.'
    sh.notes(txt, size=5.9)
    return sh.save(out)


def map_susceptibility(res, bounds, out):
    img = _base_rgba(res)
    cls = _paint(res, res['cls'].astype(np.float32))
    m = np.isfinite(cls)
    cols = np.array([to_rgb(c) for c in CLASS_COL])
    hs = _hillshade(res['d']['elev'])
    img[m, :3] = cols[cls[m].astype(int)] * (0.88 + 0.12 * hs[m])[:, None]
    outside = res['low'] & ~m & ~(res['aoi'] & (res['d']['gsw'] >= PERM))
    show_out = outside.sum() > 0.002 * res['low'].sum()
    img[outside, :3] = to_rgb(OUT_MAP)
    sh = _main_sheet(res, bounds, img)
    sh.title(['FLOOD SUSCEPTIBILITY IN', 'DEMAK, KUDUS AND PATI', 'REGENCIES, CENTRAL JAVA', '2026'])
    _insets(sh, bounds)
    _info(sh)
    sh.gap(1.2)
    sh.heading('LEGEND')
    tw = sum(b_[1] for b_ in res['by_class'])
    items = [('fill', {'fc': CLASS_COL[j]}, f'{CLASS_NAMES[j]} ({CLASS_NOTE[j].replace(" of the lowland", "").replace("remaining", "other")})') for j in range(4)]
    sh.legend(items, size=6.8, vpad=1.9)
    sh.gap(0.4)
    items = []
    if show_out:
        items.append(('fill', {'fc': OUT_MAP}, 'Lowland outside the model'))
    items += [('fill', {'fc': UPLAND_MAP}, 'Upland, not modelled'), ('fill', {'fc': WATER}, 'Permanent water, sea'),
              ('line', {'color': RIVER_MAP, 'lw': 1.6, 'bg': LOW_MAP}, 'River'),
              ('line', {'color': REG_LINE, 'lw': 0.9}, 'Regency boundary'), ('line', {'color': DIST_LINE, 'lw': 0.5, 'ls': (0, (2.6, 1.6))}, 'District boundary'),
              ('fill', {'fc': NEIGH_FILL, 'ec': NEIGH_EDGE}, 'Neighbouring regency'), ('fill', {'fc': 'none', 'ec': BOX_RED, 'lw': 0.8}, 'Extent of the main map')]
    sh.legend(items, size=6.8, vpad=1.9)
    ta = sum(b_[2] for b_ in res['by_class'])
    tb = sum(b_[3] for b_ in res['by_class'])
    rows = [(CLASS_NAMES[j], f'{wa / tw * 100:.0f}%', f'{fa / ta * 100:.0f}%', f'{fb / tb * 100:.0f}%') for j, wa, fa, fb in res['by_class']]
    rows.append(('Total', '100%', '100%', '100%'))
    sh.gap(0.4)
    sh.heading('Share of the lowland and of each flood', size=7.2, after=1.0)
    sh.table(['Class', 'Lowland', EVENTS['A'][0][:4] + ' flood', EVENTS['B'][0][:4] + ' flood'], rows, [18.0, 15.0, 16.5, 16.5])
    lo = res['loeo']
    ya, yb = EVENTS['A'][0][:4], EVENTS['B'][0][:4]
    sh.notes(f'Random forest regression with monotonic constraints on 9 terrain, drainage and land-cover drivers, trained on the flooded share '
             f'of each 0.0005° cell in both floods and averaged over 3 × 3 cells. Test across floods: trained on {ya} alone, AUC '
             f'{lo[("A", "B")]["Random forest"]["auc"]:.2f} on the {yb} flood; trained on {yb} alone, AUC {lo[("B", "A")]["Random forest"]["auc"]:.2f} '
             f'on {ya}. Height above drainage alone: {lo[("A", "B")]["Height above drainage"]["auc"]:.2f} and '
             f'{lo[("B", "A")]["Height above drainage"]["auc"]:.2f}.', size=5.9)
    return sh.save(out)


def _title(fig, text, x=0.035, y=0.95, size=25):
    fig.text(x, y, text, fontfamily=F['title'], fontsize=size, color=INK, ha='left', va='baseline')


def _footer(fig, text, y=0.02, x=0.035, size=7.4):
    fig.text(x, y, text, fontfamily=F['text'], fontsize=size, color=SOFT, ha='left', va='bottom', linespacing=1.55)


def _clean(ax, grid_y=True):
    for s_ in ('top', 'right'):
        ax.spines[s_].set_visible(False)
    for s_ in ('left', 'bottom'):
        ax.spines[s_].set_color('#a3abb3')
        ax.spines[s_].set_linewidth(0.7)
    ax.tick_params(colors=SOFT, labelsize=8.4, length=3, width=0.6)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontfamily(F['cond'])
    if grid_y:
        ax.grid(axis='y', color='#e3e7eb', linewidth=0.6)
        ax.set_axisbelow(True)
    ax.set_facecolor(PAPER)


def _ptitle(ax, text, sub=None):
    ax.annotate(text, xy=(0, 1), xycoords='axes fraction', xytext=(0, 24 if sub else 9), textcoords='offset points',
                fontsize=11.2, color=INK, fontfamily=F['semi'], ha='left', va='bottom')
    if sub:
        ax.annotate(sub, xy=(0, 1), xycoords='axes fraction', xytext=(0, 9), textcoords='offset points',
                    fontsize=8.4, color=SOFT, fontfamily=F['text'], ha='left', va='bottom')


def _legend(ax, **kw):
    leg = ax.legend(frameon=False, fontsize=8.2, **kw)
    for t in leg.get_texts():
        t.set_fontfamily(F['text'])
        t.set_color(INK)
    return leg


def charts_validation(res, bounds, out):
    fig = plt.figure(figsize=(16, 10.6), dpi=200, facecolor=PAPER)
    _title(fig, 'Checking the Flood Maps and the Model', y=0.95, size=24)
    gs = fig.add_gridspec(2, 3, left=0.05, right=0.975, top=0.83, bottom=0.085, wspace=0.3, hspace=0.62)
    sty = {'Random forest': (FLOOD, 2.0, '-'), 'Height above drainage': ('#7a8591', 1.4, (0, (4, 2))), 'Distance to river': ('#b08d57', 1.3, (0, (1.5, 1.5)))}
    for i, (tr, te) in enumerate((('A', 'B'), ('B', 'A'))):
        ax = fig.add_subplot(gs[0, i])
        for name, c in res['loeo'][(tr, te)].items():
            col, lw, ls = sty[name]
            ax.plot(c['area'] * 100, c['tpr'] * 100, color=col, linewidth=lw, linestyle=ls, label=f'{name}  (AUC {c["auc"]:.2f})')
        ax.plot([0, 100], [0, 100], color='#cdd3d9', linewidth=0.8)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xlabel('Share of lowland flagged, most susceptible first (%)', fontsize=8.4, color=SOFT)
        ax.set_ylabel(f'Share of the {EVENTS[te][2]} flood inside it (%)', fontsize=8.4, color=SOFT)
        _legend(ax, loc='lower right')
        _clean(ax)
        _ptitle(ax, f'Trained on {EVENTS[tr][2]}, tested on {EVENTS[te][2]}', 'the test flood was never shown to the model')
    ax = fig.add_subplot(gs[0, 2])
    ax.set_axis_off()
    _ptitle(ax, 'Radar against optical imagery', 'Sentinel-1 water and flood cells inside clear Sentinel-2 views')
    yy = 0.97
    for k in EVENTS:
        s = res['s2'][k]
        ax.text(0, yy, EVENTS[k][2], transform=ax.transAxes, fontsize=10, color=INK, fontfamily=F['semi'], va='top')
        if s is None:
            ax.text(0, yy - 0.075, f'No Sentinel-2 view with enough clear sky within {S2_GAP_DAYS} days\nof a Sentinel-1 pass, so no optical check.',
                    transform=ax.transAxes, fontsize=8.4, color=SOFT, fontfamily=F['text'], va='top', linespacing=1.45)
            yy -= 0.5
            continue
        ax.text(0, yy - 0.07, f'Sentinel-2 {s["s2_date"]}, Sentinel-1 {s["s1_date"]}; {s["cells"] * (STEP * M_DEG) ** 2 / 1e6:,.0f} km² of clear lowland',
                transform=ax.transAxes, fontsize=8.2, color=SOFT, fontfamily=F['text'], va='top')
        rows = [('Flood cells that are water in Sentinel-2', s['flood_confirmed']), ('Unusual water in Sentinel-2 caught as flood', s['new_water_found']),
                ('Water agreement, F1, all clear lowland', s['f1'])]
        for j, (lab, v) in enumerate(rows):
            y = yy - 0.19 - j * 0.1
            ax.text(0, y + 0.012, lab, transform=ax.transAxes, fontsize=8.2, color=INK, fontfamily=F['text'], va='bottom')
            ax.text(1.0, y + 0.012, f'{v * 100:.0f}%', transform=ax.transAxes, fontsize=8.6, color=INK, fontfamily=F['cond_b'], va='bottom', ha='right')
            ax.add_patch(Rectangle((0, y - 0.03), 1.0, 0.03, transform=ax.transAxes, facecolor='#e6ebf0', edgecolor='none'))
            ax.add_patch(Rectangle((0, y - 0.03), v, 0.03, transform=ax.transAxes, facecolor=FLOOD, edgecolor='none'))
        yy -= 0.5
    for i, k in enumerate(EVENTS):
        ax = fig.add_subplot(gs[1, i])
        rows = sorted([r for r in res['kec_stats'][k] if r[4]], key=lambda r: -r[2])[:12]
        yv = np.arange(len(rows))[::-1]
        mx = max([r[2] for r in rows] + [1])
        ax.barh(yv, [r[2] for r in rows], color=[FLOOD if r[3] else '#c4ccd4' for r in rows], height=0.62)
        for yy_, r in zip(yv, rows):
            ax.text(r[2] + mx * 0.015, yy_, f'{en_name(r[1])}, {KABS[r[0]]}  {r[2]:,.0f} ha', va='center', fontsize=7.8, color=INK, fontfamily=F['text'])
        ax.set_yticks([])
        ax.set_xlim(0, mx * 1.75)
        ax.set_xlabel('Flooded area detected (ha)', fontsize=8.4, color=SOFT)
        _clean(ax, grid_y=False)
        ax.spines['left'].set_visible(False)
        chk = [f'{KABS[kab]} {c["share_inside"] * 100:.0f}%' for (kk, kab), c in res['kec_check'].items() if kk == k]
        _ptitle(ax, f'Detected flood by district, {EVENTS[k][2]}', 'blue: named in news and BPBD reports; share inside them: ' + ', '.join(chk))
    sub = gs[1, 2].subgridspec(2, 1, hspace=0.55)
    for i, k in enumerate(EVENTS):
        ax = fig.add_subplot(sub[i, 0])
        rain = res['meta']['events'][k]['rain']
        if rain:
            ds = [dt.date.fromisoformat(d) for d, _ in rain]
            ax.bar(ds, [p for _, p in rain], width=0.85, color='#9fb4c7')
        a, b = dt.date.fromisoformat(EVENTS[k][0]), dt.date.fromisoformat(EVENTS[k][1])
        ax.axvspan(a, b, color='#e9eef3', zorder=0)
        top = max([p for _, p in rain] + [10]) * 1.15 if rain else 10
        for p in res['meta']['events'][k]['passes']:
            x = dt.date.fromisoformat(p['date'])
            ax.plot([x, x], [0, top], color=FLOOD, linewidth=1.0, linestyle=(0, (2, 1.5)))
        ax.set_ylim(0, top)
        import matplotlib.dates as mdates
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
        ax.set_ylabel('mm/day', fontsize=8.0, color=SOFT)
        _clean(ax)
        ax.annotate(EVENTS[k][2], xy=(0, 1), xycoords='axes fraction', xytext=(0, 4), textcoords='offset points', fontsize=9, color=INK, fontfamily=F['semi'], va='bottom')
        if i == 0:
            ax.annotate('Rainfall and radar passes', xy=(0, 1), xycoords='axes fraction', xytext=(0, 34), textcoords='offset points',
                        fontsize=11.2, color=INK, fontfamily=F['semi'], va='bottom')
            ax.annotate('CHIRPS area-mean daily rainfall; dashed lines are Sentinel-1 passes', xy=(0, 1), xycoords='axes fraction', xytext=(0, 20),
                        textcoords='offset points', fontsize=8.4, color=SOFT, fontfamily=F['text'], va='bottom')
    _footer(fig, 'AUC is the probability that a flooded hectare was ranked above a dry one (area-weighted). Lowland only, so hills do not inflate the score. '
            'Optical check: water when MNDWI > 0 on Cloud Score+ clear pixels.', y=0.022, size=7.4)
    fig.savefig(out, dpi=200, facecolor=PAPER)
    plt.close(fig)
    return out


def charts_drivers(res, out):
    fig = plt.figure(figsize=(16, 9), dpi=200, facecolor=PAPER)
    _title(fig, 'What Makes a Place Flood-Prone Here', y=0.935, size=24)
    gs = fig.add_gridspec(2, 4, left=0.19, right=0.975, top=0.8, bottom=0.13, wspace=0.36, hspace=0.62, width_ratios=[1.25, 1, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    imp = res['imp']
    lab = {n: l for n, l, u in FEATURES}
    units = {n: u for n, l, u in FEATURES}
    yy = np.arange(len(imp))[::-1]
    ax.barh(yy, [r[1] for r in imp], color=[FLOOD if i < 6 else '#c4ccd4' for i in range(len(imp))], height=0.62,
            xerr=[r[2] for r in imp], error_kw={'elinewidth': 0.6, 'ecolor': '#6b7681'})
    ax.set_yticks(yy)
    ax.set_yticklabels([lab[r[0]] for r in imp])
    ax.set_xlabel('Drop in AUC when the driver is shuffled', fontsize=8.4, color=SOFT)
    ax.axvline(0, color='#a3abb3', linewidth=0.7)
    _clean(ax, grid_y=False)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color='#e3e7eb', linewidth=0.6)
    for t in ax.get_yticklabels():
        t.set_fontfamily(F['text'])
        t.set_color(INK)
        t.set_fontsize(8.8)
    _ptitle(ax, 'Driver importance', 'permutation test, both floods combined')
    for i, name in enumerate(list(res['pdp'])[:6]):
        ax = fig.add_subplot(gs[i // 3, 1 + i % 3])
        g, a = res['pdp'][name]
        ax.plot(g, a * 100, color=FLOOD, linewidth=1.8)
        ax.fill_between(g, 0, a * 100, color=FLOOD, alpha=0.08)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(units[name], fontsize=8.4, color=SOFT)
        if i % 3 == 0:
            ax.set_ylabel('Predicted flooded share (%)', fontsize=8.4, color=SOFT)
        _clean(ax)
        _ptitle(ax, SHORT[name])
    _footer(fig, 'Partial dependence: average predicted flooded share of a lowland cell when one driver is varied and the others keep their observed values. '
            'Target: mean flooded share in the two events.', y=0.025, size=7.4)
    fig.savefig(out, dpi=200, facecolor=PAPER)
    plt.close(fig)
    return out


def report(res, path=None):
    meta = res['meta']
    L = [f'FLOOD EXTENT AND SUSCEPTIBILITY, {AREA_NAME.upper()}', f'Made {meta.get("made", "")}; cells of {STEP} degree', '']
    for k in EVENTS:
        L.append(f'{EVENTS[k][2]} ({EVENTS[k][0]} to {EVENTS[k][1]}):')
        for p, ha in zip(meta['events'][k]['passes'], res['pass_ha'][k]):
            L.append(f'  Sentinel-1 {p["date"]} orbit {p["orbit"]} {p["pass"].lower()}: covers {p["cover"] * 100:.0f}%, {p["n_base"]} baseline images, '
                     f'{ha:,.0f} ha flagged in the lowland on this pass')
        for name, fha, crop, built, ppl in res['kab_stats'][k]:
            L.append(f'  {name:<6} flooded {fha:>9,.0f} ha  cropland {crop:>9,.0f} ha  built-up {built:>7,.0f} ha  residents {ppl:>9,.0f}')
        for (kk, kab), c in res['kec_check'].items():
            if kk == k:
                L.append(f'  reported district check, {KABS[kab]}: {c["share_inside"] * 100:.1f}% of detected flood inside the {c["reported"]} reported districts; '
                         f'{c["found"]} of them with at least 25 ha detected')
        s = res['s2'][k]
        if s:
            L.append(f'  Sentinel-2 {s["s2_date"]} vs Sentinel-1 {s["s1_date"]}: {s["cells"]:,} clear lowland cells; water OA {s["oa"]:.3f}, precision {s["precision"]:.3f}, '
                     f'recall {s["recall"]:.3f}, F1 {s["f1"]:.3f}; flood cells confirmed as water {s["flood_confirmed"] * 100:.1f}% of {s["flood_cells"]:,}; '
                     f'new water caught {s["new_water_found"] * 100:.1f}% of {s["new_water_cells"]:,}')
        else:
            L.append('  Sentinel-2 check: no suitable clear view')
        L.append('')
    L.append(f'Model domain: {len(res["idx"]):,} lowland cells observed in both events')
    for (tr, te), cv in res['loeo'].items():
        L.append(f'Trained on {EVENTS[tr][2]}, tested on {EVENTS[te][2]}:')
        for name, c in cv.items():
            L.append(f'  {name:<22} AUC {c["auc"]:.3f}   flood in top 10% {capture_at(c, 0.10) * 100:.1f}%   top 25% {capture_at(c, 0.25) * 100:.1f}%   '
                     f'top 50% {capture_at(c, 0.50) * 100:.1f}%')
    L.append('')
    L.append('Susceptibility classes (model trained on both events):')
    ta = sum(b[2] for b in res['by_class'])
    tb = sum(b[3] for b in res['by_class'])
    for j, wa, fa, fb in res['by_class']:
        L.append(f'  {CLASS_NAMES[j]:<10} {wa:>10,.0f} ha  holds {fa / ta * 100:5.1f}% of the 2024 flood and {fb / tb * 100:5.1f}% of the 2026 flood')
    L.append('')
    L.append(f'Driver importance (AUC drop; base AUC {res["imp_base"]:.3f}):')
    for n, m, s in res['imp']:
        L.append(f'  {n:<8} {m:.4f} +/- {s:.4f}')
    L += ['', REPORT_SOURCES, '', 'QC failures: ' + ('; '.join(res['fail']) if res['fail'] else 'none'),
          'QC warnings: ' + ('; '.join(res['warn']) if res['warn'] else 'none')]
    txt = '\n'.join(L)
    if path:
        open(path, 'w', encoding='utf-8').write(txt)
    return txt


def tables(res, folder):
    import csv
    with open(os.path.join(folder, 'flood_by_district.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['regency', 'district'] + [f'flooded_ha_{EVENTS[k][0][:4]}' for k in EVENTS] + [f'reported_{EVENTS[k][0][:4]}' for k in EVENTS])
        a, b = res['kec_stats']['A'], res['kec_stats']['B']
        for ra, rb in zip(a, b):
            w.writerow([KABS[ra[0]], en_name(ra[1]), round(ra[2], 1), round(rb[2], 1), int(ra[3]) if ra[4] else '', int(rb[3]) if rb[4] else ''])
    with open(os.path.join(folder, 'exposure_by_regency.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['event', 'regency', 'flooded_ha', 'cropland_ha', 'built_up_ha', 'residents_in_flooded_cells'])
        for k in EVENTS:
            for name, fha, crop, built, ppl in res['kab_stats'][k]:
                w.writerow([EVENTS[k][2], name, round(fha, 1), round(crop, 1), round(built, 1), round(ppl)])
    with open(os.path.join(folder, 'model_validation.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['trained_on', 'tested_on', 'model', 'auc', 'flood_in_top10pct', 'flood_in_top25pct', 'flood_in_top50pct'])
        for (tr, te), cv in res['loeo'].items():
            for name, c in cv.items():
                w.writerow([EVENTS[tr][2], EVENTS[te][2], name, round(c['auc'], 4)] + [round(capture_at(c, q) * 100, 2) for q in (0.1, 0.25, 0.5)])


def _thin(c, n=2001):
    x = np.linspace(0, 1, n)
    return {'area': x, 'tpr': np.interp(x, c['area'], c['tpr']), 'fpr': np.interp(x, c['area'], c['fpr']), 'auc': c['auc']}


def export_figdata(res, path):
    import pickle, gzip
    drop = ('raw', 'X', 'y', 'wt', 'pop', 'aoi', 'land', 'lakes', 'kab_id', 'kec_id', 'cha', 'dom', 'd', 'fr', 'ob', 'loeo', 'idx')
    out = {k: v for k, v in res.items() if k not in drop}
    out['idx'] = res['idx'].astype(np.int32)
    out['d'] = {k: res['d'][k].astype(np.float32) for k in ('elev', 'upa', 'gsw')}
    out['fr'] = {k: np.round(v * 4).astype(np.uint8) for k, v in res['fr'].items()}
    out['ob'] = res['ob']
    out['loeo'] = {k: {m: _thin(c) for m, c in cv.items()} for k, cv in res['loeo'].items()}
    with gzip.open(path, 'wb', compresslevel=6) as fh:
        pickle.dump(out, fh, protocol=4)
    return path


def load_figdata(path, bounds):
    import pickle, gzip
    with gzip.open(path, 'rb') as fh:
        res = pickle.load(fh)
    nx, ny, lon, lat = grid()
    res['fr'] = {k: v / 4.0 for k, v in res['fr'].items()}
    kab_id = np.zeros((ny, nx), np.int16)
    for i, k in enumerate(bounds['kabs']):
        kab_id[rasterize(k['rings'])] = i + 1
    res['kab_id'], res['aoi'] = kab_id, kab_id > 0
    land = res['aoi'].copy()
    for c in bounds['ctx']:
        land |= rasterize(c['rings'])
    lakes = np.zeros((ny, nx), bool)
    for c in bounds['water']:
        lakes |= rasterize(c['rings'])
    res['land'], res['lakes'] = land & ~lakes, lakes
    kec_id = np.zeros((ny, nx), np.int16)
    for i, k in enumerate(bounds['kec']):
        kec_id[rasterize(k['rings'])] = i + 1
    kec_id[~res['aoi']] = 0
    res['kec_id'] = kec_id
    res['cha'] = cell_ha()
    return res


if __name__ == '__main__':
    import sys
    import ee
    fonts = load_fonts('fonts')
    bounds = load_boundaries('admin')
    out = 'flood_demak_kudus_pati'
    os.makedirs(out, exist_ok=True)
    os.makedirs('raw_data', exist_ok=True)
    raw = os.path.join('raw_data', 'flood_raw.npz')
    if not os.path.exists(raw):
        ee.Authenticate()
        ee_extract(bounds, raw, PROJECT)
    res = analyse(raw, bounds)
    print(report(res, os.path.join(out, '05_report.txt')))
    if res['fail']:
        sys.exit('QC failed, figures not drawn: ' + '; '.join(res['fail']))
    map_events(res, bounds, os.path.join(out, '01_flood_events.png'))
    map_susceptibility(res, bounds, os.path.join(out, '02_susceptibility.png'))
    charts_validation(res, bounds, os.path.join(out, '03_validation.png'))
    charts_drivers(res, os.path.join(out, '04_drivers.png'))
    tables(res, out)
