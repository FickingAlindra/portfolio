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
KAB = '6403'
REGION_NAME = 'Berau Regency'
W, S, E, N = 116.17, 1.00, 119.00, 2.61
STEP = 0.001
COARSE = 0.004
TILE = 1000
STATES = (2013, 2019, 2025)
HORIZON = 6
HANSEN = 'UMD/hansen/global_forest_change_2025_v1_13'
PRIMARY = 'UMD/GLAD/PRIMARY_HUMID_TROPICAL_FORESTS/v1'
BURN = 'MODIS/061/MCD64A1'
GHSL = 'JRC/GHSL/P2023A/GHS_BUILT_S/'
WORLDPOP = 'WorldPop/GP/100m/pop'
WORLDPOP_NEW = 'WorldPop/GP/100m/R2025A/v1/pop'
WDPA = 'WCMC/WDPA/current/polygons'
GRIP = 'projects/sat-io/open-datasets/GRIP4/South-East-Asia'
DEM = 'NASA/NASADEM_HGT/001'
MERIT = 'MERIT/Hydro/v1_0_1'
EPOCH = {2013: 2010, 2019: 2015, 2025: 2020}
POPYEAR = {2013: 2013, 2019: 2019, 2025: 2020}
KAB_URL = 'https://github.com/Alf-Anas/batas-administrasi-indonesia/raw/master/2020/Batas%20Kabupaten%20SHP.zip'
KEC_URL = 'https://github.com/Alf-Anas/batas-administrasi-indonesia/raw/master/2020/Batas%20Kecamatan%20SHP.zip'
NE_URL = 'https://github.com/nvkelso/natural-earth-vector/raw/master/geojson/ne_50m_admin_0_countries.geojson'
FONT_URL = 'https://github.com/google/fonts/raw/main/ofl/'
FONT_FILES = {'Newsreader': 'newsreader/Newsreader%5Bopsz,wght%5D.ttf',
              'IBM Plex Sans': 'ibmplexsans/IBMPlexSans%5Bwdth,wght%5D.ttf'}
M_DEG = 111320.0
POP_OLD = True
EDGE_PX = 128
FAR_PX = 256

FEATURES = [('d_edge', 'Distance to non-forest', 'km'),
            ('nf1k', 'Non-forest land within 1 km', '%'),
            ('rl1k', 'Tree cover loss within 1 km, last 5 years', '%'),
            ('d_loss', 'Distance to tree cover loss, last 5 years', 'km'),
            ('fire', 'Years with fire, last 10 years', 'years'),
            ('d_set', 'Distance to settlement', 'km'),
            ('pop5k', 'Population within 5 km', 'log10 people'),
            ('d_road', 'Distance to road', 'km'),
            ('d_river', 'Distance to river', 'km'),
            ('elev', 'Elevation', 'm'),
            ('slope', 'Slope', 'degrees'),
            ('hand', 'Height above nearest drainage', 'm'),
            ('prot', 'Protected area', 'yes/no')]
FNAMES = [f[0] for f in FEATURES]
SHORT = {'d_edge': 'Distance to non-forest', 'nf1k': 'Non-forest within 1 km', 'rl1k': 'Recent loss within 1 km',
         'd_loss': 'Distance to recent loss', 'fire': 'Fire years, last 10', 'd_set': 'Distance to settlement',
         'pop5k': 'Population within 5 km', 'd_road': 'Distance to road', 'd_river': 'Distance to river',
         'elev': 'Elevation', 'slope': 'Slope', 'hand': 'Height above drainage', 'prot': 'Protected area'}

CLASS_EDGES = (0.05, 0.15, 0.35)
CLASS_NAMES = ['Very high', 'High', 'Moderate', 'Low']
CLASS_NOTE = ['highest 5% of forest', 'next 10%', 'next 20%', 'remaining 65%']
CLASS_COL = ['#9e1b32', '#e0703a', '#efc75e', '#cfdcc0']
LOST_NEW = '#5b4b43'
LOST_OLD = '#c9beb0'
OTHER = '#ece8e1'
SEA = '#e3ebef'
RIVER = '#8fb3ca'
NEIGH = '#e2dfd8'
PROT = '#2e5e3a'
INK = '#22201e'
SOFT = '#5f5a55'
FAINT = '#9b958e'
PAPER = '#fbfaf7'
INSET_PROVS = ('61', '62', '63', '64', '65')
F = {}


def _fetch(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def load_fonts(folder='fonts', source=None):
    from fontTools.ttLib import TTFont
    from fontTools.varLib import instancer
    os.makedirs(folder, exist_ok=True)
    plan = {'Newsreader': [({'wght': 500, 'opsz': 36}, 'title', False), ({'wght': 400, 'opsz': 14}, 'serif', True)],
            'IBM Plex Sans': [({'wght': 400, 'wdth': 100}, 'text', False), ({'wght': 600, 'wdth': 100}, 'semi', False),
                              ({'wght': 400, 'wdth': 85}, 'cond', False), ({'wght': 600, 'wdth': 85}, 'cond_b', False)]}
    for fam, rel in FONT_FILES.items():
        for axes, key, italic in plan[fam]:
            name = f'{fam} {key}'
            out = os.path.join(folder, name.replace(' ', '') + '.ttf')
            if not os.path.exists(out):
                r = rel.replace('%5B', '-Italic%5B') if italic else rel
                if source:
                    src = os.path.join(source, r.replace('%5B', '[').replace('%5D', ']'))
                else:
                    src = _fetch(FONT_URL + r, os.path.join(folder, r.split('/')[-1].replace('%5B', '[').replace('%5D', ']')))
                vf = TTFont(src)
                tags = {a.axisTag for a in vf['fvar'].axes}
                st = instancer.instantiateVariableFont(vf, {k: v for k, v in axes.items() if k in tags})
                for rec in st['name'].names:
                    if rec.nameID in (1, 4, 16):
                        rec.string = name
                    elif rec.nameID == 6:
                        rec.string = name.replace(' ', '')
                    elif rec.nameID in (2, 17):
                        rec.string = 'Regular'
                st['OS/2'].usWeightClass = 400
                st['OS/2'].fsSelection = (st['OS/2'].fsSelection & ~0b1100001) | 0b1000000
                st['head'].macStyle = 0
                st.save(out)
            fm.fontManager.addfont(out)
            F[key] = name
    F['serif_i'] = F['serif']
    sheet_fonts(folder, source)
    mpl.rcParams['font.family'] = F['text']
    mpl.rcParams['axes.unicode_minus'] = False
    return F


def _read_shp(zpath, folder):
    import shapefile
    names = zipfile.ZipFile(zpath).namelist()
    shp = [n for n in names if n.lower().endswith('.shp')][0]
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
    rk = _read_shp(kz, os.path.join(folder, 'kab'))
    region, neigh, ins = None, [], []
    for sr in rk.iterShapeRecords():
        b = sr.shape.bbox
        pc = str(sr.record['Kode_Kab']).strip()[:2]
        if pc in INSET_PROVS:
            rr = _rings(sr.shape)
            lo = [q for q in (simplify(r, 0.03) for r in rr) if q is not None and np.ptp(q[:, 0]) + np.ptp(q[:, 1]) > 0.12]
            hi = [q for q in (simplify(r, 0.01) for r in rr) if q is not None and np.ptp(q[:, 0]) + np.ptp(q[:, 1]) > 0.04]
            ins.append({'code': str(sr.record['Kode_Kab']).strip(), 'prov': pc, 'lo': lo, 'hi': hi})
        if b[2] < W - 1 or b[0] > E + 1 or b[3] < S - 1 or b[1] > N + 1:
            continue
        code = str(sr.record['Kode_Kab']).strip()
        if not code:
            continue
        item = {'code': code, 'name': str(sr.record['Kab_Kota']).strip(), 'rings': _rings(sr.shape)}
        if code == KAB:
            region = item
        else:
            neigh.append(item)
    if region is None:
        raise RuntimeError('Region ' + KAB + ' not found in boundary file')
    rc = _read_shp(cz, os.path.join(folder, 'kec'))
    kec = []
    for sr in rc.iterShapeRecords():
        if str(sr.record['Kode_Kab']).strip() == KAB:
            kec.append({'code': str(sr.record['Kode_Kec']).strip(), 'name': str(sr.record['Kecamatan']).strip(), 'rings': _rings(sr.shape)})
    if not kec:
        raise RuntimeError('No districts found for ' + KAB)
    gj = json.load(open(nf, encoding='utf-8'))
    world = []
    for ft in gj['features']:
        g = ft['geometry']
        polys = g['coordinates'] if g['type'] == 'MultiPolygon' else [g['coordinates']]
        for poly in polys:
            r = np.asarray(poly[0], dtype=float)
            if r[:, 0].max() > 90 and r[:, 0].min() < 150 and r[:, 1].max() > -15 and r[:, 1].min() < 25:
                world.append(r)
    return {'region': region, 'neigh': neigh, 'kec': sorted(kec, key=lambda k: k['code']), 'world': world, 'ins': ins}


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


def upsample(a, order=1):
    from scipy.ndimage import map_coordinates
    nx, ny, lon, lat = grid()
    cy = (N - lat) / COARSE - 0.5
    cx = (lon - W) / COARSE - 0.5
    CY, CX = np.meshgrid(cy, cx, indexing='ij')
    return map_coordinates(a.astype(np.float32), [CY, CX], order=order, mode='nearest')


def _ring_area(r):
    x, y = r[:, 0], r[:, 1]
    return 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])


def _ee_geometry(ee, rings):
    from matplotlib.path import Path
    outers, holes = [], []
    for r in rings:
        r = np.asarray(r, dtype=float)
        if len(r) < 4:
            continue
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
            'affineTransform': {'scaleX': step, 'shearX': 0, 'translateX': round(x0, 6),
                                'shearY': 0, 'scaleY': -step, 'translateY': round(y0, 6)},
            'crsCode': 'EPSG:4326'}


def _pull(ee, img, x0, y0, nx, ny, step, depth=0):
    for k in range(3):
        try:
            a = ee.data.computePixels({'expression': img, 'fileFormat': 'NUMPY_NDARRAY',
                                       'grid': _gridspec(x0, y0, nx, ny, step)})
            return {n: np.array(a[n]) for n in a.dtype.names}
        except Exception as ex:
            msg = str(ex)
            heavy = any(s in msg.lower() for s in ('request size', 'too large', 'memory', 'timed out', 'deadline',
                                                    'capacity', 'too many', 'computation'))
            if heavy and depth < 3 and min(nx, ny) > 64:
                print(f'    splitting {nx}x{ny} block: {msg[:100]}')
                hx, hy = nx // 2, ny // 2
                q = {}
                for ox, oy, sx, sy in [(0, 0, hx, hy), (hx, 0, nx - hx, hy), (0, hy, hx, ny - hy), (hx, hy, nx - hx, ny - hy)]:
                    q[(ox, oy)] = _pull(ee, img, x0 + ox * step, y0 - oy * step, sx, sy, step, depth + 1)
                return {n: np.vstack([np.hstack([q[(0, 0)][n], q[(hx, 0)][n]]), np.hstack([q[(0, hy)][n], q[(hx, hy)][n]])])
                        for n in q[(0, 0)]}
            if k == 2:
                raise
            print(f'    retry {k + 1}: {msg[:140]}')
            time.sleep(20 * (k + 1))


def _projs(ee):
    fine = ee.Projection('EPSG:4326', [STEP, 0, W, 0, -STEP, N])
    coarse = ee.Projection('EPSG:4326', [COARSE, 0, W, 0, -COARSE, N])
    return fine, coarse


def _dist(mask, proj, n, step):
    m = mask.unmask(0).gt(0).reproject(proj)
    d2 = m.fastDistanceTransform(n).reproject(proj)
    return d2.unmask(n * n).min(n * n).sqrt().multiply(step * M_DEG)


def _primary(ee):
    h = ee.Image(HANSEN)
    p30 = h.projection()
    prim = ee.ImageCollection(PRIMARY).mosaic().select(0).unmask(0).eq(1).setDefaultProjection(p30)
    return h, p30, prim


def fine_static(ee):
    fine, _ = _projs(ee)
    h, p30, prim = _primary(ee)
    land = h.select('datamask').eq(1)
    p01 = prim.And(land).toFloat().setDefaultProjection(p30).reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject(fine)
    dem = ee.Image(DEM).select('elevation')
    elev = dem.toFloat().reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject(fine)
    slope = ee.Terrain.slope(dem).reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject(fine)
    merit = ee.Image(MERIT)
    hand = merit.select('hnd').resample('bilinear').reproject(fine)
    upa = merit.select('upa').reproject(fine)
    return ee.Image.cat([
        p01.multiply(16).round().unmask(0).toUint8().rename('p01'),
        elev.round().unmask(0).toInt16().rename('elev'),
        slope.multiply(10).round().unmask(0).toUint16().rename('slope'),
        hand.multiply(10).round().unmask(0).min(65535).toUint16().rename('hand'),
        upa.max(0.001).log10().multiply(1000).add(3000).round().unmask(0).toUint16().rename('upa')])


def coarse_static(ee, big):
    _, coarse = _projs(ee)
    merit = ee.Image(MERIT)
    riv = merit.select('upa').gte(100).reduceResolution(ee.Reducer.max(), maxPixels=1024).reproject(coarse)
    d_river = _dist(riv, coarse, FAR_PX, COARSE)
    roads = ee.FeatureCollection(GRIP).filterBounds(big)
    rd = ee.Image(0).byte().paint(roads, 1, 1).reproject(coarse)
    d_road = _dist(rd, coarse, FAR_PX, COARSE)
    return ee.Image.cat([d_road.divide(10).round().unmask(0).toUint16().rename('d_road'),
                         d_river.divide(10).round().unmask(0).toUint16().rename('d_river')])


def fine_state(ee, year, big):
    fine, _ = _projs(ee)
    h, p30, prim = _primary(ee)
    ly = h.select('lossyear').unmask(0)
    land = h.select('datamask').eq(1)
    s = year - 2000
    forest = prim.And(land).And(ly.eq(0).Or(ly.gt(s)))
    lab = forest.And(ly.gt(s)).And(ly.lte(s + HORIZON))
    rec = land.And(ly.gt(s - 5)).And(ly.lte(s))
    fr = (ee.Image.cat([forest, land, lab, rec]).rename(['f', 'land', 'y', 'rec']).toFloat()
          .setDefaultProjection(p30).reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject(fine))
    f, ld, rc = fr.select('f'), fr.select('land'), fr.select('rec')
    d_edge = _dist(ld.gte(0.5).And(f.lt(0.5)), fine, EDGE_PX, STEP)
    nf1k = ld.subtract(f).max(0).focal_mean(9, 'circle', 'pixels').reproject(fine)
    rl1k = rc.focal_mean(9, 'circle', 'pixels').reproject(fine)
    d_loss = _dist(rc.gt(0), fine, EDGE_PX, STEP)
    wd = (ee.FeatureCollection(WDPA).filterBounds(big).filter(ee.Filter.lte('STATUS_YR', year))
          .filter(ee.Filter.inList('STATUS', ['Designated', 'Inscribed', 'Established'])))
    prot = ee.Image(0).byte().paint(wd, 1).reproject(fine)
    return ee.Image.cat([
        f.multiply(16).round().unmask(0).toUint8().rename('f'),
        ld.multiply(16).round().unmask(0).toUint8().rename('land'),
        fr.select('y').multiply(16).round().unmask(0).toUint8().rename('y'),
        d_edge.divide(10).round().unmask(0).toUint16().rename('d_edge'),
        nf1k.multiply(250).round().unmask(0).toUint8().rename('nf1k'),
        rl1k.multiply(10000).round().unmask(0).min(65535).toUint16().rename('rl1k'),
        d_loss.divide(10).round().unmask(0).toUint16().rename('d_loss'),
        prot.unmask(0).toUint8().rename('prot')])


def coarse_state(ee, year):
    _, coarse = _projs(ee)
    def burned(y):
        c = ee.ImageCollection(BURN).filterDate(f'{y}-01-01', f'{y + 1}-01-01').select('BurnDate')
        return ee.Image(ee.Algorithms.If(c.size().gt(0), c.max().gt(0).unmask(0), ee.Image.constant(0))).toUint8()
    fire = ee.ImageCollection([burned(y) for y in range(year - 9, year + 1)]).sum().reproject(coarse)
    built = ee.Image(GHSL + str(EPOCH[year])).select('built_surface')
    sett = built.gte(500).reduceResolution(ee.Reducer.max(), maxPixels=1024).reproject(coarse)
    d_set = _dist(sett, coarse, FAR_PX, COARSE)
    new = ee.ImageCollection(WORLDPOP_NEW).filter(ee.Filter.eq('country', 'IDN')).filter(ee.Filter.eq('year', max(POPYEAR[year], 2015)))
    if POP_OLD:
        old = ee.ImageCollection(WORLDPOP).filter(ee.Filter.eq('country', 'IDN')).filter(ee.Filter.eq('year', POPYEAR[year]))
        pop = ee.Image(ee.Algorithms.If(old.size().gt(0), old.first(), new.first())).select('population')
    else:
        pop = new.first().select('population')
    popc = pop.reduceResolution(ee.Reducer.sum(), maxPixels=1024).reproject(coarse)
    pop5 = popc.unmask(0).convolve(ee.Kernel.circle(5000, 'meters', False)).reproject(coarse).add(1).log10()
    return ee.Image.cat([fire.unmask(0).toUint8().rename('fire'),
                         d_set.divide(10).round().unmask(0).toUint16().rename('d_set'),
                         pop5.multiply(1000).round().unmask(0).toUint16().rename('pop5k')])


def annual_loss(ee, geom):
    h, p30, prim = _primary(ee)
    land = h.select('datamask').eq(1)
    ly = h.select('lossyear').unmask(0)
    area = ee.Image.pixelArea().divide(1e4)
    img = area.updateMask(prim.And(land)).addBands(ly.rename('yr'))
    grid30 = dict(crs='EPSG:4326', crsTransform=[0.00025, 0, 0, 0, -0.00025, 0], maxPixels=1e11, tileScale=8)
    res = img.reduceRegion(reducer=ee.Reducer.sum().group(groupField=1, groupName='yr'), geometry=geom, **grid30)
    rows = res.get('groups').getInfo()
    tot = area.updateMask(land).reduceRegion(reducer=ee.Reducer.sum(), geometry=geom, **grid30).getInfo()
    return {int(r['yr']): float(r['sum']) for r in rows}, float(list(tot.values())[0])


def data_dates(ee):
    last = ee.ImageCollection(BURN).aggregate_max('system:time_start').getInfo()
    return dt.datetime.fromtimestamp(last / 1000, dt.timezone.utc).strftime('%Y-%m')


def check_datasets(ee):
    items = [('image', HANSEN), ('collection', PRIMARY), ('collection', BURN), ('image', GHSL + '2010'), ('image', GHSL + '2015'),
             ('image', GHSL + '2020'), ('collection', WORLDPOP), ('collection', WORLDPOP_NEW), ('table', WDPA), ('table', GRIP),
             ('image', DEM), ('image', MERIT)]
    ok = {}
    for kind, name in items:
        try:
            if kind == 'image':
                ee.Image(name).bandNames().getInfo()
            elif kind == 'collection':
                ee.ImageCollection(name).limit(1).size().getInfo()
            else:
                ee.FeatureCollection(name).limit(1).size().getInfo()
            ok[name] = True
        except Exception as ex:
            ok[name] = False
            print(f'  cannot open {name}: {str(ex)[:120]}')
    missing = [n for n, v in ok.items() if not v and n not in (WORLDPOP, WORLDPOP_NEW)]
    if missing or not (ok[WORLDPOP] or ok[WORLDPOP_NEW]):
        raise RuntimeError('Earth Engine datasets not available: ' + ', '.join(missing or [WORLDPOP]))
    print('all Earth Engine datasets open')
    return ok


def ee_extract(bounds, out='forest_raw.npz', project=PROJECT):
    import ee
    global POP_OLD
    ee.Initialize(project=project)
    POP_OLD = check_datasets(ee)[WORLDPOP]
    nx, ny, lon, lat = grid()
    cnx, cny, _, _ = grid(COARSE)
    big = ee.Geometry.Rectangle([W - 1, S - 1, E + 1, N + 1], 'EPSG:4326', False)
    region = rasterize(bounds['region']['rings'])
    k = int(0.05 / STEP)
    tiles = []
    for ty in range(0, ny, TILE):
        for tx in range(0, nx, TILE):
            if region[max(ty - k, 0):ty + TILE + k, max(tx - k, 0):tx + TILE + k].any():
                tiles.append((tx, ty, min(TILE, nx - tx), min(TILE, ny - ty)))
    print(f'grid {nx} x {ny} cells of {STEP} deg; {len(tiles)} tiles touch {REGION_NAME}')
    t0 = time.time()
    loss_by_year, land_ha = annual_loss(ee, _ee_geometry(ee, bounds['region']['rings']))
    print(f'annual primary forest loss table ready ({time.time() - t0:.0f} s)')
    burn_last = data_dates(ee)
    print('MODIS burned area available to', burn_last)
    arrays = {}
    got = _pull(ee, coarse_static(ee, big), W, N, cnx, cny, COARSE)
    for b_, a in got.items():
        arrays['cs_' + b_] = a
    for yr in STATES:
        got = _pull(ee, coarse_state(ee, yr), W, N, cnx, cny, COARSE)
        for b_, a in got.items():
            arrays[f'c{yr}_{b_}'] = a
    print(f'coarse layers ready ({(time.time() - t0) / 60:.1f} min)')
    groups = [('static', fine_static(ee))] + [(f's{yr}', fine_state(ee, yr, big)) for yr in STATES]
    total, done = len(tiles) * len(groups), 0
    for g, img in groups:
        for (tx, ty, sx, sy) in tiles:
            got = _pull(ee, img, W + tx * STEP, N - ty * STEP, sx, sy, STEP)
            for b_, a in got.items():
                key = f'{g}_{b_}'
                if key not in arrays:
                    arrays[key] = np.zeros((ny, nx), dtype=a.dtype)
                arrays[key][ty:ty + sy, tx:tx + sx] = a
            done += 1
            print(f'  {g}: block {done}/{total} done, {(time.time() - t0) / 60:.1f} min elapsed')
    np.savez_compressed(out, **arrays,
                        loss_years=np.array(sorted(loss_by_year), dtype=np.int32),
                        loss_ha=np.array([loss_by_year[y] for y in sorted(loss_by_year)], dtype=np.float64),
                        land_ha=np.array(land_ha), burn_last=np.array(burn_last),
                        made=np.array(dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M UTC')))
    print(f'saved {out} ({os.path.getsize(out) / 1e6:.0f} MB, {(time.time() - t0) / 60:.1f} min)')
    return out


def load_raw(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def decode(raw, year):
    g, c = f's{year}_', f'c{year}_'
    return {'f': raw[g + 'f'].astype(np.int16), 'land': raw[g + 'land'].astype(np.int16), 'y': raw[g + 'y'].astype(np.int16),
            'd_edge': raw[g + 'd_edge'] / 100.0, 'nf1k': raw[g + 'nf1k'] / 2.5, 'rl1k': raw[g + 'rl1k'] / 100.0,
            'd_loss': raw[g + 'd_loss'] / 100.0, 'prot': raw[g + 'prot'].astype(float),
            'fire': upsample(raw[c + 'fire']), 'd_set': upsample(raw[c + 'd_set']) / 100.0, 'pop5k': upsample(raw[c + 'pop5k']) / 1000.0,
            'd_road': upsample(raw['cs_d_road']) / 100.0, 'd_river': upsample(raw['cs_d_river']) / 100.0,
            'elev': raw['static_elev'].astype(float), 'slope': raw['static_slope'] / 10.0, 'hand': raw['static_hand'] / 10.0}


def _sample(frac, wt, n_pos=150000, n_neg=250000, seed=1):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(frac > 0), np.flatnonzero(frac == 0)
    sp = rng.choice(pos, min(n_pos, len(pos)), replace=False)
    sn = rng.choice(neg, min(n_neg, len(neg)), replace=False)
    idx = np.concatenate([sp, sn])
    w = wt[idx] * np.concatenate([np.full(len(sp), len(pos) / max(len(sp), 1)), np.full(len(sn), len(neg) / max(len(sn), 1))])
    return idx, w / w.mean()


def fit_rf(X, y, w, n=300, seed=7):
    from sklearn.ensemble import RandomForestRegressor
    rf = RandomForestRegressor(n_estimators=n, min_samples_leaf=40, max_features=0.5, max_samples=0.5,
                               n_jobs=-1, random_state=seed)
    rf.fit(X, y, sample_weight=w)
    return rf


def _lr_x(X):
    Z = X.astype(np.float64).copy()
    for i, n in enumerate(FNAMES):
        if n.startswith('d_') or n in ('nf1k', 'rl1k'):
            Z[:, i] = np.log1p(Z[:, i])
    return Z


def fit_lr(X, frac, wt):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    Z = _lr_x(X)
    yy = np.concatenate([np.ones(len(Z)), np.zeros(len(Z))])
    ww = np.concatenate([wt * frac, wt * (1 - frac)])
    keep = ww > 0
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    m.fit(np.vstack([Z, Z])[keep], yy[keep], logisticregression__sample_weight=ww[keep] / ww[keep].mean())
    return m


def predict(model, X, kind='rf', chunk=400000):
    out = np.empty(len(X), dtype=np.float32)
    for i in range(0, len(X), chunk):
        if kind == 'rf':
            out[i:i + chunk] = model.predict(X[i:i + chunk])
        else:
            out[i:i + chunk] = model.predict_proba(_lr_x(X[i:i + chunk]))[:, 1]
    return out


def smooth(idx, values, size=3):
    from scipy.ndimage import uniform_filter
    nx, ny, _, _ = grid()
    v = np.zeros(ny * nx, np.float32)
    m = np.zeros(ny * nx, np.float32)
    v[idx], m[idx] = values, 1
    v, m = v.reshape(ny, nx), m.reshape(ny, nx)
    num, den = uniform_filter(v, size), uniform_filter(m, size)
    return (num / np.maximum(den, 1e-6)).ravel()[idx].astype(np.float32)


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


def classes(score, forest_ha):
    order = np.argsort(-score, kind='mergesort')
    cum = (np.cumsum(forest_ha[order]) - 0.5 * forest_ha[order]) / forest_ha.sum()
    cls = np.empty(len(score), dtype=np.uint8)
    cls[order] = np.searchsorted(np.array(CLASS_EDGES), cum, side='right')
    return cls


def deciles(pred, forest_ha, lost_ha, n=10):
    order = np.argsort(-pred, kind='mergesort')
    cum = (np.cumsum(forest_ha[order]) - 0.5 * forest_ha[order]) / forest_ha.sum()
    q = np.minimum((cum * n).astype(int), n - 1)
    rows = []
    for k in range(n):
        m = order[q == k]
        rows.append((k + 1, float(forest_ha[m].sum()), float((pred[m] * forest_ha[m]).sum()), float(lost_ha[m].sum())))
    return rows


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
        if name == 'prot':
            g = np.array([0.0, 1.0])
        else:
            lo, hi = np.quantile(Xs[:, j], [0.02, 0.98])
            g = np.unique(np.linspace(lo, hi, 30)) if hi > lo else np.array([lo])
        ys = []
        for v in g:
            Xp = Xs.copy()
            Xp[:, j] = v
            ys.append(float(predict(model, Xp).mean()))
        out[name] = (g, np.array(ys))
    return out


def spatial_cv(X, frac, wt, lon, lat, folds=5, seed=11):
    rng = np.random.default_rng(seed)
    blocks = (lon // 0.25).astype(int) * 1000 + (lat // 0.25).astype(int)
    ub = np.unique(blocks)
    fold_of = dict(zip(ub, rng.permutation(len(ub)) % folds))
    fold = np.array([fold_of[b] for b in blocks])
    pred = np.zeros(len(X), dtype=np.float32)
    aucs = []
    for k in range(folds):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        idx, w = _sample(frac[tr], wt[tr], 60000, 100000, seed=k)
        m = fit_rf(X[tr][idx], frac[tr][idx], w, n=120, seed=k)
        pred[te] = predict(m, X[te])
        aucs.append(curve(pred[te], wt[te] * frac[te], wt[te] * (1 - frac[te]))['auc'])
    pooled = curve(pred, wt * frac, wt * (1 - frac))['auc']
    return aucs, pooled


def analyse(raw_path, bounds, quick=False):
    raw = load_raw(raw_path)
    nx, ny, lon, lat = grid()
    region = rasterize(bounds['region']['rings'])
    kec_id = np.zeros((ny, nx), dtype=np.int16)
    for i, k in enumerate(bounds['kec']):
        kec_id[rasterize(k['rings'])] = i + 1
    kec_id[~region] = 0
    cha = cell_ha()
    LON, LAT = np.meshgrid(lon, lat)
    res = {'raw': raw, 'region': region, 'kec_id': kec_id, 'cha': cha, 'warn': [], 'fail': []}
    sets = {}
    for yr in STATES:
        d = decode(raw, yr)
        elig = region & (d['land'] >= 8) & (d['f'] >= 8)
        idx = np.flatnonzero(elig.ravel())
        X = np.column_stack([d[n].ravel()[idx] for n in FNAMES]).astype(np.float32)
        fh = (d['f'].ravel()[idx] / 16.0) * cha.ravel()[idx]
        frac = (d['y'].ravel()[idx] / np.maximum(d['f'].ravel()[idx], 1)).clip(0, 1)
        sets[yr] = {'idx': idx, 'X': X, 'forest_ha': fh, 'frac': frac.astype(np.float32), 'lost_ha': fh * frac,
                    'lon': LON.ravel()[idx], 'lat': LAT.ravel()[idx], 'kec': kec_id.ravel()[idx]}
        if len(idx) < 50000:
            raise RuntimeError(f'end of {yr}: only {len(idx):,} forest cells; the forest layers did not download correctly')
        msg = '' if yr == STATES[-1] else f', {fh.dot(frac):,.0f} ha lost in the next {HORIZON} years'
        print(f'end of {yr}: {len(idx):,} forest cells, {fh.sum() / 100:,.0f} km2 of primary forest{msg}')
    res['sets'] = sets
    c0, c1, c2 = (sets[y] for y in STATES)
    nt = 120 if quick else 200
    ns = (40000, 60000) if quick else (150000, 250000)
    t = time.time()
    idx, w = _sample(c0['frac'], c0['forest_ha'], *ns)
    rf0 = fit_rf(c0['X'][idx], c0['frac'][idx], w, n=nt)
    lr0 = fit_lr(c0['X'][idx], c0['frac'][idx], w)
    print(f'models trained on {STATES[0] + 1}-{STATES[1]} loss ({time.time() - t:.0f} s)')
    pos, neg = c1['lost_ha'], c1['forest_ha'] - c1['lost_ha']
    p_raw = predict(rf0, c1['X'])
    p_rf = smooth(c1['idx'], p_raw)
    p_lr = predict(lr0, c1['X'], 'lr')
    bench = -c1['X'][:, FNAMES.index('d_edge')]
    cv = {'Random forest': curve(p_rf, pos, neg), 'Logistic regression': curve(p_lr, pos, neg),
          'Distance to non-forest': curve(bench, pos, neg)}
    v = {'pred': p_rf, 'pred_unsmoothed_auc': curve(p_raw, pos, neg)['auc'], 'curves': cv}
    v['cls'] = classes(p_rf, c1['forest_ha'])
    v['by_class'] = [(k, float(c1['forest_ha'][v['cls'] == k].sum()), float(c1['lost_ha'][v['cls'] == k].sum())) for k in range(4)]
    v['deciles'] = deciles(p_rf, c1['forest_ha'], c1['lost_ha'])
    v['pred_total'] = float((p_rf * c1['forest_ha']).sum())
    v['obs_total'] = float(c1['lost_ha'].sum())
    v['kec'] = []
    for i, k in enumerate(bounds['kec']):
        m = c1['kec'] == i + 1
        v['kec'].append((k['name'], float(c1['forest_ha'][m].sum()), float((p_rf[m] * c1['forest_ha'][m]).sum()), float(c1['lost_ha'][m].sum())))
    pr, ob = np.array([k[2] for k in v['kec']]), np.array([k[3] for k in v['kec']])
    v['kec_r'] = float(np.corrcoef(pr, ob)[0, 1]) if len(pr) > 2 and pr.std() > 0 and ob.std() > 0 else float('nan')
    res['val'] = v
    print('held-out AUC', {k: round(c['auc'], 3) for k, c in cv.items()})
    if quick:
        res['cv_folds'], res['cv_pooled'] = [], float('nan')
    else:
        t = time.time()
        res['cv_folds'], res['cv_pooled'] = spatial_cv(c0['X'], c0['frac'], c0['forest_ha'], c0['lon'], c0['lat'])
        print('spatial cross-validation AUC', [round(a, 3) for a in res['cv_folds']], f'({time.time() - t:.0f} s)')
    idx, w = _sample(c1['frac'], c1['forest_ha'], *ns, seed=2)
    rf1 = fit_rf(c1['X'][idx], c1['frac'][idx], w, n=nt, seed=8)
    p_fc = smooth(c2['idx'], predict(rf1, c2['X']))
    fc = {'pred': p_fc, 'cls': classes(p_fc, c2['forest_ha']), 'expected_ha': float((p_fc * c2['forest_ha']).sum())}
    fc['by_class'] = [(j, float(c2['forest_ha'][fc['cls'] == j].sum())) for j in range(4)]
    fc['kec'] = []
    for i, k in enumerate(bounds['kec']):
        m = c2['kec'] == i + 1
        fc['kec'].append((k['name'], float(c2['forest_ha'][m].sum()), *[float(c2['forest_ha'][m & (fc['cls'] == j)].sum()) for j in range(4)]))
    res['fc'] = fc
    t = time.time()
    res['imp_base'], res['imp'] = importance(rf1, c1['X'], c1['lost_ha'], c1['forest_ha'] - c1['lost_ha'],
                                             repeats=1 if quick else 2, n=60000 if quick else 150000)
    res['pdp'] = pdp(rf1, c1['X'], [r[0] for r in res['imp'][:6]], n=4000 if quick else 12000)
    print(f'driver importance and partial dependence ({time.time() - t:.0f} s)')
    res['loss_years'] = raw['loss_years']
    res['loss_ha'] = raw['loss_ha']
    res['land_ha'] = float(raw['land_ha'])
    res['burn_last'] = str(raw['burn_last'])
    qc(res)
    return res


def qc(res):
    sets, fail, warn = res['sets'], res['fail'], res['warn']
    n_region = int(res['region'].sum())
    reg_ha = float(res['cha'][res['region']].sum())
    if n_region < 1_000_000:
        fail.append(f'region raster has only {n_region:,} cells')
    if abs(res['land_ha'] - reg_ha) / reg_ha > 0.08:
        warn.append(f'land area from Earth Engine ({res["land_ha"]:,.0f} ha) differs from the boundary raster ({reg_ha:,.0f} ha) by more than 8%')
    for yr in STATES:
        if len(sets[yr]['idx']) < 200_000:
            fail.append(f'end of {yr}: only {len(sets[yr]["idx"]):,} forest cells')
    for yr in STATES[:2]:
        if sets[yr]['lost_ha'].sum() < 1000:
            fail.append(f'end of {yr}: less than 1,000 ha lost in the following {HORIZON} years')
    cap = EDGE_PX * STEP * M_DEG / 1000
    for yr in STATES:
        X = sets[yr]['X']
        for j, n in enumerate(FNAMES):
            if n != 'prot' and np.nanstd(X[:, j]) == 0:
                fail.append(f'end of {yr}: driver {n} is constant')
            if not np.isfinite(X[:, j]).all():
                fail.append(f'end of {yr}: driver {n} has missing values')
        for n in ('d_edge', 'd_loss'):
            if np.mean(X[:, FNAMES.index(n)] >= cap - 0.2) > 0.9:
                fail.append(f'end of {yr}: {n} is at the distance cap almost everywhere')
    lost_tab = {int(y): h for y, h in zip(res['loss_years'], res['loss_ha'])}
    for yr, s in ((STATES[0], sets[STATES[0]]), (STATES[1], sets[STATES[1]])):
        tab = sum(lost_tab.get(y - 2000, 0) for y in range(yr + 1, yr + HORIZON + 1))
        grid_ha = s['lost_ha'].sum()
        if tab > 0 and grid_ha / tab < 0.5:
            warn.append(f'{yr + 1}-{yr + HORIZON}: forest cells hold only {grid_ha / tab * 100:.0f}% of the loss in the annual table')
    a = res['val']['curves']
    if a['Random forest']['auc'] < 0.6:
        fail.append(f'held-out AUC {a["Random forest"]["auc"]:.3f} is below 0.6')
    if a['Random forest']['auc'] <= a['Distance to non-forest']['auc']:
        warn.append('the random forest did not beat the distance-to-non-forest benchmark')
    r = res['val']['pred_total'] / max(res['val']['obs_total'], 1)
    if not 0.5 <= r <= 2:
        warn.append(f'predicted 2020-2025 loss is {r:.2f} times the observed loss')
    if HORIZON + STATES[1] - 2000 not in lost_tab:
        warn.append('no loss for the final year in the annual table')
    if res['burn_last'] < f'{STATES[-1]}-06':
        warn.append(f'MODIS burned area ends {res["burn_last"]}, so fire counts for {STATES[-1]} are incomplete')
    return fail


def _paint(res, year, layer, fill=np.nan):
    nx, ny, _, _ = grid()
    out = np.full(ny * nx, fill, dtype=np.float32)
    out[res['sets'][year]['idx']] = layer
    return out.reshape(ny, nx)


def _hillshade(z, az=315, alt=42, zf=2.5):
    dy = STEP * M_DEG
    dx = dy * np.cos(np.radians((S + N) / 2))
    gy, gx = np.gradient(z.astype(float) * zf, dy, dx)
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    a, b = np.radians(360 - az + 90), np.radians(alt)
    hs = np.sin(b) * np.sin(slope) + np.cos(b) * np.cos(slope) * np.cos(a - aspect)
    return np.clip(hs, 0, 1)


SCALE = 1500000
GRID_STEP = 0.5
SCALE_TICKS = (0, 15, 30, 60)
WATER = '#cfe2ee'
RIVER_MAP = '#7fa8c6'
NEIGH_FILL = '#e4e1db'
NEIGH_EDGE = '#a19b93'
LOSS_OBS = '#1f1a17'
CAPITAL = ('Tanjung Redeb', 117.4925, 2.152)
DIST_LINE = '#5b554f'
REG_LINE = '#262321'
NAME_EN = {'KUTAI TIMUR': 'East Kutai', 'KUTAI BARAT': 'West Kutai', 'KALIMANTAN TIMUR': 'East Kalimantan',
           'KALIMANTAN UTARA': 'North Kalimantan'}
SOURCES = ['Global Forest Change v1.13, 2000–2025 (Hansen et al., University of Maryland)',
           'Primary humid tropical forest 2001 (Turubanova et al., 2018)',
           'Model drivers: MODIS burned area, GHSL built-up, WorldPop, WDPA, GRIP4 roads, NASADEM, MERIT Hydro',
           'Administrative boundaries: Kemendagri (2020); Natural Earth']


def en_name(n):
    n = str(n).strip().upper()
    if n in NAME_EN:
        return NAME_EN[n]
    if n.startswith('KOTA '):
        return n[5:].title() + ' City'
    return n.title()


def display_raster(res, mode='forecast'):
    raw = res['raw']
    nx, ny, _, _ = grid()
    reg = res['region']
    land = raw['s2025_land'].astype(int) >= 8
    rl = reg & land
    p01 = raw['static_p01'].astype(int)
    f19, f25 = raw['s2019_f'].astype(int), raw['s2025_f'].astype(int)
    img = np.zeros((ny, nx, 4))
    img[reg, :3] = to_rgb(WATER)
    img[rl, :3] = to_rgb(OTHER)
    if mode == 'forecast':
        img[rl & ((p01 - f25) >= 6), :3] = to_rgb(LOST_OLD)
        img[rl & ((f19 - f25) >= 6), :3] = to_rgb(LOST_NEW)
        cls = _paint(res, 2025, res['fc']['cls'].astype(np.float32))
    else:
        img[rl & ((p01 - f19) >= 6), :3] = to_rgb(LOST_OLD)
        cls = _paint(res, 2019, res['val']['cls'].astype(np.float32))
    cols = np.array([to_rgb(c) for c in CLASS_COL])
    m = np.isfinite(cls) & reg
    img[m, :3] = cols[cls[m].astype(int)]
    if mode == 'val':
        fr = _paint(res, 2019, res['sets'][2019]['frac'], fill=0)
        img[reg & (fr >= 0.25), :3] = to_rgb(LOSS_OBS)
    hs = _hillshade(raw['static_elev'])
    shade = 0.80 + 0.20 * hs
    img[rl, :3] *= shade[rl][:, None]
    riv = (raw['static_upa'].astype(float) - 3000) / 1000 >= np.log10(800)
    img[riv & rl, :3] = to_rgb(RIVER_MAP)
    img[reg, 3] = 1.0
    return np.clip(img, 0, 1)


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
    allr = np.vstack([np.asarray(r) for r in bounds['region']['rings']])
    return (allr[:, 0].min() + allr[:, 0].max()) / 2, (allr[:, 1].min() + allr[:, 1].max()) / 2


def _main_sheet(res, bounds, mode):
    sh = Sheet()
    lon_c, lat_c = _center(bounds)
    ax = sh.main_map(lon_c, lat_c, SCALE, WATER)
    for nb in bounds['neigh']:
        fill_rings(ax, nb['rings'], NEIGH_FILL, ec=NEIGH_EDGE, lw=0.35, z=2)
    ax.imshow(display_raster(res, mode), extent=(W, E, S, N), interpolation='antialiased', zorder=3)
    line_rings(ax, [r for k in bounds['kec'] for r in k['rings']], colors=DIST_LINE, linewidths=0.4, linestyles=[(0, (2.6, 1.6))], zorder=5)
    big = [r for r in bounds['region']['rings'] if abs(_ring_area(np.asarray(r))) * 1.2e4 >= 500]
    small = [r for r in bounds['region']['rings'] if abs(_ring_area(np.asarray(r))) * 1.2e4 < 500]
    line_rings(ax, big, colors=REG_LINE, linewidths=0.75, zorder=6)
    line_rings(ax, small, colors=REG_LINE, linewidths=0.3, zorder=6)
    if mode == 'forecast':
        prot = res['raw']['s2025_prot'].astype(float)
        prot[~res['region']] = 0
        if prot.any():
            nx, ny, lon, lat = grid()
            ax.contour(lon, lat, prot, levels=[0.5], colors=[PROT], linewidths=0.8, linestyles=[(0, (3, 1.6))], zorder=7)
    sh.graticule(GRID_STEP)
    ext = sh.ext
    land_m, mlon, mlat = _coarse_mask([r for nb in bounds['neigh'] for r in nb['rings']] + list(bounds['region']['rings']), ext, 0.01)
    reg_m, _, _ = _coarse_mask(bounds['region']['rings'], ext, 0.01)

    def occupied(lon, lat):
        j = np.clip(((lon - ext[0]) / 0.01).astype(int), 0, reg_m.shape[1] - 1)
        i = np.clip(((ext[3] - lat) / 0.01).astype(int), 0, reg_m.shape[0] - 1)
        return reg_m[i, j]
    fx, fy, fw, fh = FRAME
    cands = [(fx + fw - 34, fy + 4.0), (fx + 34, fy + 4.0), (fx + fw - 34, fy + fh - 36), (fx + 34, fy + fh - 36)]
    (bx, by), hit = free_spot(occupied, cands, (64, 32), sh)
    blk = sh.scale_block(bx, by, SCALE_TICKS)
    board = LabelBoard(sh)
    board.add_mm(blk[0] - 3, blk[1] + 3, blk[2] - 3, blk[3] + 3)
    BX, BY = np.meshgrid(mlon, mlat)
    bxm, bym = sh.to_mm(BX, BY)
    bmask = (bxm > blk[0] - 3) & (bxm < blk[1] + 3) & (bym > blk[2] - 3) & (bym < blk[3] + 3)
    halo = [pe.withStroke(linewidth=1.8, foreground='white', alpha=0.85)]
    ax.plot(*CAPITAL[1:], marker='o', ms=6.2, mfc='white', mec=BLACK, mew=0.8, zorder=32)
    ax.plot(*CAPITAL[1:], marker='o', ms=1.9, mfc=BLACK, mec=BLACK, mew=0, zorder=33)
    cw, chh = text_w(CAPITAL[0], 7.2, weight='bold'), label_h(7.2)
    clon, clat = sh.to_geo(*(np.array(sh.to_mm(*CAPITAL[1:])) + np.array([cw / 2 + 2.0, 2.6])))
    ax.text(clon, clat, CAPITAL[0], ha='center', va='center', fontsize=7.2, fontweight='bold', color=BLACK, fontfamily=SERIF, path_effects=halo, zorder=33)
    board.add(clon, clat, cw, chh)
    board.add(*CAPITAL[1:], 3.0, 3.0)
    nx, ny, lon, lat = grid()
    for i, k in enumerate(bounds['kec']):
        board.place(ax, res['kec_id'] == i + 1, lon, lat, en_name(k['name']), 6.6, need=0.85, color='#3b3631', fontfamily=SERIF,
                    path_effects=halo, zorder=30)
    for nb in bounds['neigh']:
        m, _, _ = _coarse_mask(nb['rings'], ext, 0.01)
        board.place(ax, m & ~bmask, mlon, mlat, en_name(nb['name']).upper(), 7.6, color='#6f6a63', fontfamily=SERIF, zorder=20)
    sea = ~land_m
    sea[:, :int(sea.shape[1] * 0.45)] = False
    board.place(ax, sea & ~bmask, mlon, mlat, 'Sulawesi Sea', 9.5, color='#3f6f95', fontfamily=SERIF, fontstyle='italic', zorder=20)
    if hit > 0:
        sh.overflow.append(f'scale block overlaps the study area ({hit * 100:.0f}% of its area)')
    return sh


def _insets(sh, bounds):
    kal = [k for k in bounds['ins'] if k['prov'] in ('61', '62', '63', '64', '65')]

    def borneo(sh_, rect):
        def draw(ax):
            fill_rings(ax, bounds['world'], INSET_LAND, ec=INSET_EDGE, lw=0.25)
            fill_rings(ax, [r for k in kal if k['prov'] == '64' for r in k['lo']], HILITE, ec=HILITE, lw=0.2, z=3)
            red_box(ax, sh.ext, lw=0.8)
            ax.text(112.6, 3.3, 'MALAYSIA', fontsize=4.2, color='#5a5a5a', fontfamily=SERIF, ha='center', zorder=40, clip_on=True)
            ax.text(112.9, -1.2, 'INDONESIA', fontsize=4.2, color='#5a5a5a', fontfamily=SERIF, ha='center', zorder=40, clip_on=True)
        sh_.inset(rect, (114.0, 1.6), 12.4, 5.0, draw)

    def province(sh_, rect):
        def draw(ax):
            fill_rings(ax, bounds['world'], INSET_LAND, ec=INSET_EDGE, lw=0.25)
            for k in kal:
                if k['prov'] in ('64', '65'):
                    fill_rings(ax, k['hi'] if k['code'] == KAB else k['lo'], HILITE if k['code'] == KAB else INSET_LAND, ec='#b3b3b3', lw=0.12, z=3)
            red_box(ax, sh.ext, lw=0.8)
            kw = dict(fontsize=4.0, color='#5a5a5a', fontfamily=SERIF, ha='center', va='center', zorder=40, clip_on=True)
            ax.text(115.4, -0.15, 'EAST', **kw)
            ax.text(115.4, -0.6, 'KALIMANTAN', **kw)
            ax.text(115.2, 3.05, 'NORTH', **kw)
            ax.text(115.2, 2.6, 'KALIMANTAN', **kw)
            ax.text(117.45, 1.95, 'BERAU', fontsize=4.4, color=BLACK, fontfamily=SERIF, fontweight='bold', ha='center', va='center', zorder=40, clip_on=True)
        sh_.inset(rect, (116.6, 0.45), 6.6, 2.0, draw)
    sh.insets(borneo, province)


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


def map_forecast(res, bounds, out):
    sh = _main_sheet(res, bounds, 'forecast')
    sh.title(['PRIMARY FOREST LOSS RISK', 'BERAU REGENCY,', 'EAST KALIMANTAN', '2026–2031'])
    _insets(sh, bounds)
    _info(sh)
    sh.gap(1.2)
    sh.heading('LEGEND')
    items = [('fill', {'fc': CLASS_COL[j]}, f'{CLASS_NAMES[j]} risk') for j in range(4)]
    items += [('fill', {'fc': LOST_NEW}, 'Primary forest lost 2020–2025'), ('fill', {'fc': LOST_OLD}, 'Primary forest lost 2001–2019'),
              ('fill', {'fc': OTHER}, 'Other land'), ('fill', {'fc': WATER}, 'Water'),
              ('line', {'color': RIVER_MAP, 'lw': 1.6, 'bg': OTHER}, 'River'),
              ('line', {'color': PROT, 'lw': 0.9, 'ls': (0, (3, 1.6))}, 'Protected area'),
              ('line', {'color': REG_LINE, 'lw': 0.9}, 'Regency boundary'), ('line', {'color': DIST_LINE, 'lw': 0.5, 'ls': (0, (2.6, 1.6))}, 'District boundary'),
              ('fill', {'fc': NEIGH_FILL, 'ec': NEIGH_EDGE}, 'Neighbouring regency'), ('cap', {}, 'Regency capital'),
              ('fill', {'fc': 'none', 'ec': BOX_RED, 'lw': 0.8}, 'Extent of the main map')]
    sh.legend(items, vpad=1.7)
    fc = res['fc']['by_class']
    tot = sum(a for j, a in fc)
    rows = [(f'{CLASS_NAMES[j]} risk', f'{a / 100:,.0f}', f'{a / tot * 100:.0f}%') for j, a in fc] + [('Total', f'{tot / 100:,.0f}', '100%')]
    sh.gap(0.6)
    sh.heading('Primary forest at the end of 2025', size=7.2, after=1.0)
    sh.table(['Risk class', 'Area (km²)', 'Share'], rows, [24.0, 22.0, 16.0])
    v = res['val']
    cv = v['curves']
    totl = sum(b_[2] for b_ in v['by_class'])
    sh.notes(f'Risk classes rank the primary forest left at the end of 2025 by the share of each 0.001° cell (about 110 m) that a random forest '
             f'model expects to be lost in 2026–2031. The model was trained on 2020–2025 loss from the end-2019 forest, using 13 drivers. '
             f'The same set-up trained on 2014–2019 loss and tested on the 2020–2025 loss reached AUC {cv["Random forest"]["auc"]:.2f} '
             f'(distance to non-forest alone: {cv["Distance to non-forest"]["auc"]:.2f}); the very high class, 5% of that forest, '
             f'held {v["by_class"][0][2] / totl * 100:.0f}% of the observed loss.')
    return sh.save(out)


def map_validation(res, bounds, out):
    sh = _main_sheet(res, bounds, 'val')
    sh.title(['PREDICTED RISK AND', 'OBSERVED PRIMARY FOREST', 'LOSS, BERAU REGENCY', '2020–2025'])
    _insets(sh, bounds)
    _info(sh)
    sh.gap(1.2)
    sh.heading('LEGEND')
    items = [('fill', {'fc': CLASS_COL[j]}, f'{CLASS_NAMES[j]} risk') for j in range(4)]
    items += [('fill', {'fc': LOSS_OBS}, 'Observed loss 2020–2025'), ('fill', {'fc': LOST_OLD}, 'Primary forest lost 2001–2019'),
              ('fill', {'fc': OTHER}, 'Other land'), ('fill', {'fc': WATER}, 'Water'),
              ('line', {'color': RIVER_MAP, 'lw': 1.6, 'bg': OTHER}, 'River'),
              ('line', {'color': REG_LINE, 'lw': 0.9}, 'Regency boundary'), ('line', {'color': DIST_LINE, 'lw': 0.5, 'ls': (0, (2.6, 1.6))}, 'District boundary'),
              ('fill', {'fc': NEIGH_FILL, 'ec': NEIGH_EDGE}, 'Neighbouring regency'), ('cap', {}, 'Regency capital')]
    sh.legend(items, vpad=1.7)
    v = res['val']
    tot = sum(b_[2] for b_ in v['by_class'])
    ar = sum(b_[1] for b_ in v['by_class'])
    rows = [(f'{CLASS_NAMES[j]} risk', f'{fa / ar * 100:.0f}%', f'{lo / tot * 100:.0f}%', f'{lo:,.0f}') for j, fa, lo in v['by_class']]
    rows.append(('Total', '100%', '100%', f'{tot:,.0f}'))
    sh.gap(0.6)
    sh.heading('Test against the observed loss', size=7.2, after=1.0)
    sh.table(['Risk class', 'Forest', 'Loss', 'Loss (ha)'], rows, [22.0, 13.0, 13.0, 18.0])
    cv = v['curves']
    sh.notes(f'The model was trained only on 2014–2019 loss from the end-2013 forest; the 2020–2025 loss was held back for this test. '
             f'Risk classes split the end-2019 primary forest by modelled risk (5, 10, 20 and 65% of its area). Observed loss marks cells that lost '
             f'at least a quarter of their forest. AUC {cv["Random forest"]["auc"]:.2f} for the random forest, '
             f'{cv["Logistic regression"]["auc"]:.2f} for logistic regression and {cv["Distance to non-forest"]["auc"]:.2f} for distance to non-forest.')
    return sh.save(out)


def _title(fig, text, x=0.035, y=0.948, size=26):
    fig.text(x, y, text, fontfamily=F['title'], fontsize=size, color=INK, ha='left', va='baseline')


def _footer(fig, text, y=0.026, x=0.035, size=7.6):
    fig.text(x, y, text, fontfamily=F['text'], fontsize=size, color=SOFT, ha='left', va='bottom', linespacing=1.55)


def _clean(ax, grid_y=True):
    for s_ in ('top', 'right'):
        ax.spines[s_].set_visible(False)
    for s_ in ('left', 'bottom'):
        ax.spines[s_].set_color('#a29b93')
        ax.spines[s_].set_linewidth(0.7)
    ax.tick_params(colors=SOFT, labelsize=8.5, length=3, width=0.6)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontfamily(F['cond'])
    if grid_y:
        ax.grid(axis='y', color='#e4dfd8', linewidth=0.6)
        ax.set_axisbelow(True)
    ax.set_facecolor(PAPER)


def _ptitle(ax, text, sub=None):
    ax.annotate(text, xy=(0, 1), xycoords='axes fraction', xytext=(0, 26 if sub else 10), textcoords='offset points',
                fontsize=11.5, color=INK, fontfamily=F['semi'], ha='left', va='bottom')
    if sub:
        ax.annotate(sub, xy=(0, 1), xycoords='axes fraction', xytext=(0, 10), textcoords='offset points',
                    fontsize=8.6, color=SOFT, fontfamily=F['text'], ha='left', va='bottom')


def _legend(ax, **kw):
    leg = ax.legend(frameon=False, fontsize=8.4, **kw)
    for t in leg.get_texts():
        t.set_fontfamily(F['text'])
        t.set_color(INK)
    return leg


def charts_validation(res, bounds, out):
    fig = plt.figure(figsize=(16, 10.4), dpi=200, facecolor=PAPER)
    _title(fig, 'How Well the Model Predicted 2020–2025', y=0.948, size=24)
    gs = fig.add_gridspec(2, 3, left=0.05, right=0.975, top=0.84, bottom=0.09, wspace=0.28, hspace=0.6)
    v = res['val']
    ax = fig.add_subplot(gs[0, 0])
    sty = {'Random forest': ('#9e1b32', 2.0, '-'), 'Logistic regression': ('#4f6d8a', 1.4, '-'),
           'Distance to non-forest': ('#8a837b', 1.4, (0, (4, 2)))}
    for k, c in v['curves'].items():
        col, lw, ls = sty[k]
        ax.plot(c['area'] * 100, c['tpr'] * 100, color=col, linewidth=lw, linestyle=ls, label=f'{k}  (AUC {c["auc"]:.2f})')
    ax.plot([0, 100], [0, 100], color='#c9c3bb', linewidth=0.8)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel('Share of end-2019 forest flagged, highest risk first (%)', fontsize=8.6, color=SOFT)
    ax.set_ylabel('Share of 2020–2025 loss inside it (%)', fontsize=8.6, color=SOFT)
    _legend(ax, loc='lower right')
    _clean(ax)
    _ptitle(ax, 'Loss captured by each model', 'held-out period; the diagonal is a random ranking')
    ax = fig.add_subplot(gs[0, 1])
    ar = np.array([b_[1] for b_ in v['by_class']])
    lo = np.array([b_[2] for b_ in v['by_class']])
    x = np.arange(4)
    ax.bar(x - 0.19, ar / ar.sum() * 100, width=0.36, color='#d8d2c9', label='Share of forest area')
    ax.bar(x + 0.19, lo / lo.sum() * 100, width=0.36, color=CLASS_COL, label='Share of 2020–2025 loss')
    for i in range(4):
        ax.text(x[i] + 0.19, lo[i] / lo.sum() * 100 + 1.2, f'{lo[i] / lo.sum() * 100:.0f}%', ha='center', fontsize=8.6, color=INK, fontfamily=F['cond_b'])
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylabel('%', fontsize=8.6, color=SOFT)
    _legend(ax, loc='upper right')
    _clean(ax)
    _ptitle(ax, 'Where the loss happened, by risk class', 'classes set on the end-2019 forest, before the loss')
    ax = fig.add_subplot(gs[0, 2])
    dc = v['deciles']
    xx = np.arange(1, 11)
    ax.bar(xx - 0.2, [d[2] / 1000 for d in dc], width=0.38, color='#9fb2c4', label='Predicted')
    ax.bar(xx + 0.2, [d[3] / 1000 for d in dc], width=0.38, color='#9e1b32', label='Observed')
    ax.set_xticks(xx)
    ax.set_xlabel('Risk decile of the end-2019 forest area (1 = highest)', fontsize=8.6, color=SOFT)
    ax.set_ylabel('Primary forest lost 2020–2025 (thousand ha)', fontsize=8.6, color=SOFT)
    _legend(ax, loc='upper right')
    _clean(ax)
    _ptitle(ax, 'Predicted and observed loss by decile', f'totals: predicted {v["pred_total"]:,.0f} ha, observed {v["obs_total"]:,.0f} ha')
    ax = fig.add_subplot(gs[1, 0:2])
    yrs = np.array(res['loss_years'])
    ha = np.array(res['loss_ha'])
    m = yrs > 0
    yrs, ha = yrs[m] + 2000, ha[m]
    col = ['#bfb6ab' if y <= STATES[0] else '#8c7f73' if y <= STATES[1] else '#5b4b43' for y in yrs]
    top = (ha / 1000).max() * 1.18 if len(ha) else 1
    ax.axvspan(STATES[0] + 0.5, STATES[1] + 0.5, color='#f2eee8', zorder=0)
    ax.axvspan(STATES[1] + 0.5, STATES[2] + 0.5, color='#ebe5dc', zorder=0)
    ax.bar(yrs, ha / 1000, color=col, width=0.72, zorder=2)
    ax.set_ylim(0, top)
    ax.text((STATES[0] + STATES[1]) / 2 + 0.5, top * 0.94, 'training: 2014–2019', ha='center', fontsize=8.6, color=SOFT, fontfamily=F['text'])
    ax.text((STATES[1] + STATES[2]) / 2 + 0.5, top * 0.94, 'test: 2020–2025', ha='center', fontsize=8.6, color=SOFT, fontfamily=F['text'])
    ax.set_xlim(2000.4, 2025.6)
    ax.set_xticks(range(2001, 2026, 2))
    ax.set_ylabel('thousand ha', fontsize=8.6, color=SOFT)
    _clean(ax)
    _ptitle(ax, f'Primary forest loss in {REGION_NAME}, 2001–2025', 'Hansen tree cover loss inside the 2001 primary forest')
    ax = fig.add_subplot(gs[1, 2])
    kk = v['kec']
    pr = np.array([k[2] for k in kk])
    ob = np.array([k[3] for k in kk])
    mx = max(pr.max(), ob.max(), 1) * 1.12
    ax.plot([0, mx / 1000], [0, mx / 1000], color='#c9c3bb', linewidth=0.8)
    ax.scatter(pr / 1000, ob / 1000, s=24, color='#9e1b32', zorder=3)
    top_names = set(n for n, *_ in sorted(kk, key=lambda k: -k[3])[:5])
    ax.set_xlim(0, mx / 1000)
    ax.set_ylim(0, mx / 1000)
    rend = fig.canvas.get_renderer()
    placed = []
    for (name, fa, p_, o_) in sorted(kk, key=lambda k: -k[3]):
        if name not in top_names:
            continue
        for dx, dy, ha in ((5, 0, 'left'), (-5, 0, 'right'), (5, 8, 'left'), (5, -8, 'left'), (-5, 8, 'right'), (-5, -8, 'right')):
            t = ax.annotate(en_name(name), (p_ / 1000, o_ / 1000), xytext=(dx, dy), textcoords='offset points', fontsize=7.8,
                            color=SOFT, fontfamily=F['cond'], va='center', ha=ha)
            bb = t.get_window_extent(rend).expanded(1.05, 1.15)
            if not any(bb.overlaps(q) for q in placed):
                placed.append(bb)
                break
            t.remove()
    ax.set_xlabel('Predicted loss 2020–2025 (thousand ha)', fontsize=8.6, color=SOFT)
    ax.set_ylabel('Observed loss (thousand ha)', fontsize=8.6, color=SOFT)
    _clean(ax, grid_y=False)
    _ptitle(ax, 'By district', f'Pearson r = {v["kec_r"]:.2f} across {len(kk)} districts')
    _footer(fig, 'AUC is the probability that a hectare of forest lost in 2020–2025 was ranked above a hectare that stayed forest (area-weighted). '
            'Benchmarks: logistic regression on the same drivers, and distance to non-forest alone.', y=0.022, size=7.6)
    fig.savefig(out, dpi=200, facecolor=PAPER)
    plt.close(fig)
    return out


def charts_drivers(res, out):
    fig = plt.figure(figsize=(16, 9), dpi=200, facecolor=PAPER)
    _title(fig, 'What Drives the Modelled Risk', y=0.935, size=24)
    gs = fig.add_gridspec(2, 4, left=0.2, right=0.975, top=0.8, bottom=0.13, wspace=0.36, hspace=0.62, width_ratios=[1.25, 1, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    imp = res['imp']
    lab = {n: l for n, l, u in FEATURES}
    units = {n: u for n, l, u in FEATURES}
    vals = np.array([r[1] for r in imp])
    yy = np.arange(len(imp))[::-1]
    ax.barh(yy, vals, color=['#9e1b32' if i < 6 else '#cdbfb2' for i in range(len(imp))], height=0.62,
            xerr=[r[2] for r in imp], error_kw={'elinewidth': 0.6, 'ecolor': '#7c746c'})
    ax.set_yticks(yy)
    ax.set_yticklabels([lab[r[0]] for r in imp])
    ax.set_xlabel('Drop in AUC when the driver is shuffled', fontsize=8.6, color=SOFT)
    ax.axvline(0, color='#a29b93', linewidth=0.7)
    _clean(ax, grid_y=False)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color='#e4dfd8', linewidth=0.6)
    for t in ax.get_yticklabels():
        t.set_fontfamily(F['text'])
        t.set_color(INK)
        t.set_fontsize(8.8)
    _ptitle(ax, 'Driver importance', 'permutation test on the 2020–2025 data')
    for i, name in enumerate(list(res['pdp'])[:6]):
        ax = fig.add_subplot(gs[i // 3, 1 + i % 3])
        g, a = res['pdp'][name]
        if name == 'prot':
            ax.bar([0, 1], a * 100, color=['#cdbfb2', '#9e1b32'], width=0.5)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(['outside', 'inside'])
        else:
            ax.plot(g, a * 100, color='#9e1b32', linewidth=1.8)
            ax.fill_between(g, 0, a * 100, color='#9e1b32', alpha=0.08)
            ax.set_xlabel(units[name], fontsize=8.4, color=SOFT)
        ax.set_ylim(bottom=0)
        if i % 3 == 0:
            ax.set_ylabel('Predicted loss in 6 years (%)', fontsize=8.4, color=SOFT)
        _clean(ax)
        _ptitle(ax, SHORT[name])
    _footer(fig, 'Partial dependence: average predicted share of a forest cell lost within six years when one driver is varied and the others keep their observed values. '
            'Model trained on 2020–2025 loss from the end-2019 forest.', y=0.025, size=7.6)
    fig.savefig(out, dpi=200, facecolor=PAPER)
    plt.close(fig)
    return out


def report(res, path=None):
    v = res['val']
    L = [f'PRIMARY FOREST LOSS RISK, {REGION_NAME.upper()}',
         f'Made {str(res["raw"]["made"])}; cells of {STEP} degree; horizon {HORIZON} years', '',
         'Primary forest (cells with at least half forest):']
    for yr in STATES:
        s = res['sets'][yr]
        fsum = s['forest_ha_sum'] if 'forest_ha_sum' in s else s['forest_ha'].sum()
        n = s['n'] if 'n' in s else len(s['idx'])
        L.append(f'  end of {yr}: {fsum:,.0f} ha in {n:,} cells')
    L += ['', f'Annual primary forest loss inside {REGION_NAME} (Hansen v1.13, ha):']
    for y, h in zip(res['loss_years'], res['loss_ha']):
        if y > 0:
            L.append(f'  {2000 + int(y)}: {h:,.0f}')
    rem = dict(zip([int(y) for y in res['loss_years']], res['loss_ha'])).get(0)
    if rem is not None:
        L.append(f'  primary forest of 2001 still standing at the end of 2025: {rem:,.0f} ha')
    L += ['', 'Held-out test (trained on 2014-2019 loss from the end-2013 forest; tested on 2020-2025 loss from the end-2019 forest):']
    for k, cc in v['curves'].items():
        L.append(f'  {k:<24} AUC {cc["auc"]:.3f}   loss in top 5% {capture_at(cc, 0.05) * 100:.1f}%   top 15% {capture_at(cc, 0.15) * 100:.1f}%'
                 f'   top 35% {capture_at(cc, 0.35) * 100:.1f}%')
    L.append(f'  random forest before 3x3 smoothing: AUC {v["pred_unsmoothed_auc"]:.3f}')
    L.append(f'  predicted loss {v["pred_total"]:,.0f} ha vs observed {v["obs_total"]:,.0f} ha (ratio {v["pred_total"] / max(v["obs_total"], 1):.2f})')
    tot = sum(b_[2] for b_ in v['by_class'])
    ar = sum(b_[1] for b_ in v['by_class'])
    for j, fa, lo in v['by_class']:
        L.append(f'  class {CLASS_NAMES[j]:<10} {fa / ar * 100:5.1f}% of forest  {lo / tot * 100:5.1f}% of loss  ({lo:,.0f} ha)')
    L.append(f'  district totals, predicted vs observed: Pearson r = {v["kec_r"]:.3f}')
    if res['cv_folds']:
        L.append(f'  spatial 5-fold cross-validation within 2014-2019: fold AUC {", ".join(f"{a:.3f}" for a in res["cv_folds"])}; pooled {res["cv_pooled"]:.3f}')
    L += ['', 'Forecast 2026-2031 (trained on 2020-2025 loss from the end-2019 forest, applied to the end-2025 forest):']
    for j, fa in res['fc']['by_class']:
        L.append(f'  {CLASS_NAMES[j]:<10} {fa:,.0f} ha')
    L.append(f'  expected loss if 2020-2025 conditions continue: {res["fc"]["expected_ha"]:,.0f} ha')
    L.append('  districts (forest ha; very high, high, moderate, low):')
    for name, fa, *cl in sorted(res['fc']['kec'], key=lambda r: -r[2]):
        L.append(f'    {en_name(name):<16} {fa:>10,.0f}  ' + '  '.join(f'{x:>9,.0f}' for x in cl))
    L += ['', f'Driver importance (AUC drop; base AUC {res["imp_base"]:.3f}):']
    for n, m, s in res['imp']:
        L.append(f'  {n:<8} {m:.4f} +/- {s:.4f}')
    L += ['', 'QC failures: ' + ('; '.join(res['fail']) if res['fail'] else 'none'),
          'QC warnings: ' + ('; '.join(res['warn']) if res['warn'] else 'none')]
    txt = '\n'.join(L)
    if path:
        open(path, 'w', encoding='utf-8').write(txt)
    return txt


def tables(res, folder):
    import csv
    with open(os.path.join(folder, 'loss_by_year.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['year', 'primary_forest_loss_ha'])
        for y, h in zip(res['loss_years'], res['loss_ha']):
            if y > 0:
                w.writerow([2000 + int(y), round(float(h), 1)])
    with open(os.path.join(folder, 'district_risk_2026_2031.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['district', 'primary_forest_2025_ha'] + [f'{c.lower().replace(" ", "_")}_ha' for c in CLASS_NAMES])
        for name, fa, *cl in res['fc']['kec']:
            w.writerow([en_name(name), round(fa, 1)] + [round(x, 1) for x in cl])
    with open(os.path.join(folder, 'validation_2020_2025.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'auc', 'loss_in_top5pct', 'loss_in_top15pct', 'loss_in_top35pct'])
        for k, c in res['val']['curves'].items():
            w.writerow([k, round(c['auc'], 4)] + [round(capture_at(c, q) * 100, 2) for q in (0.05, 0.15, 0.35)])


def _thin(c, n=2001):
    x = np.linspace(0, 1, n)
    return {'area': x, 'tpr': np.interp(x, c['area'], c['tpr']), 'fpr': np.interp(x, c['area'], c['fpr']), 'auc': c['auc']}


def export_figdata(res, path):
    import pickle, gzip
    keep = ['static_p01', 's2019_f', 's2025_f', 's2025_land', 'static_elev', 'static_upa', 's2025_prot', 'made', 'land_ha', 'burn_last']
    sets = {}
    for yr, s in res['sets'].items():
        d = {'n': len(s['idx']), 'forest_ha_sum': float(s['forest_ha'].sum()), 'lost_ha_sum': float(s['lost_ha'].sum())}
        if yr != STATES[0]:
            d['idx'] = s['idx'].astype(np.int32)
        if yr == STATES[1]:
            d['frac'] = s['frac'].astype(np.float32)
        sets[yr] = d
    out = {k: v for k, v in res.items() if k not in ('raw', 'sets', 'region', 'kec_id', 'cha')}
    out['raw'] = {k: res['raw'][k] for k in keep if k in res['raw']}
    out['sets'] = sets
    out['val'] = dict(res['val'], curves={k: _thin(c) for k, c in res['val']['curves'].items()})
    with gzip.open(path, 'wb', compresslevel=6) as fh:
        pickle.dump(out, fh, protocol=4)
    return path


def load_figdata(path, bounds):
    import pickle, gzip
    with gzip.open(path, 'rb') as fh:
        res = pickle.load(fh)
    nx, ny, lon, lat = grid()
    res['region'] = rasterize(bounds['region']['rings'])
    kec_id = np.zeros((ny, nx), dtype=np.int16)
    for i, k in enumerate(bounds['kec']):
        kec_id[rasterize(k['rings'])] = i + 1
    kec_id[~res['region']] = 0
    res['kec_id'] = kec_id
    res['cha'] = cell_ha()
    return res


if __name__ == '__main__':
    import sys
    import ee
    fonts = load_fonts('fonts')
    bounds = load_boundaries('admin')
    out = 'forest_risk_berau'
    os.makedirs(out, exist_ok=True)
    os.makedirs('raw_data', exist_ok=True)
    raw = os.path.join('raw_data', 'forest_raw.npz')
    if not os.path.exists(raw):
        ee.Authenticate()
        ee_extract(bounds, raw, PROJECT)
    res = analyse(raw, bounds)
    print(report(res, os.path.join(out, '05_report.txt')))
    if res['fail']:
        sys.exit('QC failed, figures not drawn: ' + '; '.join(res['fail']))
    map_forecast(res, bounds, os.path.join(out, '01_risk_map.png'))
    map_validation(res, bounds, os.path.join(out, '02_validation_map.png'))
    charts_validation(res, bounds, os.path.join(out, '03_validation_charts.png'))
    charts_drivers(res, os.path.join(out, '04_drivers.png'))
    tables(res, out)
