import os, io, json, zipfile, datetime as dt, urllib.request
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Rectangle, FancyArrow
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm, ListedColormap
import matplotlib.patheffects as pe

PROJECT = 'YOUR_EE_PROJECT'
COLLECTION = 'COPERNICUS/S5P/OFFL/L3_NO2'
BAND = 'tropospheric_NO2_column_number_density'
W, E, S, N = 106.25, 107.40, -6.88, -5.82
STEP = 0.01
DEM_STEP = 0.0025
FIRST_MONTH = (2018, 7)
MAIN_YEARS = (2022, 2025)
ANNUAL_YEARS = list(range(2019, 2026))
PSBB = {'2019': ('2019-04-10', '2019-05-21'), '2020': ('2020-04-10', '2020-05-21')}
KNOWN_BREAKS = [('2020-11-29', 'v1.4'), ('2021-07-01', 'v2.2')]
BOUNDARY_URL = 'https://github.com/Alf-Anas/batas-administrasi-indonesia/raw/master/2020/Batas%20Kabupaten%20SHP.zip'
FONT_URL = 'https://github.com/google/fonts/raw/main/ofl/'
FONT_FILES = {'Literata': 'literata/Literata%5Bopsz,wght%5D.ttf',
              'Overpass': 'overpass/Overpass%5Bwght%5D.ttf',
              'Overpass Mono': 'overpassmono/OverpassMono%5Bwght%5D.ttf'}

UNITS = {
    '3171': ('Central Jakarta', 'DKI'), '3172': ('North Jakarta', 'DKI'), '3173': ('West Jakarta', 'DKI'),
    '3174': ('South Jakarta', 'DKI'), '3175': ('East Jakarta', 'DKI'),
    '3201': ('Bogor Regency', 'JB'), '3216': ('Bekasi Regency', 'JB'), '3271': ('Bogor City', 'JB'),
    '3275': ('Bekasi City', 'JB'), '3276': ('Depok', 'JB'),
    '3603': ('Tangerang Regency', 'BT'), '3671': ('Tangerang City', 'BT'), '3674': ('South Tangerang', 'BT'),
}
LABELS = {
    '3171': ('Central\nJakarta', 106.838, -6.180), '3172': ('North Jakarta', 106.905, -6.118),
    '3173': ('West\nJakarta', 106.742, -6.160), '3174': ('South\nJakarta', 106.812, -6.290),
    '3175': ('East\nJakarta', 106.905, -6.255), '3201': ('Bogor Regency', 106.62, -6.56),
    '3216': ('Bekasi Regency', 107.14, -6.13), '3271': ('Bogor\nCity', 106.795, -6.595),
    '3275': ('Bekasi\nCity', 106.975, -6.300), '3276': ('Depok', 106.815, -6.400),
    '3603': ('Tangerang\nRegency', 106.48, -6.18), '3671': ('Tangerang\nCity', 106.645, -6.185),
    '3674': ('South\nTangerang', 106.705, -6.300),
}
CALLOUT = {'3173': (106.60, -5.955), '3171': (106.735, -5.885), '3172': (106.875, -5.875), '3175': (107.02, -5.86), '3174': (106.655, -6.445)}
PEAKS = [('Mt Salak', 106.73, -6.72), ('Mt Gede-Pangrango', 106.98, -6.78)]

NODATA = '#e4e4e1'
INK = '#1d2126'
SOFT = '#5d646c'
FAINT = '#9aa1a8'
PAPER = '#ffffff'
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
    plan = {'Literata': [(500, 'title'), (600, 'title_b')],
            'Overpass': [(400, 'text'), (600, 'semi'), (700, 'bold')],
            'Overpass Mono': [(400, 'mono'), (600, 'mono_b')]}
    for fam, rel in FONT_FILES.items():
        src = os.path.join(folder, fam.replace(' ', '') + '-VF.ttf')
        if source:
            src = os.path.join(source, rel.replace('%5B', '[').replace('%5D', ']'))
        else:
            _fetch(FONT_URL + rel, src)
        for w, key in plan[fam]:
            name = f'{fam} W{w}'
            out = os.path.join(folder, name.replace(' ', '') + '.ttf')
            if not os.path.exists(out):
                vf = TTFont(src)
                axes = {'wght': w}
                if any(a.axisTag == 'opsz' for a in vf['fvar'].axes):
                    axes['opsz'] = 24
                st = instancer.instantiateVariableFont(vf, axes)
                for rec in st['name'].names:
                    if rec.nameID in (1, 4, 16):
                        rec.string = name
                    elif rec.nameID == 6:
                        rec.string = name.replace(' ', '')
                    elif rec.nameID in (2, 17):
                        rec.string = 'Regular'
                st['OS/2'].usWeightClass = 400
                st.save(out)
            fm.fontManager.addfont(out)
            F[key] = name
    mpl.rcParams['font.family'] = F['text']
    mpl.rcParams['axes.unicode_minus'] = False
    return F


def load_boundaries(folder='admin'):
    import shapefile
    zpath = _fetch(BOUNDARY_URL, os.path.join(folder, 'kab.zip'))
    shp = [n for n in zipfile.ZipFile(zpath).namelist() if n.lower().endswith('.shp')]
    if not os.path.exists(os.path.join(folder, shp[0])):
        zipfile.ZipFile(zpath).extractall(folder)
    rd = shapefile.Reader(os.path.join(folder, shp[0]))
    units, context, java = [], [], []
    for sr in rd.iterShapeRecords():
        b = sr.shape.bbox
        pts = np.asarray(sr.shape.points, dtype=float)
        parts = list(sr.shape.parts) + [len(pts)]
        rings = [pts[parts[i]:parts[i + 1]] for i in range(len(parts) - 1)]
        code = str(sr.record['Kode_Kab']).strip()
        if b[0] < 116 and b[2] > 104 and b[1] < -5 and b[3] > -9.5:
            java.append([r[::25] if len(r) > 100 else r for r in rings])
        if b[2] < W - 0.5 or b[0] > E + 0.5 or b[3] < S - 0.5 or b[1] > N + 0.5:
            continue
        item = {'code': code, 'name': str(sr.record['Kab_Kota']).strip(), 'rings': rings}
        if code in UNITS:
            item['label'] = UNITS[code][0]
            units.append(item)
        else:
            context.append(item)
    found = sorted(u['code'] for u in units)
    if found != sorted(UNITS):
        raise RuntimeError(f'Expected 13 Jabodetabek units, found {len(found)}: {found}')
    return {'units': units, 'context': context, 'java': java}


def grid(step=STEP):
    nx = int(round((E - W) / step))
    ny = int(round((N - S) / step))
    lon = W + step * (np.arange(nx) + 0.5)
    lat = N - step * (np.arange(ny) + 0.5)
    return nx, ny, lon, lat


def rings_mask(rings, step=STEP):
    nx, ny, lon, lat = grid(step)
    X, Y = np.meshgrid(lon, lat)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    inside = np.zeros(len(pts), bool)
    for r in rings:
        if len(r) >= 3:
            inside ^= Path(r).contains_points(pts)
    return inside.reshape(ny, nx)


def ee_extract(out='no2_raw.npz', project=PROJECT):
    import ee
    ee.Initialize(project=project)
    nx, ny, _, _ = grid()
    gridspec = {'dimensions': {'width': nx, 'height': ny},
                'affineTransform': {'scaleX': STEP, 'shearX': 0, 'translateX': W,
                                    'shearY': 0, 'scaleY': -STEP, 'translateY': N},
                'crsCode': 'EPSG:4326'}
    dnx, dny, _, _ = grid(DEM_STEP)
    demgrid = {'dimensions': {'width': dnx, 'height': dny},
               'affineTransform': {'scaleX': DEM_STEP, 'shearX': 0, 'translateX': W,
                                   'shearY': 0, 'scaleY': -DEM_STEP, 'translateY': N},
               'crsCode': 'EPSG:4326'}
    region = ee.Geometry.Rectangle([W, S, E, N], 'EPSG:4326', False)
    col = ee.ImageCollection(COLLECTION).filterBounds(region).select(BAND)
    empty = ee.Image.constant([0, 0]).rename(['mean', 'count']).updateMask(0)
    red = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True)

    def composite(c, tag):
        img = ee.Image(ee.Algorithms.If(c.size().gt(0), c.reduce(red).rename(['mean', 'count']), empty))
        return ee.Image.cat([img.select('mean').multiply(1e6).unmask(-9999).toFloat().rename(tag + '_v'),
                             img.select('count').unmask(0).toFloat().rename(tag + '_n')])

    def pull(images, g=gridspec):
        arr = ee.data.computePixels({'expression': ee.Image.cat(images), 'fileFormat': 'NUMPY_NDARRAY', 'grid': g})
        return {k: np.asarray(arr[k], dtype=np.float32) for k in arr.dtype.names}

    last = col.aggregate_max('system:time_start').getInfo()
    last = dt.datetime.fromtimestamp(last / 1000, dt.timezone.utc)
    months = []
    y, m = FIRST_MONTH
    while (y, m) < (last.year, last.month):
        months.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)

    vals, cnts = [], []
    for i in range(0, len(months), 12):
        chunk = months[i:i + 12]
        imgs = []
        for (yy, mm) in chunk:
            s = ee.Date.fromYMD(yy, mm, 1)
            imgs.append(composite(col.filterDate(s, s.advance(1, 'month')), f'm{yy}{mm:02d}'))
        got = pull(imgs)
        for (yy, mm) in chunk:
            vals.append(got[f'm{yy}{mm:02d}_v'])
            cnts.append(got[f'm{yy}{mm:02d}_n'])
        print(f'months {chunk[0][0]}-{chunk[0][1]:02d} to {chunk[-1][0]}-{chunk[-1][1]:02d} done')

    win = pull([composite(col.filterDate(a, b), 'w' + k) for k, (a, b) in PSBB.items()])

    wk_col = col.filterDate(f'{MAIN_YEARS[0]}-01-01', f'{MAIN_YEARS[1] + 1}-01-01')
    wk_imgs, wk_names = [], []
    for d in range(1, 8):
        c = wk_col.filter(ee.Filter.calendarRange(d, d, 'day_of_week'))
        wk_imgs.append(composite(c, f'd{d}'))
        wk_names.append(ee.Date(c.first().get('system:time_start')).format('EEE', 'UTC'))
    week = pull(wk_imgs)
    wk_names = ee.List(wk_names).getInfo()

    dem = ee.data.computePixels({'expression': ee.Image('USGS/SRTMGL1_003').select('elevation').unmask(0).toFloat(),
                                 'fileFormat': 'NUMPY_NDARRAY', 'grid': demgrid})
    dem = np.asarray(dem['elevation'], dtype=np.float32)

    try:
        meta = col.filter(ee.Filter.notNull(['PROCESSOR_VERSION'])).reduceColumns(
            ee.Reducer.toList(2), ['system:time_start', 'PROCESSOR_VERSION']).get('list').getInfo()
        meta = np.array([(int(t), str(v)) for t, v in meta], dtype=object)
    except Exception as ex:
        print('processor metadata not available:', ex)
        meta = np.zeros((0, 2), dtype=object)

    np.savez_compressed(out,
                        months=np.array(months, dtype=np.int32),
                        values=np.stack(vals), counts=np.stack(cnts),
                        w2019=win['w2019_v'], n2019=win['w2019_n'], w2020=win['w2020_v'], n2020=win['w2020_n'],
                        week=np.stack([week[f'd{d}_v'] for d in range(1, 8)]),
                        week_n=np.stack([week[f'd{d}_n'] for d in range(1, 8)]),
                        week_names=np.array(wk_names), dem=dem,
                        meta_t=np.array([int(t) for t, _ in meta], dtype=np.int64),
                        meta_v=np.array([str(v) for _, v in meta]),
                        last=np.array(last.strftime('%Y-%m-%d')))
    print('saved', out, len(months), 'months')
    return out


def _nan(a, n=None, need=1):
    a = np.where(a <= -9000, np.nan, a.astype(float))
    if n is not None:
        a = np.where(n >= need, a, np.nan)
    return a


def _ver(s):
    import re
    s = str(s).strip()
    m = re.match(r'^(\d+)\.(\d+)', s)
    if m:
        return int(m.group(1)) + int(m.group(2)) / 100
    d = re.sub(r'\D', '', s)
    if len(d) >= 4:
        return int(d[:2]) + int(d[2:4]) / 100
    return np.nan


def processor_breaks(raw):
    t, v = raw['meta_t'], raw['meta_v']
    out = []
    if len(t):
        o = np.argsort(t)
        t = t[o]
        num = np.array([_ver(x) for x in v[o]])
        for thr, lab in ((1.04, 'v1.4'), (2.02, 'v2.2')):
            hit = np.where(num >= thr)[0]
            for i in hit:
                after = num[i:i + 60]
                if np.mean(after[np.isfinite(after)] >= thr) > 0.9:
                    out.append((dt.datetime.fromtimestamp(t[i] / 1000, dt.timezone.utc).date(), lab, 'metadata'))
                    break
    if len(out) < 2:
        out = [(dt.date.fromisoformat(d), lab, 'documented') for d, lab in KNOWN_BREAKS]
    return out


def analyse(raw_path, bounds):
    raw = np.load(raw_path, allow_pickle=False)
    months = [tuple(m) for m in raw['months']]
    V = _nan(raw['values'], raw['counts'])
    C = raw['counts']
    ny, nx = V.shape[1:]
    masks = {u['code']: rings_mask(u['rings']) for u in bounds['units']}
    region = np.zeros((ny, nx), bool)
    for m in masks.values():
        region |= m
    dki = np.zeros((ny, nx), bool)
    for k, m in masks.items():
        if UNITS[k][1] == 'DKI':
            dki |= m

    cover = np.array([np.isfinite(V[i][region]).mean() for i in range(len(months))])
    rmean = np.array([np.nanmean(V[i][region]) if cover[i] > 0 else np.nan for i in range(len(months))])
    good = cover >= 0.6

    def period(y0, y1, need=0.7):
        idx = [i for i, (y, m) in enumerate(months) if y0 <= y <= y1]
        stack = V[idx]
        ok = np.isfinite(stack).sum(0) >= need * len(idx)
        with np.errstate(all='ignore'):
            out = np.nanmean(stack, 0)
        return np.where(ok, out, np.nan), len(idx)

    main, nmain = period(*MAIN_YEARS)
    annual = {y: period(y, y)[0] for y in ANNUAL_YEARS}
    units = []
    for k, m in masks.items():
        vals = main[m]
        units.append({'code': k, 'name': UNITS[k][0], 'mean': float(np.nanmean(vals)),
                      'p90': float(np.nanpercentile(vals, 90)), 'pixels': int(m.sum()),
                      'valid': float(np.isfinite(vals).mean())})
    units.sort(key=lambda d: -d['mean'])

    ann_region = {y: float(np.nanmean(a[region])) for y, a in annual.items()}
    clim = []
    for mo in range(1, 13):
        idx = [i for i, (y, m) in enumerate(months) if m == mo and MAIN_YEARS[0] <= y <= MAIN_YEARS[1] and good[i]]
        clim.append((mo, float(np.nanmean(rmean[idx])) if idx else np.nan, len(idx)))

    w19 = _nan(raw['w2019'], raw['n2019'], 5)
    w20 = _nan(raw['w2020'], raw['n2020'], 5)
    with np.errstate(all='ignore'):
        dpct = (_smooth(w20) - _smooth(w19)) / _smooth(w19) * 100
    pair = np.isfinite(w19) & np.isfinite(w20)
    psbb = {'dki19': float(np.mean(w19[dki & pair])), 'dki20': float(np.mean(w20[dki & pair])),
            'reg19': float(np.mean(w19[region & pair])), 'reg20': float(np.mean(w20[region & pair])),
            'dki_share': float((dki & pair).sum() / dki.sum()), 'reg_share': float((region & pair).sum() / region.sum()),
            'n19': float(np.median(raw['n2019'][region])), 'n20': float(np.median(raw['n2020'][region]))}
    punits = {}
    for k, m in masks.items():
        pm = m & pair
        days = float(min(np.median(raw['n2019'][m]), np.median(raw['n2020'][m])))
        share = float(pm.sum() / m.sum())
        ch = float((w20[pm].mean() - w19[pm].mean()) / w19[pm].mean() * 100) if pm.sum() else np.nan
        punits[k] = {'name': UNITS[k][0], 'change': ch, 'share': share, 'days': days, 'ok': share >= 0.5 and days >= 5}
    psbb['units'] = punits
    psbb['dki_pct'] = (psbb['dki20'] - psbb['dki19']) / psbb['dki19'] * 100
    psbb['reg_pct'] = (psbb['reg20'] - psbb['reg19']) / psbb['reg19'] * 100

    names = [str(s) for s in raw['week_names']]
    wk = _nan(raw['week'], raw['week_n'], 5)
    common = np.all(np.isfinite(wk), 0)
    week = [(names[i], float(np.mean(wk[i][region & common])), float(np.mean(wk[i][dki & common])), int(np.median(raw['week_n'][i][dki]))) for i in range(7)]
    wd = [w for w in week if w[0] in ('Mon', 'Tue', 'Wed', 'Thu', 'Fri')]
    sun = [w for w in week if w[0] == 'Sun']
    sunday = None
    if len(wd) == 5 and sun:
        base = np.mean([w[2] for w in wd])
        sunday = (sun[0][2] - base) / base * 100
        with np.errstate(all='ignore'):
            base_map = np.nanmean(np.stack([wk[i] for i, w in enumerate(week) if w[0] in ('Mon', 'Tue', 'Wed', 'Thu', 'Fri')]), 0)
            sun_map = wk[[i for i, w in enumerate(week) if w[0] == 'Sun'][0]]
            sun_pct = (sun_map - base_map) / base_map * 100
    else:
        sun_pct = np.full((ny, nx), np.nan)

    res = dict(months=months, V=V, C=C, cover=cover, rmean=rmean, good=good, main=main, nmain=nmain,
               annual=annual, ann_region=ann_region, units=units, clim=clim, w19=w19, w20=w20, dpct=dpct,
               psbb=psbb, week=week, sunday=sunday, sun_pct=sun_pct, region=region, dki=dki, masks=masks,
               dem=raw['dem'].astype(float), breaks=processor_breaks(raw), last=str(raw['last']))
    res['qc'] = qc(res)
    return res


def _smooth(a, k=3):
    from scipy.ndimage import uniform_filter
    ok = np.isfinite(a)
    num = uniform_filter(np.where(ok, a, 0.0), k, mode='nearest')
    den = uniform_filter(ok.astype(float), k, mode='nearest')
    with np.errstate(all='ignore'):
        return np.where(ok & (den > 0.5), num / den, np.nan)


def qc(r):
    lines, fail = [], []
    nm = len(r['months'])
    lines.append(f"Months analysed: {nm} ({r['months'][0][0]}-{r['months'][0][1]:02d} to {r['months'][-1][0]}-{r['months'][-1][1]:02d}); collection last image {r['last']}")
    low = [f'{y}-{m:02d} ({c:.0%})' for (y, m), c in zip(r['months'], r['cover']) if c < 0.6]
    lines.append(f"Months with < 60% valid pixels over Jabodetabek (left out of the series): {len(low)}" + (f" -> {', '.join(low)}" if low else ''))
    if len(low) > nm * 0.25:
        fail.append('more than a quarter of months have poor coverage')
    v = r['main'][r['region']]
    lines.append(f"{MAIN_YEARS[0]}-{MAIN_YEARS[1]} mean over Jabodetabek: {np.nanmean(v):.1f} umol/m2, "
                 f"pixel range {np.nanmin(v):.1f}-{np.nanmax(v):.1f}, valid pixels {np.isfinite(v).mean():.1%}")
    if not (5 < np.nanmean(v) < 1000) or np.isfinite(v).mean() < 0.9:
        fail.append('main-period values outside a physical range or too many empty pixels')
    top = r['units'][0]['name']
    low_u = r['units'][-1]['name']
    lines.append(f"Highest unit: {top} ({r['units'][0]['mean']:.1f}); lowest: {low_u} ({r['units'][-1]['mean']:.1f})")
    p = r['psbb']
    lines.append(f"PSBB window 10 Apr-20 May: Jakarta {p['dki19']:.1f} (2019) -> {p['dki20']:.1f} (2020), {p['dki_pct']:+.1f}%; "
                 f"Jabodetabek {p['reg_pct']:+.1f}%; compared on cells with at least 5 clear days in both years "
                 f"(Jakarta {p['dki_share']:.0%}, Jabodetabek {p['reg_share']:.0%} of cells); median clear days {p['n19']:.0f} / {p['n20']:.0f}")
    for u in sorted(p['units'].values(), key=lambda d: d['change'] if np.isfinite(d['change']) else 999):
        lines.append(f"   {u['name']:<18} {u['change']:+6.1f}%  paired cells {u['share']:4.0%}  median clear days {u['days']:.0f}" + ('' if u['ok'] else '  -> not reliable, shown hatched'))
    lines.append('Reference: Greenpeace Indonesia / CREA (2021) reported about -30% for Jakarta in April 2020 against April 2018-2019.')
    if p['n19'] < 5 or p['n20'] < 5:
        fail.append('too few valid days in a PSBB window')
    names = [w[0] for w in r['week']]
    lines.append('Weekday check from image dates: ' + ', '.join(names))
    if names != ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']:
        fail.append('day_of_week filter did not return Monday..Sunday in order')
    if r['sunday'] is not None:
        lines.append(f"Sunday vs Monday-Friday over Jakarta ({MAIN_YEARS[0]}-{MAIN_YEARS[1]}): {r['sunday']:+.1f}%")
    lines.append('Processor changes: ' + '; '.join(f"{d} {lab} ({src})" for d, lab, src in r['breaks']))
    lines.append('Annual means over Jabodetabek: ' + ', '.join(f"{y} {v:.1f}" for y, v in r['ann_region'].items()))
    if r['dem'].max() < 1500:
        fail.append('elevation grid looks wrong')
    r['fail'] = fail
    lines.append('QC result: ' + ('PASS' if not fail else 'FAIL - ' + '; '.join(fail)))
    return lines


def nice_breaks(values, n=8):
    v = values[np.isfinite(values)]
    lo, hi = np.percentile(v, 1), np.percentile(v, 99.5)
    raw = (hi - lo) / n
    mag = 10 ** np.floor(np.log10(raw))
    step = min([s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw])
    start = np.floor(lo / step) * step
    k = int(np.ceil((hi - start) / step - 1e-9))
    return start + step * np.arange(max(k, 2) + 1)


NO2_CMAP = LinearSegmentedColormap.from_list('no2', ['#fbf7e9', '#f6e3a1', '#f2c35f', '#ec9640', '#de6332',
                                                     '#bf3a33', '#8f2340', '#5a1a45', '#2e1238'])
DIV_CMAP = LinearSegmentedColormap.from_list('div', ['#123f73', '#3d77b3', '#8db7da', '#dfeaf2', '#f7f3ee',
                                                     '#f4d9c6', '#e3956f', '#c25236', '#8a2216'])


def _extent():
    return [W, E, S, N]


def draw_base(ax, bounds, value_img=None, cmap=None, norm=None, labels=True, dem=None, sea_wash=0.55,
              small=False, peaks=True):
    ax.set_xlim(W, E)
    ax.set_ylim(S, N)
    ax.set_aspect(1 / np.cos(np.radians((S + N) / 2)))
    ax.set_facecolor('#eef2f4')
    land = []
    for u in bounds['units'] + bounds['context']:
        land += u['rings']
    if value_img is not None:
        ax.imshow(value_img, extent=_extent(), cmap=cmap, norm=norm, interpolation='bilinear', zorder=1)
        nd = ~np.isfinite(value_img)
        if nd.any():
            _, _, glon, glat = grid()
            ax.contourf(glon, glat, nd.astype(float), levels=[0.5, 1.5], colors=[NODATA], zorder=1.5)
            cf = ax.contourf(glon, glat, nd.astype(float), levels=[0.5, 1.5], colors='none', hatches=['//////'], zorder=1.6)
            _hatch(cf)
        lm = land_mask(bounds)
        rgba = np.zeros(lm.shape + (4,))
        rgba[..., :3] = mpl.colors.to_rgb('#eef2f4')
        rgba[..., 3] = np.where(lm, 0, sea_wash)
        ax.imshow(rgba, extent=_extent(), interpolation='nearest', zorder=2)
    else:
        for r in land:
            ax.add_patch(PathPatch(Path(r), facecolor='#f4f2ee', edgecolor='none', zorder=1))
    if dem is not None:
        dnx, dny, dlon, dlat = grid(DEM_STEP)
        from scipy.ndimage import gaussian_filter
        z = gaussian_filter(dem, 1.2)
        cs = ax.contour(dlon, dlat, z, levels=[500, 1000, 1500, 2000], colors=INK, linewidths=[.35, .35, .3, .3],
                        alpha=.45, zorder=3)
        if not small:
            for t in ax.clabel(cs, levels=[1000], fmt=lambda v: f'{v:,.0f} m', fontsize=6.5, inline=True, inline_spacing=2):
                t.set_fontfamily(F['mono'])
                t.set_color(SOFT)
    for u in bounds['context']:
        for r in u['rings']:
            ax.plot(r[:, 0], r[:, 1], color='#ffffff', lw=.5 if small else .7, alpha=.9, zorder=4)
            ax.plot(r[:, 0], r[:, 1], color=SOFT, lw=.25 if small else .35, alpha=.55, zorder=4.1)
    for u in bounds['units']:
        for r in u['rings']:
            ax.plot(r[:, 0], r[:, 1], color='#ffffff', lw=1.0 if small else 1.6, zorder=5)
            ax.plot(r[:, 0], r[:, 1], color=INK, lw=.35 if small else .55, zorder=5.1)
    if peaks and dem is not None and not small:
        dnx, dny, dlon, dlat = grid(DEM_STEP)
        for name, x, y in PEAKS:
            win = (np.abs(dlon - x) < .06)[None, :] & (np.abs(dlat - y) < .06)[:, None]
            if win.any():
                j = np.argmax(np.where(win, dem, -1))
                py, px = np.unravel_index(j, dem.shape)
                ax.plot(dlon[px], dlat[py], marker='^', ms=5, color=INK, mec='white', mew=.6, zorder=6)
                ax.text(dlon[px] + .015, dlat[py] - .012, name, fontsize=7, fontfamily=F['text'], color=INK, style='normal',
                        zorder=6, path_effects=[pe.withStroke(linewidth=2.2, foreground='white')])
    if labels:
        for code, (txt, x, y) in LABELS.items():
            ax.text(x, y, txt, ha='center', va='center', fontsize=6.4 if small else 8.2, linespacing=1.0,
                    fontfamily=F['semi'], color=INK, zorder=7,
                    path_effects=[pe.withStroke(linewidth=2.4 if not small else 1.8, foreground='white')])
    if not small:
        ax.text(106.50, -5.92, 'Java Sea', fontsize=9, fontfamily=F['title'], style='italic', color='#4f7083', zorder=7)
        ax.text(106.88, -6.02, 'Jakarta Bay', fontsize=7.5, fontfamily=F['title'], style='italic', color='#4f7083', zorder=7)


_LAND = {}


def land_mask(bounds, step=0.0025):
    key = id(bounds)
    if key not in _LAND:
        m = None
        for u in bounds['units'] + bounds['context']:
            um = rings_mask(u['rings'], step)
            m = um if m is None else (m | um)
        _LAND[key] = m
    return _LAND[key]


def _hatch(cf):
    mpl.rcParams['hatch.color'] = '#a9a9a4'
    mpl.rcParams['hatch.linewidth'] = 0.5
    for c in getattr(cf, 'collections', [cf]):
        c.set_edgecolor('#a9a9a4')
        c.set_linewidth(0)


def _ccw(r):
    x, y = r[:, 0], r[:, 1]
    return np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1])) < 0


def graticule(ax, step=0.2, fs=7.5):
    xs = np.arange(np.ceil(W / step) * step, E + 1e-9, step)
    ys = np.arange(np.ceil(S / step) * step, N + 1e-9, step)
    ax.set_xticks(xs)
    ax.set_yticks(ys)
    ax.set_xticklabels([_dms(x, 'E') for x in xs], fontsize=fs, fontfamily=F['mono'], color=SOFT)
    ax.set_yticklabels([_dms(-y, 'S') for y in ys], fontsize=fs, fontfamily=F['mono'], color=SOFT, rotation=90, va='center')
    ax.tick_params(length=3, width=.5, color=SOFT, pad=2, top=True, right=True, labeltop=True, labelright=True,
                   direction='in')
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontfamily(F['mono'])
    for s in ax.spines.values():
        s.set_linewidth(.8)
        s.set_color(INK)
        s.set_zorder(20)


def _dms(v, h):
    d = int(np.floor(v + 1e-9))
    m = int(round((v - d) * 60))
    if m == 60:
        d, m = d + 1, 0
    return f"{d}°{m:02d}′{h}"


def scalebar(ax, x0, y0, km=20, fs=7.5):
    lat = (S + N) / 2
    deg = km / (111.32 * np.cos(np.radians(lat)))
    seg = deg / 4
    for i in range(4):
        ax.add_patch(Rectangle((x0 + i * seg, y0), seg, 0.011, facecolor=INK if i % 2 == 0 else 'white',
                               edgecolor=INK, lw=.6, zorder=21))
    for i, v in enumerate([0, km / 4, km / 2, 3 * km / 4, km]):
        if i in (0, 2, 4):
            ax.text(x0 + i * seg, y0 + 0.022, f'{v:g}', ha='center', va='bottom', fontsize=fs, fontfamily=F['mono'], color=INK, zorder=21)
    ax.text(x0 + deg + 0.012, y0 + 0.0055, 'km', ha='left', va='center', fontsize=fs, fontfamily=F['mono'], color=INK, zorder=21)


def north(ax, x, y, size=0.06):
    ax.add_patch(FancyArrow(x, y, 0, size, width=0.0001, head_width=0.03, head_length=size * .55,
                            length_includes_head=True, color=INK, zorder=21))
    ax.text(x, y + size + 0.012, 'N', ha='center', va='bottom', fontsize=9, fontfamily=F['bold'], color=INK, zorder=21)


def legend_bar(ax, breaks, cmap, title, fmt='{:g}', fs=8, extend_hi=True, nodata=None):
    k = len(breaks) - 1
    if nodata:
        ax.add_patch(Rectangle((k + 0.6, 0), 0.8, 1, facecolor=NODATA, edgecolor='#a9a9a4', hatch='//////', lw=.5))
        ax.text(k + 1.55, 0.5, nodata, ha='left', va='center', fontsize=fs - .5, fontfamily=F['text'], color=SOFT, linespacing=1.2)
    cols = cmap(np.linspace(0, 1, k))
    for i in range(k):
        ax.add_patch(Rectangle((i, 0), 1, 1, facecolor=cols[i], edgecolor='white', lw=1.2))
    for i, b in enumerate(breaks):
        lab = fmt.format(b) if abs(b) > 1e-9 else '0'
        if i == len(breaks) - 1 and extend_hi:
            lab = '≥ ' + lab
        ax.text(i, -0.35, lab, ha='center', va='top', fontsize=fs, fontfamily=F['mono'], color=INK)
    ax.text(0, 1.45, title, ha='left', va='bottom', fontsize=fs + .5, fontfamily=F['semi'], color=INK)
    ax.set_xlim(-0.3, k + (4.6 if nodata else 0.3))
    ax.set_ylim(-1.6, 2.6)
    ax.axis('off')


def inset(ax, bounds):
    for rings in bounds['java']:
        for r in rings:
            if len(r) > 2:
                ax.add_patch(PathPatch(Path(r), facecolor='#d9dde0', edgecolor='none'))
    ax.add_patch(Rectangle((W, S), E - W, N - S, fill=False, edgecolor='#bf3a33', lw=1.2))
    ax.set_xlim(104.9, 114.9)
    ax.set_ylim(-9.0, -5.2)
    ax.set_aspect(1 / np.cos(np.radians(-7)))
    ax.set_facecolor('#eef2f4')
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(.6)
        s.set_color(SOFT)
    ax.text(110.2, -7.35, 'JAVA', ha='center', va='center', fontsize=7, fontfamily=F['semi'], color=SOFT)


def footer(fig, text, y=0.028, x=0.035):
    fig.text(x, y, text, fontsize=7.2, fontfamily=F['text'], color=SOFT, ha='left', va='bottom', linespacing=1.5)


def sheet_title(fig, text, x=0.035, y=0.955, size=24):
    fig.text(x, y, text, fontsize=size, fontfamily=F['title_b'], color=INK, ha='left', va='top')


SOURCE = ('Data: Copernicus Sentinel-5P TROPOMI, offline L3 NO₂ (ESA), processed in Google Earth Engine.  '
          'Boundaries: Kemendagri.  Elevation: SRTM 1 arc-second, contours every 500 m.\n'
          'Monthly means of daily overpasses (about 13:30 local time); cells with fewer than 70% clear months are hatched.  '
          'Geographic coordinates, WGS 84.  Grid 0.01° (about 1.1 km); the satellite footprint is about 5.5 × 3.5 km.')


def map_main(res, bounds, out):
    fig = plt.figure(figsize=(16, 10.4), facecolor=PAPER)
    ax = fig.add_axes([0.045, 0.10, 0.60, 0.80])
    br = nice_breaks(res['main'][res['region']])
    cmap = ListedColormap(NO2_CMAP(np.linspace(0, 1, len(br) - 1)))
    cmap.set_over(NO2_CMAP(1.0))
    cmap.set_under(NO2_CMAP(0.0))
    norm = BoundaryNorm(br, cmap.N)
    draw_base(ax, bounds, res['main'], cmap, norm, dem=res['dem'])
    graticule(ax)
    scalebar(ax, 107.05, -6.845)
    north(ax, 107.345, -6.80)

    x0 = 0.695
    sheet_title(fig, f'Tropospheric NO₂ over\nJabodetabek, {MAIN_YEARS[0]}–{MAIN_YEARS[1]}', x=x0, y=0.905, size=25)
    lg = fig.add_axes([x0, 0.66, 0.27, 0.085])
    legend_bar(lg, br, NO2_CMAP, 'Mean column, µmol/m²', fmt='{:g}', nodata='Fewer than 70%\nclear months')

    bx = fig.add_axes([x0 + 0.105, 0.285, 0.165, 0.33])
    names = [u['name'] for u in res['units']]
    vals = [u['mean'] for u in res['units']]
    cols = [cmap(norm(v)) for v in vals]
    yy = np.arange(len(vals))[::-1]
    bx.barh(yy, vals, color=cols, height=.68, edgecolor='none')
    for y, v in zip(yy, vals):
        bx.text(v + max(vals) * .02, y, f'{v:.0f}', va='center', ha='left', fontsize=7.8, fontfamily=F['mono'], color=INK)
    bx.set_yticks(yy)
    bx.set_yticklabels(names, fontsize=8.2, fontfamily=F['text'], color=INK)
    bx.set_xlim(0, max(vals) * 1.18)
    bx.set_xticks([])
    for s in ('top', 'right', 'bottom'):
        bx.spines[s].set_visible(False)
    bx.spines['left'].set_color(FAINT)
    bx.spines['left'].set_linewidth(.6)
    bx.tick_params(axis='y', length=0, pad=6)
    fig.text(x0, 0.635, 'Mean by city and regency, µmol/m²', fontsize=9, fontfamily=F['semi'], color=INK)

    ins = fig.add_axes([x0, 0.105, 0.20, 0.13])
    inset(ins, bounds)
    footer(fig, SOURCE)
    fig.savefig(out, dpi=200, facecolor=PAPER)
    plt.close(fig)
    return br


def map_annual(res, bounds, out):
    fig = plt.figure(figsize=(16, 10.4), facecolor=PAPER)
    sheet_title(fig, 'Tropospheric NO₂ by year, Jabodetabek', size=22)
    allv = np.concatenate([a[res['region']] for a in res['annual'].values()])
    br = nice_breaks(allv)
    cmap = ListedColormap(NO2_CMAP(np.linspace(0, 1, len(br) - 1)))
    cmap.set_over(NO2_CMAP(1.0))
    cmap.set_under(NO2_CMAP(0.0))
    norm = BoundaryNorm(br, cmap.N)
    pw, ph, gx, gy = 0.215, 0.33, 0.02, 0.035
    pos = [(0.035 + c * (pw + gx), 0.53 - r * (ph + gy)) for r in range(2) for c in range(4)]
    bk = [d for d, _, _ in res['breaks']]
    for i, y in enumerate(ANNUAL_YEARS):
        ax = fig.add_axes([pos[i][0], pos[i][1], pw, ph])
        draw_base(ax, bounds, res['annual'][y], cmap, norm, labels=False, dem=None, small=True)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(.6)
            s.set_color(INK)
        ax.text(0.04, 0.95, str(y), transform=ax.transAxes, fontsize=17, fontfamily=F['title_b'], color=INK, va='top',
                path_effects=[pe.withStroke(linewidth=3, foreground='white')], zorder=30)
        ax.text(0.04, 0.80, f"{res['ann_region'][y]:.0f} µmol/m²", transform=ax.transAxes, fontsize=8.5,
                fontfamily=F['mono'], color=INK, va='top', path_effects=[pe.withStroke(linewidth=2.5, foreground='white')], zorder=30)
        tag = 'processor v1.x' if y <= 2020 else 'processor v1.x, then v2.2 from July' if y == 2021 else 'processor v2.x'
        ax.text(0.96, 0.04, tag, transform=ax.transAxes,
                fontsize=7, fontfamily=F['text'], color=SOFT, ha='right', va='bottom',
                path_effects=[pe.withStroke(linewidth=2, foreground='white')], zorder=30)
    lx, ly = pos[7]
    lg = fig.add_axes([lx + 0.01, ly + ph - 0.12, pw - 0.02, 0.09])
    legend_bar(lg, br, NO2_CMAP, 'Annual mean column, µmol/m²', fs=7.5)
    nk = fig.add_axes([lx + 0.01, ly + ph - 0.14, 0.02, 0.022])
    nk.add_patch(Rectangle((0, 0), 1, 1, facecolor=NODATA, edgecolor='#a9a9a4', hatch='//////', lw=.5))
    nk.set_xlim(0, 1)
    nk.set_ylim(0, 1)
    nk.axis('off')
    fig.text(lx + 0.036, ly + ph - 0.129, 'Fewer than 70% clear months', fontsize=7.5, fontfamily=F['text'], color=SOFT, va='center')
    note = ('From July 2021 the operational NO₂ product moved to\nprocessor v2.2, which retrieves higher columns over\n'
            'polluted areas (10–40% in validation studies).\nYears before and after the change are not directly\n'
            'comparable; compare within 2019–2020 or 2022–2025.')
    fig.text(lx + 0.01, ly + ph - 0.185, note, fontsize=8, fontfamily=F['text'], color=INK, va='top', linespacing=1.55)
    footer(fig, SOURCE)
    fig.savefig(out, dpi=200, facecolor=PAPER)
    plt.close(fig)


def map_psbb(res, bounds, out):
    fig = plt.figure(figsize=(16, 10.4), facecolor=PAPER)
    sheet_title(fig, 'NO\u2082 during the first PSBB, 2020', size=24)
    p = res['psbb']
    both = np.concatenate([res['w19'][res['region']], res['w20'][res['region']]])
    br = nice_breaks(both, 7)
    cmap = ListedColormap(NO2_CMAP(np.linspace(0, 1, len(br) - 1)))
    cmap.set_over(NO2_CMAP(1.0))
    cmap.set_under(NO2_CMAP(0.0))
    norm = BoundaryNorm(br, cmap.N)
    for i, (key, yr) in enumerate([('w19', '2019'), ('w20', '2020')]):
        ax = fig.add_axes([0.035, 0.52 - i * 0.385, 0.30, 0.345])
        draw_base(ax, bounds, res[key], cmap, norm, labels=False, small=True)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(.6)
            sp.set_color(INK)
        ax.text(0.04, 0.95, f'10 Apr \u2013 20 May {yr}', transform=ax.transAxes, fontsize=12, fontfamily=F['title_b'], color=INK,
                va='top', path_effects=[pe.withStroke(linewidth=3, foreground='white')], zorder=30)
    lg = fig.add_axes([0.035, 0.045, 0.30, 0.06])
    legend_bar(lg, br, NO2_CMAP, 'Mean column, \u00b5mol/m\u00b2', fs=7.5, nodata='Fewer than\n5 clear days')

    ax = fig.add_axes([0.37, 0.12, 0.42, 0.76])
    dbr = np.arange(-60, 61, 15)
    dcols = DIV_CMAP(np.linspace(0, 1, len(dbr) - 1))
    ax.set_xlim(W, E)
    ax.set_ylim(S, N)
    ax.set_aspect(1 / np.cos(np.radians((S + N) / 2)))
    ax.set_facecolor('#eef2f4')
    for u in bounds['context']:
        for r in u['rings']:
            ax.add_patch(PathPatch(Path(r), facecolor='#f1efea', edgecolor='white', lw=.6, zorder=1))
    order = sorted(bounds['units'], key=lambda u: -res['masks'][u['code']].sum())
    for u in order:
        d = p['units'][u['code']]
        if d['ok']:
            j = int(np.clip(np.digitize(d['change'], dbr) - 1, 0, len(dcols) - 1))
            kw = dict(facecolor=dcols[j], edgecolor='white', lw=1.4)
        else:
            kw = dict(facecolor=NODATA, edgecolor='white', lw=1.4, hatch='//////')
        for r in u['rings']:
            ax.add_patch(PathPatch(Path(r), zorder=3, **kw))
    _, _, glon, glat = grid()
    for code, (tx, ty) in CALLOUT.items():
        d = p['units'][code]
        m = res['masks'][code]
        cy, cx = np.argwhere(m).mean(0)
        px, py = glon[0] + cx * STEP, glat[0] - cy * STEP
        ax.plot([tx, px], [ty, py], color=INK, lw=.6, zorder=8)
        ax.plot(px, py, 'o', ms=2.6, color=INK, zorder=8)
        val = f"{d['change']:+.0f}%" if d['ok'] else 'n/a'
        ha = 'right' if tx < px - 0.05 else 'center'
        ax.text(tx, ty + 0.006, UNITS[code][0], ha=ha, va='bottom', fontsize=7.4, fontfamily=F['semi'], color=INK, zorder=9,
                path_effects=[pe.withStroke(linewidth=2.4, foreground='white')])
        ax.text(tx, ty - 0.004, val, ha=ha, va='top', fontsize=9, fontfamily=F['mono_b'], color=INK, zorder=9,
                path_effects=[pe.withStroke(linewidth=2.4, foreground='white')])
    for code, (txt, x, y) in LABELS.items():
        if code in CALLOUT:
            continue
        d = p['units'][code]
        val = f"{d['change']:+.0f}%" if d['ok'] else 'n/a'
        dark = d['ok'] and abs(d['change']) >= 30
        col = 'white' if dark else INK
        halo = [] if dark else [pe.withStroke(linewidth=2.2, foreground='white')]
        ax.text(x, y + 0.012, txt.replace('\n', ' ') if len(txt) < 14 else txt, ha='center', va='bottom', fontsize=7.2,
                fontfamily=F['semi'], color=col, zorder=7, linespacing=1.0, path_effects=halo)
        ax.text(x, y + 0.004, val, ha='center', va='top', fontsize=9, fontfamily=F['mono_b'], color=col, zorder=7, path_effects=halo)
    ax.text(106.32, -5.86, 'Java Sea', fontsize=9, fontfamily=F['title'], style='italic', color='#4f7083', zorder=7)
    graticule(ax, fs=7)
    scalebar(ax, 107.05, -6.845)
    north(ax, 107.345, -6.80)
    lg2 = fig.add_axes([0.815, 0.70, 0.17, 0.08])
    legend_bar(lg2, dbr, DIV_CMAP, 'Change 2020 vs 2019, %', fmt='{:+g}', fs=7.5, extend_hi=False)
    fig.text(0.815, 0.655, 'Hatched: too few clear days to compare', fontsize=7.5, fontfamily=F['text'], color=SOFT)
    fig.text(0.815, 0.60, f"{p['dki_pct']:+.0f}%", fontsize=40, fontfamily=F['title_b'], color='#123f73', va='top')
    fig.text(0.815, 0.515, 'Jakarta, same six weeks\nin 2020 against 2019', fontsize=9.5, fontfamily=F['text'], color=INK, va='top', linespacing=1.4)
    fig.text(0.815, 0.44, f"{p['reg_pct']:+.0f}%", fontsize=24, fontfamily=F['title_b'], color='#3d77b3', va='top')
    fig.text(0.815, 0.385, 'all of Jabodetabek', fontsize=9.5, fontfamily=F['text'], color=INK, va='top')
    fig.text(0.815, 0.31, ('PSBB began in Jakarta on 10 April\n2020. Both windows end before the\n'
                           'Lebaran homecoming. One year of\nweather differences is not removed,\nso the change is indicative.'),
             fontsize=8.2, fontfamily=F['text'], color=SOFT, va='top', linespacing=1.55)
    footer(fig, SOURCE.split('\n')[0] + '\nMean of daily overpasses in each window. Change per city or regency uses only cells with at least 5 clear days in both years; '
           'units where fewer than half the cells qualify are hatched.  Geographic coordinates, WGS 84.', x=0.37)
    fig.savefig(out, dpi=200, facecolor=PAPER)
    plt.close(fig)


def charts(res, out):
    fig = plt.figure(figsize=(16, 10.4), facecolor=PAPER)
    sheet_title(fig, 'NO₂ through the years, seasons and week', size=22)
    ax = fig.add_axes([0.06, 0.52, 0.90, 0.33])
    t = [dt.date(y, m, 15) for y, m in res['months']]
    r = np.where(res['good'], res['rmean'], np.nan)
    ax.plot(t, r, color='#bf3a33', lw=1.3, marker='o', ms=2.4, zorder=3)
    k = 12
    rr = np.array([np.nanmean(r[max(0, i - k // 2):i + k // 2]) if np.isfinite(r[max(0, i - k // 2):i + k // 2]).sum() >= 8 else np.nan
                   for i in range(len(r))])
    ax.plot(t, rr, color=INK, lw=2.2, zorder=4)
    ax.axvspan(dt.date(2020, 4, 10), dt.date(2020, 6, 4), color='#3d77b3', alpha=.15, lw=0, zorder=1)
    ax.text(dt.date(2020, 5, 7), np.nanmax(r) * 1.02, 'PSBB', ha='center', va='bottom', fontsize=8, fontfamily=F['semi'], color='#123f73')
    for d, lab, _ in res['breaks']:
        ax.axvline(d, color=SOFT, lw=.8, ls=(0, (3, 3)), zorder=2)
        ax.text(d, np.nanmin(r) * .92, f' {lab}', fontsize=7.5, fontfamily=F['mono'], color=SOFT, va='bottom', ha='left')
    ax.set_ylabel('µmol/m²', fontsize=9, fontfamily=F['text'], color=SOFT)
    ax.set_ylim(np.nanmin(r) * .88, np.nanmax(r) * 1.1)
    _clean(ax)
    ax.text(0, 1.06, 'Monthly mean over Jabodetabek and 12-month running mean', transform=ax.transAxes, fontsize=11,
            fontfamily=F['semi'], color=INK)

    bx = fig.add_axes([0.06, 0.10, 0.42, 0.30])
    mos = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    cv = [c[1] for c in res['clim']]
    bx.bar(range(12), cv, color=['#8db7da' if m in (11, 12, 1, 2, 3) else '#ec9640' if m in (6, 7, 8, 9) else '#d9cfc0'
                                 for m in range(1, 13)], width=.7)
    bx.set_xticks(range(12))
    bx.set_xticklabels(mos, fontsize=8, fontfamily=F['text'], color=INK)
    _clean(bx)
    bx.set_ylabel('µmol/m²', fontsize=9, fontfamily=F['text'], color=SOFT)
    from matplotlib.patches import Patch
    bx.legend(handles=[Patch(color='#8db7da', label='Rainy season, Nov\u2013Mar'), Patch(color='#ec9640', label='Dry season, Jun\u2013Sep')],
              loc='upper left', frameon=False, prop={'family': F['text'], 'size': 8}, handlelength=1.2)
    bx.set_ylim(0, max(v for v in cv if np.isfinite(v)) * 1.25)
    bx.text(0, 1.08, f'Average month, {MAIN_YEARS[0]}–{MAIN_YEARS[1]}', transform=bx.transAxes, fontsize=11, fontfamily=F['semi'], color=INK)

    cx = fig.add_axes([0.56, 0.10, 0.40, 0.30])
    names = [w[0] for w in res['week']]
    vals = [w[2] for w in res['week']]
    cx.bar(range(7), vals, color=[INK if n not in ('Sat', 'Sun') else '#3d77b3' for n in names], width=.66)
    cx.set_xticks(range(7))
    cx.set_xticklabels(names, fontsize=8.5, fontfamily=F['text'], color=INK)
    lo = min(vals) * .8
    cx.set_ylim(lo, max(vals) * 1.08)
    for i, v in enumerate(vals):
        cx.text(i, v + (max(vals) - lo) * .02, f'{v:.0f}', ha='center', va='bottom', fontsize=8, fontfamily=F['mono'], color=INK)
    _clean(cx)
    cx.set_ylabel('µmol/m²', fontsize=9, fontfamily=F['text'], color=SOFT)
    head = f'Day of the week over Jakarta, {MAIN_YEARS[0]}–{MAIN_YEARS[1]}'
    if res['sunday'] is not None:
        head += f'  ·  Sunday {res["sunday"]:+.0f}% against weekdays'
    cx.text(0, 1.08, head, transform=cx.transAxes, fontsize=11, fontfamily=F['semi'], color=INK)
    cx.text(1, -0.16, f'Each bar averages {min(w[3] for w in res["week"])}\u2013{max(w[3] for w in res["week"])} clear days.  Axis does not start at zero', transform=cx.transAxes, ha='right', fontsize=7, fontfamily=F['text'], color=SOFT)
    footer(fig, ('Data: Copernicus Sentinel-5P TROPOMI, offline L3 NO₂ (ESA), processed in Google Earth Engine.  '
                 'Months with fewer than 60% valid cells over Jabodetabek are left out.\n'
                 'Dashed lines mark processor changes; values on either side of a line are not directly comparable.'))
    fig.savefig(out, dpi=200, facecolor=PAPER)
    plt.close(fig)


def _clean(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(FAINT)
        ax.spines[s].set_linewidth(.6)
    ax.tick_params(colors=SOFT, labelsize=8, length=3, width=.5)
    for t in ax.get_yticklabels() + ax.get_xticklabels():
        t.set_fontfamily(F['mono'])
    ax.grid(axis='y', color='#e6e3dd', lw=.6)
    ax.set_axisbelow(True)


def report(res, path):
    L = ['Tropospheric NO2 over Jabodetabek (Sentinel-5P TROPOMI)', '']
    L += res['qc'] + ['', f'Mean by city and regency, {MAIN_YEARS[0]}-{MAIN_YEARS[1]} (umol/m2):']
    L += [f"  {u['name']:<20} {u['mean']:7.1f}   p90 {u['p90']:7.1f}   cells {u['pixels']}" for u in res['units']]
    L += ['', 'Average month (Jabodetabek):'] + [f'  {m:>2}  {v:6.1f}  ({n} years)' for m, v, n in res['clim']]
    L += ['', 'Day of week (name, Jabodetabek, Jakarta, median valid days):'] + [f'  {a}  {b:6.1f}  {c:6.1f}  {d}' for a, b, c, d in res['week']]
    open(path, 'w').write('\n'.join(L) + '\n')
    import csv
    with open(os.path.join(os.path.dirname(path), 'monthly_jabodetabek.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['month', 'mean_umol_m2', 'valid_cell_share', 'used'])
        for (y, m), v, c, g in zip(res['months'], res['rmean'], res['cover'], res['good']):
            w.writerow([f'{y}-{m:02d}', '' if not np.isfinite(v) else round(v, 2), round(float(c), 3), int(g)])
    with open(os.path.join(os.path.dirname(path), 'units_mean.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['code', 'name', f'mean_{MAIN_YEARS[0]}_{MAIN_YEARS[1]}_umol_m2', 'p90', 'cells'])
        for u in res['units']:
            w.writerow([u['code'], u['name'], round(u['mean'], 2), round(u['p90'], 2), u['pixels']])
    return '\n'.join(L)


if __name__ == '__main__':
    import ee
    ee.Authenticate()
    load_fonts('fonts')
    bounds = load_boundaries('admin')
    out = 'no2_jabodetabek'
    os.makedirs(out, exist_ok=True)
    ee_extract(os.path.join(out, 'no2_raw.npz'), PROJECT)
    res = analyse(os.path.join(out, 'no2_raw.npz'), bounds)
    print(report(res, os.path.join(out, '05_report.txt')))
    if res['fail']:
        raise SystemExit('QC failed: ' + '; '.join(res['fail']))
    map_main(res, bounds, os.path.join(out, '01_no2_map.png'))
    map_annual(res, bounds, os.path.join(out, '02_no2_by_year.png'))
    map_psbb(res, bounds, os.path.join(out, '03_psbb_change.png'))
    charts(res, os.path.join(out, '04_no2_charts.png'))
