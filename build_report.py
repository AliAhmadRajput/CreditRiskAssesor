"""Render report/index.html from report/metrics.json and the PNGs in report/.

Run after train.py:  python build_report.py
The output is one self-contained file (images embedded), so it can be emailed,
hosted anywhere, or printed to PDF.
"""
import base64, json, sys
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

ROOT = Path(__file__).parent
REPORT = ROOT / 'report'
IMAGES = ['confusion', 'pr_curve', 'calibration', 'shap_bar', 'shap_beeswarm', 'shap_waterfall']


def embed(name):
    p = REPORT / f'{name}.png'
    if not p.exists():
        print(f'  missing: {p.name} (section skipped)')
        return None
    return 'data:image/png;base64,' + base64.b64encode(p.read_bytes()).decode()


def main():
    mpath = REPORT / 'metrics.json'
    if not mpath.exists():
        sys.exit('report/metrics.json not found. Run train.py first.')
    m = json.loads(mpath.read_text())

    env = Environment(loader=FileSystemLoader(ROOT), autoescape=True)
    env.globals['pct'] = lambda x: f'{x * 100:.0f}%'

    html = env.get_template('templates/report.html').render(
        m=m, img={n: embed(n) for n in IMAGES})
    out = REPORT / 'index.html'
    out.write_text(html, encoding='utf-8')
    print(f'wrote {out} ({out.stat().st_size // 1024} KB)')


if __name__ == '__main__':
    main()