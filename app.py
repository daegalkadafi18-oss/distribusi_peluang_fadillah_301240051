import os, json, math, time, urllib.request, urllib.error
import numpy as np
from scipy import stats
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify

load_dotenv(); load_dotenv('.env.local')
app = Flask(__name__)

# nama, diskrit, parameter default, kueri default, rumus
D = {
 'binomial': ('Binomial', 1, {'n':6,'p':.25}, ('eq',2,3), r'P(x)={}_nC_x\,p^x(1-p)^{n-x}'),
 'hypergeometric': ('Hipergeometrik', 1, {'N':20,'S':8,'n':5}, ('eq',3,4), r'P(x)=\frac{{}_SC_x\;{}_{N-S}C_{n-x}}{{}_NC_n}'),
 'geometric': ('Geometrik', 1, {'p':.2}, ('eq',3,5), r'P(X=k)=(1-p)^{k-1}p'),
 'poisson': ('Poisson', 1, {'mu':5}, ('eq',2,4), r'P(x)=\frac{\mu^x e^{-\mu}}{x!}'),
 'uniform': ('Uniform', 0, {'a':70,'b':90}, ('between',75,85), r'f(x)=\frac{1}{b-a}'),
 'normal': ('Normal', 0, {'mu':4200,'sigma':225}, ('between',4200,4600), r'f(x)=\frac{1}{\sigma\sqrt{2\pi}}e^{-\frac{(x-\mu)^2}{2\sigma^2}},\; Z=\frac{x-\mu}{\sigma}'),
 'gamma': ('Gamma', 0, {'alpha':2,'beta':3}, ('le',6,9), r'f(x)=\frac{x^{\alpha-1}e^{-x/\beta}}{\beta^\alpha\Gamma(\alpha)}'),
 'beta': ('Beta', 0, {'alpha':2,'beta':5}, ('le',.3,.6), r'f(x)=\frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha,\beta)}'),
}

def need(ok, msg):
    if not ok: raise ValueError(msg)

def build(k, p):
    if k in ('binomial','hypergeometric'):
        need(all(p[i] == int(p[i]) and 0 <= p[i] <= 1000 for i in p if i != 'p'), 'N, S, n harus bulat 0-1000')
    if 'p' in p: need(0 < p['p'] <= 1 if k == 'geometric' else 0 <= p['p'] <= 1, 'p harus di antara 0 dan 1')
    if k == 'binomial': return stats.binom(int(p['n']), p['p'])
    if k == 'hypergeometric':
        need(p['N'] > 0 and p['S'] <= p['N'] and p['n'] <= p['N'], 'S dan n tidak boleh melebihi N')
        return stats.hypergeom(int(p['N']), int(p['S']), int(p['n']))
    if k == 'geometric': need(p['p'] >= .001, 'p minimal 0,001'); return stats.geom(p['p'])
    if k == 'poisson': need(0 < p['mu'] <= 500, 'mu harus > 0 dan <= 500'); return stats.poisson(p['mu'])
    if k == 'uniform': need(p['b'] > p['a'], 'b harus > a'); return stats.uniform(p['a'], p['b']-p['a'])
    if k == 'normal': need(p['sigma'] > 0, 'sigma harus > 0'); return stats.norm(p['mu'], p['sigma'])
    need(p['alpha'] > 0 and p['beta'] > 0, 'alpha dan beta harus > 0')
    return stats.gamma(p['alpha'], scale=p['beta']) if k == 'gamma' else stats.beta(p['alpha'], p['beta'])

def solve(body):
    k = body['id']; name, disc, default, _, tex = D[k]
    p = {i: float(body['params'][i]) for i in default}
    op = body['op']; x = float(body['x']); y = float(body['x2']) if op == 'between' else x
    need(all(map(math.isfinite, [*p.values(), x, y])), 'Input harus angka')
    need(y >= x, 'Batas atas harus >= batas bawah')
    d = build(k, p)
    if disc:
        need(x == int(x) and y == int(y) and 0 <= x <= 5000 and y <= 5000, 'x harus bulat 0-5000')
        if k in ('binomial','hypergeometric'): need(y <= p['n'], 'x tidak boleh melebihi n')
    lo_cdf = d.cdf(x-1 if disc else x)
    prob = {'eq': d.pmf(x) if disc else 0, 'le': d.cdf(x), 'ge': 1-lo_cdf, 'between': d.cdf(y)-lo_cdf}[op]
    prob = max(0.0, float(prob)); mean, var = float(d.mean()), float(d.var())
    L = {'eq':f'X={x:g}','le':fr'X\le {x:g}','ge':fr'X\ge {x:g}','between':fr'{x:g}\le X\le {y:g}'}[op]
    sub = ', '.join(f'{i}={v:g}' for i, v in p.items()).replace('alpha', r'\alpha').replace('beta=', r'\beta=').replace('mu=', r'\mu=').replace('sigma=', r'\sigma=')
    steps = [['Rumus dasar', tex], ['Substitusi parameter', sub]]
    if disc:
        n, S, N, q = p.get('n',0), p.get('S',0), p.get('N',0), p.get('p',0)
        f = {'binomial': lambda: fr'{{}}_{{{n:g}}}C_{{{x:g}}}({q:g})^{{{x:g}}}({1-q:g})^{{{n-x:g}}}',
             'hypergeometric': lambda: fr'\frac{{{{}}_{{{S:g}}}C_{{{x:g}}}\;{{}}_{{{N-S:g}}}C_{{{n-x:g}}}}}{{{{}}_{{{N:g}}}C_{{{n:g}}}}}',
             'geometric': lambda: fr'({1-q:g})^{{{x-1:g}}}({q:g})',
             'poisson': lambda: fr'\frac{{{p["mu"]:g}^{{{x:g}}}e^{{-{p["mu"]:g}}}}}{{{x:g}!}}'}[k]()
        steps.append([f'Peluang titik x = {x:g}', f'P(X={x:g})={f}={d.pmf(x):.6f}'])
    else:
        for v in ([x, y] if op == 'between' else [x]):
            z = fr'Z=\frac{{{v:g}-{p["mu"]:g}}}{{{p["sigma"]:g}}}={(v-p["mu"])/p["sigma"]:.4f},\;' if k == 'normal' else ''
            steps.append([f'Kumulatif di x = {v:g}', fr'{z}P(X\le {v:g})={d.cdf(v):.6f}'])
    steps += [['Hasil', f'P({L})={prob:.6f}'], ['Rata-rata dan varian', fr'\mu={mean:.4f},\;\sigma^2={var:.4f},\;\sigma={var**.5:.4f}']]
    if k == 'binomial' and body.get('cc'):
        need(var > 0, 'Varian nol, pendekatan Normal tidak bisa dipakai')
        a = -math.inf if op == 'le' else x-.5; b = math.inf if op == 'ge' else y+.5
        ap = stats.norm.cdf(b, mean, var**.5) - stats.norm.cdf(a, mean, var**.5)
        ok = p['n']*p['p'] >= 5 and p['n']*(1-p['p']) >= 5
        steps.append([f'Pendekatan Normal ±0,5 (syarat {"terpenuhi" if ok else "TIDAK terpenuhi"})', fr'P\approx {ap:.6f}'])
    # titik grafik
    if disc:
        a, b = int(max(0, d.ppf(.0001))), int(d.ppf(.9999))
        xs = np.arange(a, b+1); width = 1; pdf = d.pmf(xs); mid = xs
    else:
        a, b = (p['a'], p['b']) if k == 'uniform' else (0, 1) if k == 'beta' else (d.ppf(.0005), d.ppf(.9995))
        width = (b-a)/50; mid = a + (np.arange(50)+.5)*width; pdf = d.pdf(mid); xs = mid
    return dict(name=name, prob=prob, mean=mean, var=var, steps=steps, disc=bool(disc), lo=float(a), width=float(width),
                x=[float(f'{v:.5g}') for v in xs], pdf=np.nan_to_num(pdf).tolist(), cdf=d.cdf(mid).tolist()), d, (op, x, y)

@app.get('/')
def index():
    return render_template('index.html', dists=D)

@app.post('/api/solve')
def api_solve():
    try: return jsonify(solve(request.get_json())[0])
    except (ValueError, KeyError, TypeError) as e: return jsonify(error=str(e)), 400

@app.post('/api/simulate')
def api_sim():
    try:
        b = request.get_json(); r, d, (op, x, y) = solve(b)
        s = d.rvs(size=min(max(int(b['n']), 100), 10000))
        hit = {'eq': s == x if r['disc'] else s*0 == 1, 'le': s <= x, 'ge': s >= x, 'between': (s >= x) & (s <= y)}[op]
        return jsonify(samples=s.tolist(), hit=hit.astype(int).tolist())
    except (ValueError, KeyError, TypeError) as e: return jsonify(error=str(e)), 400

@app.post('/api/analyze')
def api_analyze():
    key = os.getenv('GEMINI_API_KEY')
    if not key: return jsonify(error='GEMINI_API_KEY belum diatur di server'), 500
    try:
        b = request.get_json(); r = solve(b)[0]
        data = {i: r[i] for i in ('name','prob','mean','var','steps')}
        task = ('Verifikasi lalu jelaskan langkah perhitungan ini.' if b.get('mode') == 'verify' else
                'Buat Rangkuman Eksekutif akademis dan satu Soal Studi Kasus Baru beserta kunci jawaban singkat.')
        prompt = f'Jawab dalam bahasa Indonesia, teks polos. {task}\nInput: {json.dumps(b)}\nHasil: {json.dumps(data)}'
        model = os.getenv('GEMINI_MODEL', 'gemini-flash-latest')
        req = urllib.request.Request(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent',
            json.dumps({'contents':[{'parts':[{'text':prompt}]}]}).encode(), {'content-type':'application/json','x-goog-api-key':key})
        # 503/429: coba lagi, lalu pindah ke model cadangan
        for i, m in enumerate(['gemini-flash-lite-latest', 'gemini-flash-lite-latest', model]):
            req.full_url = f'https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent'
            try:
                with urllib.request.urlopen(req, timeout=90) as res: j = json.load(res)
                break
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 503) or i == 2: raise
                time.sleep(2)
            except (TimeoutError, urllib.error.URLError):
                if i == 2: raise
        return jsonify(text=''.join(t.get('text','') for t in j['candidates'][0]['content']['parts']))
    except ValueError as e: return jsonify(error=str(e)), 400
    except Exception as e: return jsonify(error=f'Gemini gagal: {e}'), 502

if __name__ == '__main__':
    app.run(port=int(os.getenv('PORT', 5000)))