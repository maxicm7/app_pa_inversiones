# -*- coding: utf-8 -*-
"""
tension_engine.py — Motor de tensión de mercado para INVERSIONES PRO
=====================================================================
Autor: Maxi Morales

Extrae de la app de la tesis (app_tesis_fase_mercado.py, v2.22) la cadena que mide
la tensión y la estructura de correlación después de la tensión, con las mismas
fórmulas, y le agrega lo que necesita una app de asesoramiento:

  Tesis (mismas fórmulas y especificación principal)
    · GARCH(1,1) por activo, QMLE con multi-start
    · Umbral de Gumbel por momentos L sobre máximos por bloque, causal
    · h_it = 1 si |x_it| > τ_it ;  H_t = 1 si la proporción de activos en tensión ≥ κ
    · Q^(S)_t con los días de tensión hasta t−2, contraída hacia Q̄ con peso c/(n+c)
    · DCC-H con salto directo ω:  Q_t = (1−ωH_{t−1})·Q̃_t + ωH_{t−1}·Q^(S)_t
    · Test LR con corrección de frontera (½χ²₀ + ½χ²₁), VaR, Kupiec, Christoffersen
    · Clasificador de fases (sobre el último año)

  Asesoramiento (nuevo)
    · Diagnóstico del régimen actual: calma, tensión activa, episodio en curso, post-tensión
    · Pronóstico a un día de la correlación (DCC-H y DCC estándar) y cercanía a la estructura de estrés
    · Riesgo de la cartera con la correlación de calma, la de hoy y la de estrés
    · Coberturas que dejan de cubrir en tensión
    · Recomendaciones basadas en reglas explícitas
    · Backtest de una regla de reducción de exposición después de la tensión
    · Pesos robustos a la tensión (covarianza mezcla calma/estrés)

Advertencia que la app traslada al usuario: en el artículo 3 el indicador no sirvió como
alerta temprana de episodios del CISS. Lo que sí mide bien es CUÁNDO hay tensión y CÓMO
quedan las correlaciones después. Por eso las recomendaciones son de diagnóstico y de
preparación, no de predicción de caídas.

Sin dependencias de Streamlit: se puede usar desde la app, un notebook o un backend.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.linalg import solve_triangular
from scipy.stats import norm, chi2
from scipy.special import xlogy

# ═══════════════════════════════════════════════════════════════════════════
#  CONSTANTES Y ESPECIFICACIÓN
# ═══════════════════════════════════════════════════════════════════════════
TD = 252
EULER_GAMMA = 0.5772156649015329
PENALTY = -1e10
DCC_STATIONARITY = 0.998
OMEGA_BOUNDS = [(1e-6, 0.3), (0.5, 0.998), (0.0, 1.0)]
ALPHA_TEST = 0.05
UMBRAL_H_BAJO, UMBRAL_H_ALTO = 2.0, 10.0
MIN_INFORMATIVOS_POTENCIA = 60

# Especificación por defecto para asesorar: la tensión como ESTADO (retornos brutos,
# umbral con ventana expansiva). Con residuos z y ventana móvil cada activo supera su
# umbral ≈1 % de los días en cualquier régimen (nota [14] de la tesis), así que H_t no
# distingue crisis: sirve para la tesis, no para decirle a un cliente si hay tensión.
DEFAULT_CFG = {
    'stress_base': 'retornos',       # 'retornos' (estado) | 'residuos' (sorpresa)
    'threshold_window': 'expansiva',  # 'expansiva' | 'movil'
    'block_size': 5,
    'gumbel_window': 252,
    'confidence_gumbel': 0.95,
    'kappa': 0.30,
    'min_obs_qs': 10,
    'shrink_c': 20.0,
    'var_confidence': 0.99,
    'episode_gap': 20,
}

THESIS_SYSTEM = ['^GSPC', '^GDAXI', 'EEM', 'TLT', 'GLD', 'DX-Y.NYB']     # artículos 1 a 3
MARKET_SYSTEMS = {
    "Global de la tesis (6 activos)": THESIS_SYSTEM,
    "Global ampliado (8 activos)": ['^GSPC', '^GDAXI', '^N225', 'EEM', 'HYG', 'TLT', 'GLD', 'DX-Y.NYB'],
    "Argentina en USD + global (desde 2011)": ['ARGT', 'GGAL', 'YPF', '^GSPC', 'EEM', 'TLT', 'GLD'],
}

RIESGO = {'^GSPC', '^GDAXI', 'EEM', '^STOXX50E', '^N225', 'HYG', 'USO', 'BTC-USD', '^MERV', 'ARGT',
          'GGAL', 'YPF', 'EWZ', 'SPY', 'QQQ', 'VOO', 'IVV'}
REFUGIO = {'TLT', 'GLD', 'DX-Y.NYB', 'UUP', 'IEF', 'SHY', 'IAU', 'BIL', 'AGG', 'BND', 'SGOV', 'TIP'}


def default_class(ticker):
    t = ticker.upper()
    if t in REFUGIO:
        return 'refugio'
    return 'riesgo'


# ═══════════════════════════════════════════════════════════════════════════
#  DATOS
# ═══════════════════════════════════════════════════════════════════════════

def clean_prices(prices):
    """Sin zona horaria, sin sábados ni domingos (nota [12] de la tesis), forward-fill."""
    p = prices.copy()
    p.index = pd.to_datetime(p.index)
    if getattr(p.index, 'tz', None) is not None:
        p.index = p.index.tz_localize(None)
    p = p.dropna(axis=1, how='all')
    p = p[p.index.dayofweek < 5]
    p = p.where(p > 0)
    return p.ffill().dropna(how='any')


def log_returns(prices):
    r = np.log(prices / prices.shift(1))
    return r.replace([np.inf, -np.inf], np.nan).dropna(how='any')


# ═══════════════════════════════════════════════════════════════════════════
#  GARCH(1,1) POR ACTIVO (tesis, Sección 3.2.3)
# ═══════════════════════════════════════════════════════════════════════════

def _garch11_sigma2(omega, alpha, beta, r, sigma2_0):
    x = np.empty(len(r))
    x[0] = sigma2_0
    x[1:] = omega + alpha * r[:-1] ** 2
    return lfilter([1.0], [1.0, -beta], x)


def _garch11_neg_loglik(theta, r):
    omega, alpha, beta = theta
    v = np.var(r)
    sigma2 = np.clip(_garch11_sigma2(omega, alpha, beta, r, v if v > 1e-12 else 1e-6), 1e-12, None)
    ll = -0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + r ** 2 / sigma2)
    return 1e10 if not np.isfinite(ll) else -ll


def fit_garch11(r):
    r = np.asarray(r, dtype=float)
    r = r[~np.isnan(r)]
    scale = 100.0
    rs = r * scale
    bounds = [(1e-8, None), (1e-6, 0.999), (1e-6, 0.999)]
    cons = ({'type': 'ineq', 'fun': lambda th: 0.999 - (th[1] + th[2])},)
    var_rs = np.var(rs) if np.var(rs) > 1e-8 else 1.0
    starts = [(var_rs * 0.05, 0.05, 0.90), (var_rs * 0.10, 0.10, 0.85),
              (var_rs * 0.05, 0.02, 0.95), (var_rs * 0.20, 0.15, 0.75)]
    best = None
    for s0 in starts:
        try:
            res = minimize(_garch11_neg_loglik, x0=np.array(s0), args=(rs,), method='SLSQP',
                           bounds=bounds, constraints=cons, options={'maxiter': 1000, 'ftol': 1e-12})
        except Exception:
            continue
        if res is None or not np.isfinite(res.fun):
            continue
        if best is None or (res.success and not best.success) or \
           (res.success == best.success and res.fun < best.fun):
            best = res
    if best is None:
        omega, alpha, beta, conv = 0.05 * np.var(r), 0.08, 0.85, False
    else:
        omega, alpha, beta = best.x
        omega, conv = omega / scale ** 2, bool(best.success)
    v = np.var(r)
    sigma2 = np.clip(_garch11_sigma2(omega, alpha, beta, r, v if v > 1e-12 else 1e-6), 1e-12, None)
    sigma = np.sqrt(sigma2)
    return {'omega': float(omega), 'alpha': float(alpha), 'beta': float(beta), 'converged': conv,
            'sigma': sigma, 'z': r / sigma,
            'sigma2_next': float(omega + alpha * r[-1] ** 2 + beta * sigma2[-1])}


def garch_filter(returns):
    T, N = returns.shape
    sig = np.zeros((T, N))
    zs, rows, nxt = [], [], np.zeros(N)
    for i, col in enumerate(returns.columns):
        f = fit_garch11(returns[col].values)
        sig[:, i] = f['sigma']
        zs.append(f['z'])
        nxt[i] = np.sqrt(f['sigma2_next'])
        rows.append({'Activo': col, 'omega': f['omega'], 'alpha': f['alpha'], 'beta': f['beta'],
                     'persistencia': f['alpha'] + f['beta'], 'Convergió': f['converged'],
                     'Vol. anual hoy': nxt[i] * np.sqrt(TD)})
    z = pd.DataFrame(np.column_stack(zs), index=returns.index, columns=returns.columns)
    return z, sig, pd.DataFrame(rows), nxt


# ═══════════════════════════════════════════════════════════════════════════
#  UMBRAL EVT, INDICADOR H_t Y MATRIZ DE ESTRÉS
# ═══════════════════════════════════════════════════════════════════════════

def _gumbel_lmoments(x):
    """(loc, scale) de Gumbel por momentos L (Hosking, 1990)."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n < 5:
        return np.nan, np.nan
    b0 = x.mean()
    b1 = np.sum(np.arange(n) * x) / (n * (n - 1))
    l2 = 2 * b1 - b0
    if l2 <= 0:
        return np.nan, np.nan
    scale = l2 / np.log(2.0)
    return b0 - EULER_GAMMA * scale, scale


def gumbel_thresholds(X, confidence, window=252, block=5, expanding=True, min_points=10):
    """
    Umbral τ_it = loc − scale·ln(−ln α) de la Gumbel ajustada a los máximos de |X| en bloques
    completos anteriores a t (expansiva) o dentro de [t−window, t−1] (móvil). Idéntico a
    gumbel_rolling_params + gumbel_thresholds de la tesis; en la versión expansiva el ajuste
    solo cambia cuando se completa un bloque, así que se calcula una vez por bloque.
    """
    A = np.abs(np.asarray(X, dtype=float))
    T, N = A.shape
    thr = np.full((T, N), np.nan)
    c = np.log(-np.log(confidence))
    if T <= window:
        return thr
    for j in range(N):
        a = A[:, j]
        if expanding:
            nb = T // block
            bm = a[:nb * block].reshape(nb, block).max(axis=1)
            vals = np.full(nb + 1, np.nan)
            for m in range(min_points, nb + 1):
                d = bm[:m]
                d = d[np.isfinite(d)]
                if len(d) >= min_points:
                    lo, sc = _gumbel_lmoments(d)
                    vals[m] = lo - sc * c
            ts = np.arange(window, T)
            thr[ts, j] = vals[np.minimum(ts // block, nb)]
        else:
            for t in range(window, T):
                w = a[t - window:t]
                w = w[np.isfinite(w)]
                m = len(w) // block
                if m < min_points:
                    continue
                lo, sc = _gumbel_lmoments(w[len(w) - m * block:].reshape(m, block).max(axis=1))
                thr[t, j] = lo - sc * c
    return thr


def stress_indicators(X, thr):
    a = np.abs(np.asarray(X, dtype=float))
    return np.where(np.isnan(thr), 0, (a > np.nan_to_num(thr, nan=np.inf)).astype(int))


def ensure_pd(M, min_eig=1e-6):
    S = (M + M.T) / 2
    w, V = np.linalg.eigh(S)
    return V @ np.diag(np.maximum(w, min_eig)) @ V.T


def _to_corr(M):
    d = np.sqrt(np.clip(np.diag(M), 1e-12, None))
    return M / np.outer(d, d)


def recursive_Qstress(Z, H, Q_bar, min_obs=10, shrink_c=20.0):
    """Q^(S)_t con los días H_s = 1, s ≤ t−2, contraída hacia Q̄ (tesis, Sección 3.4.5)."""
    T, N = Z.shape
    Qs = np.empty((T, N, N))
    active = np.zeros(T, dtype=bool)
    cum, cnt, last, corr = np.zeros((N, N)), 0, -1, None
    for t in range(T):
        s = t - 2
        if s >= 0 and H[s] == 1:
            cum += np.outer(Z[s], Z[s])
            cnt += 1
        if cnt < min_obs:
            Qs[t] = Q_bar
            continue
        if cnt != last:
            corr = ensure_pd(_to_corr(cum / cnt))
            last = cnt
        dl = min(1.0, shrink_c / (cnt + shrink_c))
        Qs[t] = (1 - dl) * corr + dl * Q_bar
        active[t] = True
    return Qs, active


def Qstress_next(Z, H, Q_bar, min_obs=10, shrink_c=20.0):
    """Q^(S)_{T+1}: con todos los días de tensión hasta T−1 (misma regla, un paso adelante)."""
    idx = np.flatnonzero(np.asarray(H)[:len(Z) - 1] == 1)
    if len(idx) < min_obs:
        return Q_bar.copy(), False
    corr = ensure_pd(_to_corr(Z[idx].T @ Z[idx] / len(idx)))
    dl = min(1.0, shrink_c / (len(idx) + shrink_c))
    return (1 - dl) * corr + dl * Q_bar, True


def count_informative_days(H, active, t_start):
    H = np.asarray(H)
    idx = np.arange(max(t_start, 1), len(H))
    return int(np.sum((H[idx - 1] == 1) & active[idx])) if len(idx) else 0


def tension_episodes(H, gap=20):
    idx = np.flatnonzero(np.asarray(H) == 1)
    if len(idx) == 0:
        return []
    eps, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > gap:
            eps.append((start, prev))
            start = i
        prev = i
    eps.append((start, prev))
    return eps


# ═══════════════════════════════════════════════════════════════════════════
#  DCC-H CON SALTO DIRECTO ω (tesis, notas [1], [28])
# ═══════════════════════════════════════════════════════════════════════════

def _lik_from_Q(Z, Q):
    d = np.sqrt(np.clip(np.einsum('tii->ti', Q), 1e-12, None))
    R = Q / (d[:, :, None] * d[:, None, :])
    L = np.linalg.cholesky(R)
    logdet = 2.0 * np.sum(np.log(np.einsum('tii->ti', L)), axis=1)
    quad = np.einsum('ti,ti->t', Z, np.linalg.solve(R, Z[:, :, None])[:, :, 0])
    return -0.5 * (logdet + quad), R


def _dcc_vec(Z, H, Q_bar, Qs, a, b, omega):
    T, N = Z.shape
    Q = np.empty((T, N, N))
    Q[0] = Q_bar
    if T > 1:
        Z1 = Z[:-1]
        h = (np.asarray(H[:-1]) == 1)
        w = omega * h
        C = (1 - w)[:, None, None] * ((1 - a - b) * Q_bar + a * (Z1[:, :, None] * Z1[:, None, :])) \
            + w[:, None, None] * Qs[1:]
        beta = b * (1 - w)
        cuts = np.r_[0, np.flatnonzero(np.diff(h.astype(np.int8))) + 1, T - 1]
        prev = Q_bar
        for s_, e_ in zip(cuts[:-1], cuts[1:]):
            if e_ <= s_:
                continue
            bt = beta[s_]
            seg, _ = lfilter([1.0], [1.0, -bt], C[s_:e_], axis=0, zi=(bt * prev)[None])
            Q[1 + s_:1 + e_] = seg
            prev = seg[-1]
    contrib, R = _lik_from_Q(Z, Q)
    return contrib, Q, R


def _dcc_loop(Z, H, Q_bar, Qs, a, b, omega):
    T, N = Z.shape
    contrib = np.zeros(T)
    Qst, Rst = np.empty((T, N, N)), np.empty((T, N, N))
    eye, ok, Qp = np.eye(N), True, Q_bar
    for t in range(T):
        if t == 0:
            Qt = Q_bar.copy()
        else:
            z1 = Z[t - 1]
            Qt = (1 - a - b) * Q_bar + a * np.outer(z1, z1) + b * Qp
            if omega > 0 and H[t - 1] == 1:
                Qt = (1 - omega) * Qt + omega * Qs[t]
        Rt = _to_corr(Qt)
        try:
            L = np.linalg.cholesky(Rt)
        except np.linalg.LinAlgError:
            Rt = (Rt + 1e-6 * eye) / (1 + 1e-6)
            try:
                L = np.linalg.cholesky(Rt)
            except np.linalg.LinAlgError:
                L, ok = None, False
        if L is not None:
            v = solve_triangular(L, Z[t], lower=True, check_finite=False)
            contrib[t] = -0.5 * (2.0 * np.sum(np.log(np.diag(L))) + v @ v)
        else:
            contrib[t] = np.nan
        Qst[t], Rst[t], Qp = Qt, Rt, Qt
    return contrib, ok, Qst, Rst


def dcc_recursion(Z, H, Q_bar, Qs, a, b, omega=0.0):
    try:
        contrib, Q, R = _dcc_vec(Z, H, Q_bar, Qs, a, b, omega)
        if np.all(np.isfinite(contrib)):
            return contrib, True, Q, R
    except np.linalg.LinAlgError:
        pass
    return _dcc_loop(Z, H, Q_bar, Qs, a, b, omega)


def dcc_loglik(p, Z, H, Q_bar, Qs, t_start=1):
    a, b = float(p[0]), float(p[1])
    om = float(p[2]) if len(p) > 2 else 0.0
    if a < 0 or b < 0 or om < 0 or om > 1 or a + b >= 0.999:
        return PENALTY
    contrib, ok, _, _ = dcc_recursion(Z, H, Q_bar, Qs, a, b, om)
    c = contrib[t_start:]
    if not ok or not np.all(np.isfinite(c)):
        return PENALTY
    return float(np.sum(c))


def estimate_dcc(Z, H, Q_bar, Qs, t_start=1, with_omega=False, restricted=None):
    def neg(p):
        ll = dcc_loglik(p, Z, H, Q_bar, Qs, t_start)
        return 1e10 if (not np.isfinite(ll) or ll <= PENALTY) else -ll

    cons = ({'type': 'ineq', 'fun': lambda p: DCC_STATIONARITY - (p[0] + p[1])},)
    if with_omega:
        bounds = OMEGA_BOUNDS
        starts = [[0.02, 0.93, 0.05], [0.05, 0.85, 0.2]]
        if restricted is not None:
            ar, br = float(restricted[0]), float(restricted[1])
            starts = [[ar, br, 0.0], [ar, br, 0.02], [ar, br, 0.1], [ar, br, 0.3]] + starts
    else:
        bounds = OMEGA_BOUNDS[:2]
        starts = [[0.02, 0.95], [0.05, 0.90], [0.01, 0.97]]
    best = None
    for x0 in starts:
        try:
            r = minimize(neg, x0, method='SLSQP', bounds=bounds, constraints=cons,
                         options={'maxiter': 500, 'ftol': 1e-9})
        except Exception:
            continue
        if not np.isfinite(r.fun) or r.fun >= 1e9:
            continue
        if best is None or r.fun < best.fun:
            best = r
    if best is None:
        raise RuntimeError("La estimación del DCC no convergió desde ningún punto de partida.")
    return best


def likelihood_ratio_test(Z, H, Q_bar, Qs, active, t_start=1):
    """DCC-H (ω) contra DCC, p = ½·P(χ²₁ > LR) (Self y Liang, 1987)."""
    n_inf = count_informative_days(H, active, t_start)
    rr = estimate_dcc(Z, H, Q_bar, Qs, t_start, False)
    out = {'n_informativos': n_inf, 'params_restricted': np.asarray(rr.x), 'll_restricted': -rr.fun}
    if n_inf == 0:
        out.update({'identificado': False, 'lr': np.nan, 'p_value': np.nan,
                    'params_unrestricted': np.r_[rr.x, 0.0], 'll_unrestricted': -rr.fun})
        return out
    ru = estimate_dcc(Z, H, Q_bar, Qs, t_start, True, restricted=rr.x)
    lr = max(0.0, 2 * (-ru.fun + rr.fun))
    out.update({'identificado': True, 'lr': lr,
                'p_value': 0.5 * float(chi2.sf(lr, 1)) if lr > 1e-10 else 1.0,
                'params_unrestricted': np.asarray(ru.x), 'll_unrestricted': -ru.fun})
    return out


def forecast_R(Q_T, z_T, H_T, params, Q_bar, Qs_next):
    """Correlación pronosticada para T+1 con la misma recursión."""
    a, b = float(params[0]), float(params[1])
    om = float(params[2]) if len(params) > 2 else 0.0
    Qt = (1 - a - b) * Q_bar + a * np.outer(z_T, z_T) + b * Q_T
    if om > 0 and H_T == 1:
        Qt = (1 - om) * Qt + om * Qs_next
    return _to_corr(Qt)


# ═══════════════════════════════════════════════════════════════════════════
#  VaR Y BACKTESTING
# ═══════════════════════════════════════════════════════════════════════════

def calculate_var(R_t, sigma, weights=None, confidence=0.99):
    T, N = sigma.shape
    w = np.ones(N) / N if weights is None else np.asarray(weights, dtype=float)
    ws = sigma * w
    s2 = np.einsum('ti,tij,tj->t', ws, R_t, ws)
    return -np.sqrt(np.clip(s2, 1e-20, None)) * norm.ppf(1 - confidence)


def kupiec_test(v, confidence):
    v = np.asarray(v, dtype=int)
    n, x = len(v), int(v.sum())
    if n == 0:
        return np.nan, np.nan
    p, ph = 1 - confidence, x / n
    lr = max(0.0, -2 * ((xlogy(n - x, 1 - p) + xlogy(x, p)) - (xlogy(n - x, 1 - ph) + xlogy(x, ph))))
    return float(lr), float(chi2.sf(lr, 1))


def backtest_var(port, var, confidence):
    v = (np.asarray(port) < -np.asarray(var)).astype(int)
    _, kp = kupiec_test(v, confidence)
    return {'violaciones': int(v.sum()), 'esperadas': len(v) * (1 - confidence), 'n': len(v),
            'kupiec_p': kp}


# ═══════════════════════════════════════════════════════════════════════════
#  CLASIFICADOR DE FASES (tesis, notas [11], [15], [18]) — con el símbolo ω
# ═══════════════════════════════════════════════════════════════════════════

def _fase(fase, subfase, color, descripcion, caracteristicas, recomendaciones, nota=None):
    return {'fase': fase, 'subfase': subfase, 'color': color, 'descripcion': descripcion,
            'caracteristicas': caracteristicas, 'recomendaciones': recomendaciones, 'nota': nota}


def clasificar_fase(lr_p, kupiec_p, h_pct, identificado=True, n_inf=None,
                    min_inf=MIN_INFORMATIVOS_POTENCIA):
    h = h_pct
    if (not identificado) or lr_p is None or not np.isfinite(lr_p):
        return _fase('FASE INDETERMINADA', 'ω no identificado', '#6c757d',
                     'En el último año no hubo días de tensión con la matriz de estrés ya estimada: '
                     'el salto no puede estimarse ni testearse.',
                     ['? Sin días informativos para ω'], ['• Mirar el diagnóstico de régimen, que no depende de ω'])
    sig = lr_p < ALPHA_TEST
    var_ok = kupiec_p > ALPHA_TEST
    poca = n_inf is not None and n_inf < min_inf
    if not var_ok:
        if h > UMBRAL_H_ALTO:
            return _fase('FASE 3: SATURACIÓN', 'Mecanismos comprometidos', '#dc3545',
                         'Tensión sistémica muy alta y VaR que no cubre el riesgo realizado.',
                         ['⚠ ω significativo pero insuficiente' if sig else '✗ ω no significativo',
                          '✗ VaR mal calibrado (Kupiec)', '✗ Tensión sistémica muy alta'],
                         ['• Protocolo de crisis', '• Complementar el VaR con stress tests',
                          '• Reducir exposición y aumentar liquidez'])
        return _fase('FASE INDETERMINADA', 'VaR mal calibrado sin tensión alta', '#6c757d',
                     'El VaR falla el test de Kupiec aunque la tensión no es alta: probable problema de '
                     'especificación del VaR.', ['✗ VaR mal calibrado', f'? H = {h:.1f} %'],
                     ['• Revisar el supuesto de normalidad del VaR'])
    if sig:
        if h < UMBRAL_H_BAJO:
            return _fase('FASE 1: ESTABILIDAD', 'Homeostasis continua', '#28a745',
                         'La corrección opera de forma continua y el VaR está bien calibrado.',
                         ['✓ ω significativo', '✓ VaR confiable', '✓ Tensión baja'],
                         ['• Diversificación tradicional', '• Monitoreo estándar'])
        return _fase('FASE 2: SHOCK EXÓGENO', 'Homeostasis selectiva', '#ffc107',
                     'Un shock activa el salto de correlación y el sistema lo absorbe.',
                     ['✓ ω significativo', '✓ VaR confiable', '⚠ Tensión moderada'],
                     ['• Revisar coberturas de cola', '• Monitorear violaciones del VaR'])
    if poca or h <= UMBRAL_H_BAJO:
        motivo = (f'solo {n_inf} días informativos, sin potencia para detectar ω' if poca
                  else f'tensión baja (H = {h:.1f} % de los días)')
        return _fase('SIN EVIDENCIA CONCLUYENTE', 'ω no significativo con información insuficiente',
                     '#5a6b7b', f'No se puede afirmar ni descartar el salto: {motivo}.',
                     ['– ω no significativo', f'– {motivo.capitalize()}', '✓ VaR confiable'],
                     ['• No leerlo como "estabilidad"', '• Usar el diagnóstico de régimen'])
    return _fase('FASE 4: TRANSICIÓN', 'Homeostasis dispersa', '#17a2b8',
                 'Hay tensión pero la corrección no opera de forma sistemática.',
                 ['✗ ω no significativo', '✓ VaR confiable', '⚠ Tensión moderada-alta'],
                 ['• Flexibilidad en la asignación', '• Evitar posiciones concentradas'])


# ═══════════════════════════════════════════════════════════════════════════
#  PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def run_tension_model(prices, cfg=None, compute_phase=True, analysis_start=None):
    """
    Corre toda la cadena sobre un DataFrame de precios (columnas = activos). Necesita al
    menos gumbel_window + 250 días hábiles; para la especificación expansiva conviene 10 años.
    analysis_start: fecha desde la que se suma la verosimilitud (lo anterior es historia previa,
    como en el artículo 1). Si es None, se usa todo desde el día gumbel_window.
    """
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    prices = clean_prices(prices)
    R = log_returns(prices)
    T, N = R.shape
    if N < 2:
        raise ValueError("Se necesitan al menos 2 activos con datos concurrentes.")
    if T < cfg['gumbel_window'] + 250:
        raise ValueError(f"Hay {T} días con datos de todos los activos; se necesitan al menos "
                         f"{cfg['gumbel_window'] + 250}. Ampliá el rango o sacá el activo con menos historia.")
    zdf, sigma, gtab, sig_next = garch_filter(R)
    Z = zdf.values
    Q_bar = ensure_pd(np.corrcoef(Z.T))
    X = R.values if cfg['stress_base'] == 'retornos' else Z
    thr = gumbel_thresholds(X, cfg['confidence_gumbel'], cfg['gumbel_window'], cfg['block_size'],
                            expanding=cfg['threshold_window'] == 'expansiva')
    ind = stress_indicators(X, thr)
    prop = ind.mean(axis=1)
    H = (prop >= cfg['kappa'] - 1e-12).astype(int)
    Qs, active = recursive_Qstress(Z, H, Q_bar, cfg['min_obs_qs'], cfg['shrink_c'])
    t_start = max(int(cfg['gumbel_window']), 1)
    if analysis_start is not None:
        t_start = max(int(R.index.searchsorted(pd.Timestamp(analysis_start))), 1)

    lr = likelihood_ratio_test(Z, H, Q_bar, Qs, active, t_start)
    p_h = lr['params_unrestricted']
    p_s = np.r_[lr['params_restricted'][:2], 0.0]
    _, _, Q_h, R_h = dcc_recursion(Z, H, Q_bar, Qs, p_h[0], p_h[1], float(p_h[2]))
    _, _, Q_s, R_s = dcc_recursion(Z, H, Q_bar, Qs, p_s[0], p_s[1], 0.0)
    Qs_n, qs_act = Qstress_next(Z, H, Q_bar, cfg['min_obs_qs'], cfg['shrink_c'])
    R_next_h = forecast_R(Q_h[-1], Z[-1], H[-1], p_h, Q_bar, Qs_n)
    R_next_s = forecast_R(Q_s[-1], Z[-1], 0, p_s, Q_bar, Qs_n)

    conf = cfg['var_confidence']
    port = R.values.mean(axis=1)
    var_h = calculate_var(R_h, sigma, confidence=conf)
    var_s = calculate_var(R_s, sigma, confidence=conf)

    phase = None
    if compute_phase and T - t_start > 400:
        tw = T - TD
        lr_w = likelihood_ratio_test(Z, H, Q_bar, Qs, active, tw)
        pw = lr_w['params_unrestricted']
        _, _, _, R_w = dcc_recursion(Z, H, Q_bar, Qs, pw[0], pw[1], float(pw[2]))
        bt_w = backtest_var(port[tw:], calculate_var(R_w[tw:], sigma[tw:], confidence=conf), conf)
        h_pct = 100 * float(H[tw:].mean())
        phase = clasificar_fase(lr_w['p_value'], bt_w['kupiec_p'], h_pct, lr_w['identificado'],
                                lr_w['n_informativos'])
        phase.update({'lr_p': lr_w['p_value'], 'kupiec_p': bt_w['kupiec_p'], 'h_pct': h_pct,
                      'omega': float(pw[2]), 'n_informativos': lr_w['n_informativos']})

    idx = R.index
    return {
        'cfg': cfg, 'dates': idx, 'tickers': list(R.columns), 'prices': prices.loc[idx], 'returns': R,
        'z': zdf, 'sigma': sigma, 'garch': gtab, 'sigma_next': sig_next,
        'thr': pd.DataFrame(thr, index=idx, columns=R.columns),
        'ind': pd.DataFrame(ind, index=idx, columns=R.columns),
        'prop': pd.Series(prop, index=idx), 'H': pd.Series(H, index=idx),
        'Q_bar': Q_bar, 'Qs': Qs, 'active': active, 'Qs_next': Qs_n, 'qs_active_next': qs_act,
        't_start': t_start, 'lr': lr, 'params_h': p_h, 'params_s': p_s,
        'R_h': R_h, 'R_s': R_s, 'R_next_h': R_next_h, 'R_next_s': R_next_s,
        'var_h': var_h, 'var_s': var_s, 'port_ew': port,
        'bt_h': backtest_var(port[t_start:], var_h[t_start:], conf),
        'bt_s': backtest_var(port[t_start:], var_s[t_start:], conf),
        'phase': phase,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  DIAGNÓSTICO DEL RÉGIMEN ACTUAL
# ═══════════════════════════════════════════════════════════════════════════

def _rms_offdiag(A, iu):
    return float(np.sqrt(np.mean(A[iu] ** 2))) if len(iu[0]) else 0.0


def closeness_series(res):
    """
    Cercanía de la correlación del DCC-H a la estructura de estrés, en [0, 1]:
    c_t = d(R_t, Q̄) / [d(R_t, Q̄) + d(R_t, Q^(S)_t)], con d = raíz del promedio de las
    diferencias al cuadrado entre pares. 0 = estructura de calma, 1 = estructura de estrés.
    NaN mientras Q^(S) no está activa.
    """
    R, Qs, Qb, act = res['R_h'], res['Qs'], res['Q_bar'], res['active']
    N = Qb.shape[0]
    iu = np.triu_indices(N, 1)
    dc = np.sqrt(np.mean((R[:, iu[0], iu[1]] - Qb[iu]) ** 2, axis=1))
    ds = np.sqrt(np.mean((R[:, iu[0], iu[1]] - Qs[:, iu[0], iu[1]]) ** 2, axis=1))
    den = dc + ds
    c = np.where((den > 1e-12) & act, dc / np.where(den > 1e-12, den, 1.0), np.nan)
    return pd.Series(c, index=res['dates'])


def pair_type_means(C, tickers, clases):
    N = len(tickers)
    g = {}
    for i in range(N):
        for j in range(i + 1, N):
            k = '–'.join(sorted([clases.get(tickers[i], 'riesgo'), clases.get(tickers[j], 'riesgo')],
                                key=lambda x: ['riesgo', 'refugio'].index(x)))
            g.setdefault(k, []).append(C[i, j])
    return {k: float(np.mean(v)) for k, v in g.items()}


def regime_snapshot(res, clases=None, s_window=20, post_days=60):
    cfg = res['cfg']
    gap = cfg['episode_gap']
    H = res['H'].values
    dates = res['dates']
    T = len(H)
    t0 = res['t_start']
    tickers = res['tickers']
    clases = clases or {t: default_class(t) for t in tickers}
    S = res['H'].rolling(s_window, min_periods=s_window).mean()
    S_hist = S.iloc[t0:].dropna()
    s_now = float(S.iloc[-1])
    s_pct = float((S_hist <= s_now).mean() * 100) if len(S_hist) else np.nan

    hits = np.flatnonzero(H[t0:] == 1) + t0
    last_h = int(hits[-1]) if len(hits) else None
    days_since = (T - 1 - last_h) if last_h is not None else None
    eps = [(s + t0, e + t0) for s, e in tension_episodes(H[t0:], gap)]
    cur_ep = eps[-1] if eps and (T - 1 - eps[-1][1]) <= gap else None

    clos = closeness_series(res)
    iu = np.triu_indices(len(tickers), 1)
    Qb, Qsn, Rn = res['Q_bar'], res['Qs_next'], res['R_next_h']
    if res['qs_active_next']:
        dc, ds = _rms_offdiag(Rn - Qb, iu), _rms_offdiag(Rn - Qsn, iu)
        clos_now = dc / (dc + ds) if dc + ds > 1e-12 else np.nan
    else:
        clos_now = np.nan
    clos_hist = clos.iloc[t0:].dropna()
    clos_pct = float((clos_hist <= clos_now).mean() * 100) if len(clos_hist) and np.isfinite(clos_now) else np.nan

    if H[-1] == 1 or (days_since is not None and days_since <= 5):
        estado, color = 'TENSIÓN ACTIVA', '#dc3545'
        texto = ("Hay coincidencia de movimientos extremos en varios activos del sistema en los últimos días. "
                 "Según el DCC-H, después de cada día de tensión la correlación salta una fracción ω hacia la "
                 "estructura de estrés.")
    elif cur_ep is not None:
        estado, color = 'EPISODIO EN CURSO', '#fd7e14'
        texto = (f"El último día de tensión fue hace {days_since} días hábiles; con una separación de hasta "
                 f"{gap} días el episodio sigue abierto. Es frecuente que vuelvan días de tensión.")
    elif days_since is not None and days_since <= post_days and np.isfinite(clos_now) and clos_now >= 0.5:
        estado, color = 'POST-TENSIÓN', '#ffc107'
        texto = ("No hay tensión nueva, pero la correlación todavía está más cerca de la estructura de estrés "
                 "que de la de calma: la diversificación aún no volvió.")
    else:
        estado, color = 'CALMA', '#28a745'
        texto = ("Sin tensión sistémica reciente. Ojo: en la tesis (artículo 3) la calma de este indicador "
                 "no anticipó si venía o no un episodio; es un diagnóstico del presente, no un pronóstico.")

    a, b, om = [float(x) for x in res['params_h'][:3]]
    hl = lambda p: float(np.log(0.5) / np.log(p)) if 0 < p < 1 else np.nan
    ind_last = res['ind'].iloc[-1]
    return {
        'estado': estado, 'color': color, 'texto': texto, 'fecha': dates[-1],
        'H_hoy': int(H[-1]), 'prop_hoy': float(res['prop'].iloc[-1]),
        'activos_en_tension_hoy': [t for t in tickers if ind_last[t] == 1],
        'S_hoy': s_now, 'S_percentil': s_pct, 'S': S,
        'dias_desde_tension': days_since, 'ultima_tension': dates[last_h] if last_h is not None else None,
        'episodio_actual': (dates[cur_ep[0]], dates[cur_ep[1]]) if cur_ep else None,
        'episodios': eps, 'cercania': clos_now, 'cercania_percentil': clos_pct, 'cercania_serie': clos,
        'corr_media': {'Calma (Q̄)': float(np.mean(Qb[iu])), 'Mañana según DCC-H': float(np.mean(Rn[iu])),
                       'Mañana según DCC': float(np.mean(res['R_next_s'][iu])),
                       'Estrés (Q^(S))': float(np.mean(Qsn[iu]))},
        'corr_por_tipo': {'Calma (Q̄)': pair_type_means(Qb, tickers, clases),
                          'Mañana según DCC-H': pair_type_means(Rn, tickers, clases),
                          'Estrés (Q^(S))': pair_type_means(Qsn, tickers, clases)},
        # E[Q_{t+k} − Q̄] = (a+b)^k·(Q_t − Q̄): la vida media del desvío de correlación usa a + b
        'a': a, 'b': b, 'omega': om,
        'vida_media_calma': hl(a + b), 'persistencia_en_tension': (1 - om) * b,
        'pct_dias_tension': float(100 * H[t0:].mean()),
    }


def episodes_table(res, snap, gap=None, window=20):
    """Episodios de tensión con su duración y el cambio de la correlación media de z (sin modelo)."""
    Z = res['z'].values
    R = res['returns'].values
    dates = res['dates']
    iu = np.triu_indices(Z.shape[1], 1)
    rows = []
    for s, e in snap['episodios']:
        pre = np.corrcoef(Z[max(0, s - window):s].T)[iu].mean() if s - window >= 0 else np.nan
        post = np.corrcoef(Z[s + 1:s + 1 + window].T)[iu].mean() if s + 1 + window <= len(Z) else np.nan
        ew = R[s:e + 1].mean(axis=1)
        rows.append({'Inicio': dates[s].date(), 'Fin': dates[e].date(), 'Días hábiles': int(e - s + 1),
                     'Días con H = 1': int(res['H'].values[s:e + 1].sum()),
                     'Máx. activos en tensión': float(res['prop'].values[s:e + 1].max()),
                     'Retorno EW del sistema': float(np.expm1(ew.sum())),
                     f'Corr. media {window}d antes': pre, f'Corr. media {window}d después': post})
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
#  RIESGO DE LA CARTERA EN CALMA, HOY Y EN TENSIÓN
# ═══════════════════════════════════════════════════════════════════════════

def model_covariances(res, assets):
    """
    Modo "tensión propia de la cartera": los activos de la cartera son los del modelo.
    Covarianzas diarias con correlación de calma, pronóstico de mañana (DCC y DCC-H) y de estrés;
    la volatilidad de calma y de estrés es el desvío en los días sin y con tensión (H_t o H_{t−1}).
    """
    tk = res['tickers']
    ix = [tk.index(a) for a in assets]
    R = res['returns'].values[:, ix]
    H = res['H'].values
    t0 = res['t_start']
    hprev = np.r_[0, H[:-1]]
    sel = np.arange(len(H)) >= t0
    stress = sel & ((H == 1) | (hprev == 1))
    calm = sel & ~stress
    sd_c = R[calm].std(axis=0, ddof=1)
    sd_s = R[stress].std(axis=0, ddof=1) if stress.sum() > 10 else sd_c
    sn = res['sigma_next'][ix]
    sub = np.ix_(ix, ix)
    return {
        'Calma': np.outer(sd_c, sd_c) * res['Q_bar'][sub],
        'Hoy (DCC estándar)': np.outer(sn, sn) * res['R_next_s'][sub],
        'Hoy (DCC-H)': np.outer(sn, sn) * res['R_next_h'][sub],
        'Estrés (correlación Q^(S), vol de hoy)': np.outer(sn, sn) * res['Qs_next'][sub],
        'Estrés (correlación y vol de tensión)': np.outer(sd_s, sd_s) * res['Qs_next'][sub],
    }, int(stress.sum())


def conditional_covariances(rets, H, shrink_c=20.0, ewma_lambda=0.94):
    """
    Modo "termómetro global": la cartera puede tener cualquier activo (BYMA, CEDEARs, bonos).
    Covarianza muestral de sus retornos en los días de tensión del SISTEMA (H_t = 1 o H_{t−1} = 1),
    contraída hacia la de toda la muestra con peso c/(n + c) como Q^(S); la de calma, en el resto;
    la de hoy, EWMA (RiskMetrics, λ = 0,94).
    """
    Ha = H.reindex(rets.index).ffill().fillna(0).astype(int)
    stress = ((Ha == 1) | (Ha.shift(1).fillna(0) == 1)).values
    X = rets.values
    full = np.cov(X.T, ddof=1)
    n_s = int(stress.sum())
    calm = np.cov(X[~stress].T, ddof=1) if (~stress).sum() > 30 else full
    if n_s >= 10:
        Ss = np.cov(X[stress].T, ddof=1)
        dl = shrink_c / (n_s + shrink_c)
        st_cov = (1 - dl) * Ss + dl * full
    else:
        st_cov = full
    S = np.cov(X[:min(60, len(X))].T, ddof=1)
    for x in X[min(60, len(X)):]:
        S = ewma_lambda * S + (1 - ewma_lambda) * np.outer(x, x)
    sd_now, sd_st = np.sqrt(np.diag(S)), np.sqrt(np.diag(st_cov))
    C_st = st_cov / np.outer(sd_st, sd_st)
    return {
        'Calma': calm,
        'Hoy (EWMA)': S,
        'Estrés (correlación de tensión, vol de hoy)': np.outer(sd_now, sd_now) * C_st,
        'Estrés (correlación y vol de tensión)': st_cov,
    }, n_s


def risk_contrib(w, C):
    pv = float(w @ C @ w)
    return w * (C @ w) / pv if pv > 0 else np.zeros_like(w)


def ewma_standardize(x, lam=0.94, init=60):
    """x_t / σ_t con σ²_t = λσ²_{t−1} + (1−λ)x²_{t−1} (RiskMetrics, solo información pasada)."""
    X = np.asarray(x, dtype=float)
    one = X.ndim == 1
    X = X[:, None] if one else X
    T = len(X)
    s2 = np.empty_like(X)
    s2[0] = np.nanvar(X[:min(init, T)], axis=0) + 1e-20
    for t in range(1, T):
        s2[t] = lam * s2[t - 1] + (1 - lam) * X[t - 1] ** 2
    Z = X / np.sqrt(np.clip(s2, 1e-20, None))
    return Z[:, 0] if one else Z


VAR_METHODS = {'fhs': 'Histórica filtrada', 't': 't de Student', 'normal': 'Normal'}


def var_quantiles(port, confidence=0.99, method='fhs'):
    """
    Cuantil q y déficit esperado e (en unidades de σ) para VaR = q·σ y ES = e·σ.
    · 'fhs': simulación histórica filtrada (Barone-Adesi et al., 1999); cuantil empírico de los
      rendimientos de la cartera divididos por su volatilidad EWMA. Necesita ≥ 500 días.
    · 't': t de Student estandarizada con ν por momentos de la curtosis de esos residuos.
    · 'normal': la del artículo 1, que al 99 % tuvo 42 violaciones contra 20 esperadas.
    Devuelve (q, e, etiqueta).
    """
    a = 1 - confidence
    p = np.asarray(port, dtype=float)
    p = p[np.isfinite(p)]
    zn = norm.ppf(confidence)
    if method == 'normal' or len(p) < 250:
        return zn, norm.pdf(zn) / a, VAR_METHODS['normal']
    z = ewma_standardize(p)[60:]
    z = z[np.isfinite(z)]
    z = z / z.std()
    if method == 'fhs' and len(z) >= 500:
        q = -np.quantile(z, a)
        tail = z[z <= -q]
        return float(q), float(-tail.mean()) if len(tail) else float(q), VAR_METHODS['fhs']
    from scipy.stats import t as student_t
    k = float(pd.Series(z).kurt())
    nu = float(np.clip(4 + 6 / k, 3.0, 30.0)) if k > 0.2 else 30.0
    sc = np.sqrt((nu - 2) / nu)
    x = student_t.ppf(confidence, nu)
    es = student_t.pdf(x, nu) / a * (nu + x ** 2) / (nu - 1)
    return float(x * sc), float(es * sc), f"t de Student (ν = {nu:.1f})"


def portfolio_risk_table(w, covs, confidence=0.99, capital=None, quantiles=None):
    """quantiles = (q, e, etiqueta) de var_quantiles; si es None, normal."""
    w = np.asarray(w, dtype=float)
    if quantiles is None:
        zn = norm.ppf(confidence)
        quantiles = (zn, norm.pdf(zn) / (1 - confidence), VAR_METHODS['normal'])
    q, e, _ = quantiles
    rows = []
    for name, C in covs.items():
        sd = np.sqrt(np.clip(np.diag(C), 0, None))
        sp = float(np.sqrt(max(w @ C @ w, 0)))
        rc = risk_contrib(w, C)
        row = {'Escenario': name, 'Vol. anual': sp * np.sqrt(TD), 'VaR 1 día': q * sp, 'ES 1 día': e * sp,
               'Ratio de diversificación': float(w @ sd) / sp if sp > 0 else np.nan,
               'N efectivo de riesgo': 1 / float(np.sum(rc ** 2)) if np.sum(rc ** 2) > 0 else np.nan}
        if capital:
            row['VaR 1 día ($)'] = q * sp * capital
            row['ES 1 día ($)'] = e * sp * capital
        rows.append(row)
    return pd.DataFrame(rows).set_index('Escenario')


def episode_corr_change(Z, H, gap=20, window=20, B=999, seed=20261111):
    """
    Contraste sin modelo del artículo 2 (entrada 8c): para cada inicio de episodio, correlación de
    los rendimientos estandarizados en los `window` días posteriores menos la de los `window`
    anteriores; promedio entre episodios e intervalo de 95 % remuestreando episodios.
    Z: DataFrame estandarizado; H: Series del indicador (se alinea con ffill).
    """
    Ha = H.reindex(Z.index).ffill().fillna(0).astype(int).values
    X = Z.values
    T = len(X)
    D = []
    for s, _ in tension_episodes(Ha, gap):
        if s - window < 0 or s + 1 + window > T:
            continue
        with np.errstate(invalid='ignore', divide='ignore'):
            D.append(np.corrcoef(X[s + 1:s + 1 + window].T) - np.corrcoef(X[s - window:s].T))
    if len(D) < 3:
        return None
    D = np.array(D)
    rng = np.random.default_rng(seed)
    bs = np.array([np.nanmean(D[rng.integers(0, len(D), len(D))], axis=0) for _ in range(B)])
    return {'media': np.nanmean(D, axis=0), 'inf': np.nanpercentile(bs, 2.5, axis=0),
            'sup': np.nanpercentile(bs, 97.5, axis=0), 'n': len(D), 'activos': list(Z.columns)}


def hedge_table(C_calm, C_stress, assets, clases, ep=None):
    """
    Pares riesgo–refugio. La correlación en calma y en tensión es descriptiva; el diagnóstico solo
    afirma un cambio si el intervalo del contraste por episodios excluye el cero (en el artículo 2
    ningún par riesgo–refugio tuvo signo definido con 21 episodios).
    """
    rows = []
    cc, cs = _to_corr(C_calm), _to_corr(C_stress)
    for i, a in enumerate(assets):
        for j, b in enumerate(assets):
            if clases.get(a) == 'riesgo' and clases.get(b) == 'refugio':
                r = {'Activo de riesgo': a, 'Refugio': b, 'Corr. en calma': cc[i, j],
                     'Corr. en tensión': cs[i, j], 'Diferencia (descriptiva)': cs[i, j] - cc[i, j]}
                if ep is not None and a in ep['activos'] and b in ep['activos']:
                    ia, ib = ep['activos'].index(a), ep['activos'].index(b)
                    m, lo, hi = ep['media'][ia, ib], ep['inf'][ia, ib], ep['sup'][ia, ib]
                    r.update({'Cambio por episodios': m, 'IC 95 % inf.': lo, 'IC 95 % sup.': hi,
                              'Diagnóstico': ('❌ deja de cubrir (signo definido)' if lo > 0 else
                                              '✅ cubre más (signo definido)' if hi < 0 else
                                              '≈ sin evidencia de cambio')})
                else:
                    r['Diagnóstico'] = '≈ sin contraste (pocos episodios)'
                rows.append(r)
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
#  VIX: EL COMPONENTE QUE SÍ ANTICIPA (artículo 3)
# ═══════════════════════════════════════════════════════════════════════════

def drawdown_events(price, look=250, thr=0.10, sep=60, cap=250):
    """Artículo 3, entrada 4: caída de 10 % desde el máximo de 250 días; dura hasta recuperarlo."""
    p = np.asarray(price, dtype=float)
    n, ev, t = len(p), [], look
    while t < n:
        mx = np.nanmax(p[t - look:t])
        if np.isfinite(p[t]) and p[t] <= (1 - thr) * mx:
            s, e = t, t
            while e + 1 < n and e - s < cap and not (p[e + 1] >= mx):
                e += 1
            ev.append((s, e))
            t = max(e + 1, s + sep)
        else:
            t += 1
    return ev


def event_labels(n, events, h, rec=20):
    """Artículo 3, entrada 5: Y = 1 si un evento empieza en (t, t+h]; NaN dentro del evento y en la recuperación."""
    Y = np.zeros(n)
    excl = np.zeros(n, dtype=bool)
    for s, e in events:
        Y[max(0, s - h):s] = 1.0
        excl[s:min(n, e + rec + 1)] = True
    Y[excl] = np.nan
    if h > 0:
        Y[max(0, n - h):] = np.nan
    return Y


def auc_score(y, s):
    from scipy.stats import rankdata
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    m = np.isfinite(y) & np.isfinite(s)
    y, s = y[m], s[m]
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


VIX_TRAMOS = [(0.0, 0.50), (0.50, 0.75), (0.75, 0.90), (0.90, 0.95), (0.95, 1.0001)]


def vix_gauge(vix, spx, h=20, min_hist=250):
    """
    Percentil del VIX con su historia hasta el día anterior y frecuencia histórica de que empiece una
    caída de 10 % del S&P 500 en los h días siguientes, por tramo de percentil. Es una tabla de
    frecuencias dentro de la muestra (descriptiva), no un modelo calibrado.
    """
    df = pd.concat([vix.rename('vix'), spx.rename('spx')], axis=1).dropna()
    v = df['vix']
    hist = v.shift(1)
    pct = pd.Series([np.nan] * len(v), index=v.index)
    vals = v.values
    hv = hist.values
    srt = []
    import bisect
    for i in range(1, len(v)):
        bisect.insort(srt, hv[i])
        if len(srt) >= min_hist:
            pct.iloc[i] = bisect.bisect_right(srt, vals[i]) / len(srt)
    ev = drawdown_events(df['spx'].values)
    Y = event_labels(len(df), ev, h)
    rows = []
    for lo, hi in VIX_TRAMOS:
        m = (pct.values >= lo) & (pct.values < hi) & np.isfinite(Y)
        rows.append({'Tramo del percentil del VIX': f"{lo:.0%}–{min(hi, 1):.0%}", 'Días': int(m.sum()),
                     f'Días con una caída en {h} días': int(np.nansum(Y[m])),
                     'Frecuencia': float(np.nanmean(Y[m])) if m.sum() >= 30 else np.nan})
    tab = pd.DataFrame(rows)
    p_now = float(pct.iloc[-1])
    k = next(i for i, (lo, hi) in enumerate(VIX_TRAMOS) if lo <= p_now < hi) if np.isfinite(p_now) else None
    in_event = bool(ev and ev[-1][1] >= len(df) - 1)
    return {'fecha': v.index[-1], 'vix': float(v.iloc[-1]), 'percentil': p_now, 'tabla': tab,
            'tramo_actual': k, 'frecuencia_actual': float(tab['Frecuencia'].iloc[k]) if k is not None else np.nan,
            'frecuencia_base': float(np.nanmean(Y)), 'auc': auc_score(Y, pct.values), 'h': h,
            'n_eventos': len(ev), 'caida_en_curso': in_event, 'serie': pd.DataFrame({'VIX': v, 'Percentil': pct}),
            'eventos': [(df.index[s], df.index[e]) for s, e in ev]}


# ═══════════════════════════════════════════════════════════════════════════
#  RECOMENDACIONES (reglas explícitas)
# ═══════════════════════════════════════════════════════════════════════════

def recommendations(snap, risk_tab, rc_calm, rc_stress, weights, assets, hedges=None):
    """
    Devuelve [(nivel, título, texto)], nivel ∈ {'alta', 'media', 'info'}. Las reglas son fijas y
    visibles para que el cliente sepa por qué se recomienda cada cosa.
    """
    out = []
    est = snap['estado']
    w = np.asarray(weights, dtype=float)
    names = list(risk_tab.index)
    calm_name = names[0]
    stress_name = [n for n in names if n.startswith('Estrés (correlación y vol')][0]
    corr_name = [n for n in names if n.startswith('Estrés (correlación') and 'de hoy' in n][0]
    v_calm, v_st = risk_tab.loc[calm_name, 'Vol. anual'], risk_tab.loc[stress_name, 'Vol. anual']
    v_corr = risk_tab.loc[corr_name, 'Vol. anual']
    hoy = [n for n in names if n.startswith('Hoy')]
    v_hoy = risk_tab.loc[hoy[-1], 'Vol. anual']
    k = v_st / v_calm if v_calm > 0 else np.nan
    dr_c, dr_s = risk_tab.loc[calm_name, 'Ratio de diversificación'], risk_tab.loc[stress_name, 'Ratio de diversificación']

    if est in ('TENSIÓN ACTIVA', 'EPISODIO EN CURSO'):
        out.append(('alta', 'Medir el riesgo con la correlación de estrés',
                    f"Con la estructura de estrés la volatilidad de la cartera sería {v_st:.1%} anual, contra "
                    f"{v_calm:.1%} en calma. Un VaR con correlaciones de calma subestima la pérdida posible "
                    "mientras dure el episodio."))
        k_hoy = v_hoy / v_calm if v_calm > 0 else np.nan
        if np.isfinite(k_hoy) and k_hoy > 1.2:
            out.append(('alta', 'Ajustar el tamaño de la exposición',
                        f"Para volver al riesgo de calma ({v_calm:.1%}), la exposición a riesgo debería bajar a "
                        f"≈{1 / k_hoy:.0%} de la actual con el riesgo estimado para mañana ({v_hoy:.1%}), y a "
                        f"≈{1 / k:.0%} si el episodio se profundiza hasta la estructura de estrés. Regla de "
                        "volatilidad objetivo: exposición = vol. de calma / vol. del escenario."))
    elif est == 'POST-TENSIÓN':
        out.append(('media', 'No rebalancear con correlaciones de calma',
                    f"La correlación sigue cerca de la de estrés (cercanía {snap['cercania']:.0%}). Con a + b = "
                    f"{snap['a'] + snap['b']:.3f}, la mitad del desvío se disipa en ≈{snap['vida_media_calma']:.0f} "
                    "días hábiles si no hay tensión nueva. Conviene esperar o dimensionar con la covarianza de estrés."))
    else:
        out.append(('info', 'Preparación, no predicción',
                    f"Hoy el riesgo estimado es {v_hoy:.1%} anual. Si mañana hubiera un episodio, con la estructura "
                    f"de estrés pasaría a {v_st:.1%}. Decidí ahora si podés tolerarlo, porque el indicador no avisa "
                    "con anticipación."))

    if np.isfinite(dr_c) and np.isfinite(dr_s) and dr_c > 1:
        perdida = (dr_c - dr_s) / (dr_c - 1) if dr_c > 1 else np.nan
        if perdida > 0.3:
            out.append(('media' if est == 'CALMA' else 'alta', 'La diversificación se pierde en tensión',
                        f"El ratio de diversificación baja de {dr_c:.2f} a {dr_s:.2f}: se pierde ≈{perdida:.0%} del "
                        "beneficio de diversificar justo cuando más se lo necesita."))
    if v_corr > 1.1 * v_hoy:
        out.append(('media', 'El riesgo extra viene de las correlaciones',
                    f"Solo con cambiar la correlación a la de estrés (misma volatilidad de hoy) la volatilidad sube "
                    f"de {v_hoy:.1%} a {v_corr:.1%}. Es el canal que mide la tesis y que un VaR con correlación fija no ve."))
    for i, a in enumerate(assets):
        if w[i] > 0.02 and rc_stress[i] > 1.5 * w[i] and rc_stress[i] > 0.15:
            out.append(('media', f'{a} concentra el riesgo en tensión',
                        f"Pesa {w[i]:.0%} pero aporta {rc_stress[i]:.0%} del riesgo con la estructura de estrés "
                        f"(en calma, {rc_calm[i]:.0%})."))
    if hedges is not None and len(hedges):
        bad = hedges[hedges['Diagnóstico'].str.startswith('❌')]
        for _, r in bad.iterrows():
            out.append(('media', f"{r['Refugio']} deja de cubrir a {r['Activo de riesgo']}",
                        f"Alrededor de los episodios su correlación sube {r['Cambio por episodios']:+.2f} (IC 95 % "
                        f"{r['IC 95 % inf.']:+.2f} a {r['IC 95 % sup.']:+.2f}); en promedio pasa de "
                        f"{r['Corr. en calma']:+.2f} en calma a {r['Corr. en tensión']:+.2f} en tensión."))
        good = hedges[hedges['Diagnóstico'].str.startswith('✅')]
        if len(good):
            pares = ", ".join(f"{r['Refugio']} frente a {r['Activo de riesgo']}" for _, r in good.head(4).iterrows())
            out.append(('info', 'Coberturas que funcionan', f"Se vuelven más negativas en tensión: {pares}."))
        if not len(bad) and not len(good):
            sube = int((hedges['Diferencia (descriptiva)'] > 0.15).sum())
            out.append(('info', 'Coberturas sin cambio demostrable',
                        "Ningún par riesgo–refugio cambia su correlación con signo definido alrededor de los episodios "
                        "(lo mismo que en el artículo 2)" + (f"; {sube} pares suben más de 0,15 en la comparación "
                                                             "descriptiva, a vigilar." if sube else ".")))
    return out


# ═══════════════════════════════════════════════════════════════════════════
#  BACKTEST DE UNA REGLA DE EXPOSICIÓN Y PESOS ROBUSTOS
# ═══════════════════════════════════════════════════════════════════════════

def _perf(r):
    r = pd.Series(r).dropna()
    if len(r) < 2:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / TD
    vol = r.std() * np.sqrt(TD)
    dd = eq / eq.cummax() - 1
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if eq.iloc[-1] > 0 else np.nan
    return {'CAGR': cagr, 'Volatilidad': vol, 'Sharpe (rf=0)': r.mean() * TD / vol if vol > 0 else np.nan,
            'Max Drawdown': dd.min(), 'Calmar': cagr / abs(dd.min()) if dd.min() < 0 else np.nan,
            'Peor día': r.min()}


def overlay_backtest(rets, weights, H, cut=0.5, hold=10, cost_bps=10.0, rf_annual=0.0):
    """
    Regla: si hubo un día de tensión en los últimos `hold` días (información hasta t−1), la exposición
    al portafolio baja a (1 − cut) y el resto queda en liquidez con rf. Pesos constantes (rebalanceo diario).
    """
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    p = pd.Series(rets.values @ w, index=rets.index)
    Ha = H.reindex(rets.index).ffill().fillna(0)
    sig = Ha.shift(1).rolling(hold, min_periods=1).max().fillna(0)
    expo = 1 - cut * sig
    cost = cost_bps / 1e4 * expo.diff().abs().fillna(0)
    strat = expo * p + (1 - expo) * rf_annual / TD - cost
    after = sig == 1
    desc = pd.DataFrame({
        'Días': [int(after.sum()), int((~after).sum())],
        'Retorno medio diario': [p[after].mean(), p[~after].mean()],
        'Vol. anual': [p[after].std() * np.sqrt(TD), p[~after].std() * np.sqrt(TD)],
        'Peor día': [p[after].min(), p[~after].min()],
    }, index=[f'Hasta {hold} días después de una tensión', 'Resto de los días'])
    tab = pd.DataFrame({'Cartera (sin regla)': _perf(p), f'Con regla (−{cut:.0%})': _perf(strat)})
    tab.loc['% del tiempo con exposición reducida'] = [0.0, float(after.mean())]
    tab.loc['Cambios de exposición por año'] = [0.0, float(expo.diff().abs().gt(0).sum() / (len(p) / TD))]
    return {'serie': pd.DataFrame({'Cartera': p, 'Con regla': strat, 'Exposición': expo}),
            'tabla': tab, 'condicional': desc}


def stress_robust_weights(mu, cov_calm, cov_stress, p_stress=0.3, objective='min_vol',
                          max_w=1.0, rf=0.04, risk_aversion=4.0):
    """
    Pesos con la covarianza mezcla Σ = (1 − p)·Σ_calma + p·Σ_estrés (anualizadas). p es la
    probabilidad que el inversor le asigna a estar en tensión durante el horizonte; por defecto,
    cerca de la proporción histórica de días dentro de episodios.
    objective: 'min_vol' | 'max_sharpe' | 'utilidad' (μ'w − ½·λ·w'Σw).
    """
    mu = np.asarray(mu, dtype=float)
    C = (1 - p_stress) * np.asarray(cov_calm) + p_stress * np.asarray(cov_stress)
    n = len(mu)
    max_w = max(float(max_w), 1 / n + 1e-6)
    x0 = np.full(n, 1 / n)
    vol = lambda w: np.sqrt(max(w @ C @ w, 1e-16))
    if objective == 'max_sharpe' and (mu > rf).any():
        f = lambda w: -((w @ mu - rf) / vol(w))
    elif objective == 'utilidad':
        f = lambda w: -(w @ mu - 0.5 * risk_aversion * (w @ C @ w))
    else:
        f = vol
    r = minimize(f, x0, method='SLSQP', bounds=[(0, max_w)] * n,
                 constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}], options={'maxiter': 500})
    w = np.clip(r.x if np.isfinite(r.x).all() else x0, 0, None)
    return w / w.sum(), C


# ═══════════════════════════════════════════════════════════════════════════
#  CONTEXTO PARA LA IA
# ═══════════════════════════════════════════════════════════════════════════

def ai_context(snap, risk_tab=None, recs=None, sistema=None, vix=None):
    L = []
    if vix is not None:
        L += ["ANTICIPACIÓN (VIX, el componente que sí anticipó en el artículo 3):",
              f"- VIX {vix['vix']:.1f}, percentil {vix['percentil']:.0%} de su historia; frecuencia histórica de que "
              f"empiece una caída de 10 % del S&P 500 en {vix['h']} días con el VIX en este tramo: "
              f"{vix['frecuencia_actual']:.1%} (base {vix['frecuencia_base']:.1%})", ""]
    L += ["DIAGNÓSTICO DE TENSIÓN (modelo DCC-H de la tesis del asesor):",
         f"- Sistema medido: {', '.join(sistema) if sistema else 'cartera'}",
         f"- Fecha: {pd.Timestamp(snap['fecha']):%Y-%m-%d} · Estado: {snap['estado']}",
         f"- Activos en tensión hoy: {', '.join(snap['activos_en_tension_hoy']) or 'ninguno'} "
         f"({snap['prop_hoy']:.0%} del sistema)",
         f"- Frecuencia de tensión en 20 días: {snap['S_hoy']:.0%} (percentil {snap['S_percentil']:.0f} de la historia)",
         f"- Días hábiles desde la última tensión: {snap['dias_desde_tension']}",
         f"- Cercanía de la correlación a la estructura de estrés: "
         + (f"{snap['cercania']:.0%}" if np.isfinite(snap['cercania']) else "no disponible"),
         f"- Correlación media: " + ", ".join(f"{k} {v:+.2f}" for k, v in snap['corr_media'].items()),
         f"- Salto ω = {snap['omega']:.3f}; vida media del desvío de correlación sin tensión nueva ≈ "
         f"{snap['vida_media_calma']:.0f} días hábiles",
         "- Limitación: el indicador NO sirvió como alerta temprana de episodios (artículo 3); describe el presente."]
    if risk_tab is not None:
        L.append("RIESGO DE LA CARTERA POR ESCENARIO (vol. anual / VaR 1 día / ES 1 día):")
        for n, r in risk_tab.iterrows():
            L.append(f"- {n}: {r['Vol. anual']:.1%} / {r['VaR 1 día']:.2%} / {r.get('ES 1 día', np.nan):.2%} · "
                     f"ratio de diversificación "
                     f"{r['Ratio de diversificación']:.2f}")
    if recs:
        L.append("RECOMENDACIONES DEL MOTOR DE REGLAS:")
        L += [f"- [{n}] {t}: {x}" for n, t, x in recs]
    return "\n".join(L)
