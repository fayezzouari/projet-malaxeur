"""Malaxeur d'huile d'olive : modèle, régulateur flou, PI de référence, capteur logiciel.

Unités : temps en secondes dans le simulateur, températures en °C,
ouverture de vanne u en %, couple en N.m, rendement en %.
"""
from dataclasses import dataclass, field

import numpy as np

DT = 1.0          # pas de simulation (s)
TS = 5.0          # période d'échantillonnage du régulateur (s)
CONSIGNE = 27.0   # °C, limite "extraction à froid"
SEUIL_ALARME = 28.0


# ----------------------------------------------------------------------------
# Procédé : premier ordre avec retard, vanne -> température de pâte
# ----------------------------------------------------------------------------
@dataclass
class Lot:
    """Paramètres d'un lot d'olives (ils changent d'un lot à l'autre)."""
    K: float = 0.3            # gain statique (°C / %)
    tau: float = 8 * 60.0     # constante de temps (s)
    L: float = 60.0           # retard pur (s)
    T0: float = 18.0          # température initiale de la pâte (°C)
    eta_max: float = 18.0     # rendement maximal atteignable (%), cohérent avec C0 = 100
    C0: float = 100.0         # couple initial (N.m)


class Malaxeur:
    def __init__(self, lot: Lot, rng=None):
        self.lot = lot
        self.rng = rng or np.random.default_rng(0)
        self.Tp = lot.T0
        self.T_base = lot.T0                      # équilibre sans chauffage
        self.buffer = [0.0] * max(1, int(round(lot.L / DT)))
        self.eta = 0.0
        self.u_filtre = 0.0                       # image de la température d'eau

    def pas(self, u):
        """Avance d'un pas DT avec la commande u (%)."""
        lot = self.lot
        self.buffer.append(u)
        u_ret = self.buffer.pop(0)
        self.Tp += DT * (-(self.Tp - self.T_base) + lot.K * u_ret) / lot.tau
        # coalescence de l'huile : cinétique du premier ordre accélérée par la température
        k = (1 / (12 * 60.0)) * np.exp(0.08 * (self.Tp - CONSIGNE))
        self.eta += DT * k * (lot.eta_max - self.eta)
        self.u_filtre += DT * (u - self.u_filtre) / 45.0

    def mesure_temperature(self):
        return self.Tp + self.rng.normal(0, 0.05)

    def couple(self):
        """La pâte se fluidifie quand l'huile se libère et quand elle chauffe."""
        lot = self.lot
        c = lot.C0 * (1 - 0.35 * self.eta / lot.eta_max) * (1 - 0.015 * (self.Tp - CONSIGNE))
        return c + self.rng.normal(0, 0.5)

    def temperature_eau(self):
        return self.T_base + (55.0 - self.T_base) * self.u_filtre / 100.0


# ----------------------------------------------------------------------------
# Régulateur flou de Mamdani (2 entrées, 1 sortie, 9 règles)
# ----------------------------------------------------------------------------
def appartenances(x, a_neg, a_pos):
    """Degrés (N, Z, P) : trapèze, triangle, trapèze, points de cassure -a_neg, 0, +a_pos."""
    n = float(np.clip(-x / a_neg, 0, 1))
    p = float(np.clip(x / a_pos, 0, 1))
    return n, 1.0 - n - p, p


# Table des règles : REGLES[e][de] -> sortie, indices 0=N, 1=Z, 2=P ; sorties 0=F, 1=M, 2=O
REGLES = [[0, 0, 1],
          [0, 1, 2],
          [1, 2, 2]]
_UNIVERS = np.linspace(-2, 2, 401)
_SORTIES = [np.clip(1 - np.abs(_UNIVERS - c), 0, 1) for c in (-1.0, 0.0, 1.0)]  # F, M, O


def inference(e, de, a_e, a_de):
    """Inférence max-min et défuzzification par centre de gravité. Retour dans [-1, 1].

    a_e et a_de sont des couples (cassure négative, cassure positive).
    """
    mu_e = appartenances(e, *a_e)
    mu_de = appartenances(de, *a_de)
    force = [0.0, 0.0, 0.0]
    for i in range(3):
        for j in range(3):
            w = min(mu_e[i], mu_de[j])
            s = REGLES[i][j]
            force[s] = max(force[s], w)
    agregat = np.maximum.reduce([np.minimum(f, mf) for f, mf in zip(force, _SORTIES)])
    total = agregat.sum()
    sortie = float((agregat * _UNIVERS).sum() / total) if total > 0 else 0.0
    return sortie, force, mu_e, mu_de


@dataclass
class RegulateurFlou:
    # Valeurs retenues après réglage en simulation sur 24 lots (voir README)
    a_e: tuple = (6.0, 6.0)     # °C, cassures (pâte trop chaude, pâte trop froide)
    a_de: tuple = (1.5, 2.2)    # °C/min, cassures (pâte qui chauffe, pâte qui refroidit)
    g_u: float = 16.0      # vitesse maximale de la vanne (% / min)
    filtre: float = 15.0   # constante du filtre de dérivée (s)
    u: float = 0.0
    e_prec: float = None
    de: float = 0.0
    detail: dict = field(default_factory=dict)

    def calcul(self, consigne, mesure):
        e = consigne - mesure
        if self.e_prec is None:
            self.e_prec = e
        brut = (e - self.e_prec) / TS * 60.0            # °C/min
        alpha = TS / (self.filtre + TS)
        self.de += alpha * (brut - self.de)
        self.e_prec = e
        sortie, force, mu_e, mu_de = inference(e, self.de, self.a_e, self.a_de)
        self.u = float(np.clip(self.u + self.g_u * sortie * TS / 60.0, 0, 100))
        self.detail = dict(e=e, de=self.de, du=sortie, force=force, mu_e=mu_e, mu_de=mu_de)
        return self.u


# ----------------------------------------------------------------------------
# Régulateur PI de référence, réglage SIMC sur le modèle nominal
# ----------------------------------------------------------------------------
@dataclass
class RegulateurPI:
    Kc: float = (8 * 60.0) / (0.3 * (60.0 + 60.0))   # tau / (K (tau_c + L)), tau_c = L
    Ti: float = 8 * 60.0                             # min(tau, 4 (tau_c + L))
    integrale: float = 0.0
    u: float = 0.0

    def calcul(self, consigne, mesure):
        e = consigne - mesure
        u = self.Kc * (e + self.integrale / self.Ti)
        self.u = float(np.clip(u, 0, 100))
        if u == self.u:                               # anti-emballement
            self.integrale += e * TS
        return self.u


# ----------------------------------------------------------------------------
# Scénario et simulation
# ----------------------------------------------------------------------------
@dataclass
class Scenario:
    duree: float = 45 * 60.0
    t_ajout: float = 18 * 60.0      # ajout de pâte froide
    dT_ajout: float = -2.5          # °C
    t_ambiance: float = 30 * 60.0   # refroidissement de l'ambiance
    dT_ambiance: float = -3.0       # °C


def simuler(regulateur, lot=None, scenario=None, graine=0):
    lot = lot or Lot()
    sc = scenario or Scenario()
    proc = Malaxeur(lot, np.random.default_rng(graine))
    n = int(sc.duree / DT)
    cles = ("t", "Tp", "mes", "u", "eta", "couple", "eau", "e", "de", "du")
    log = {k: np.zeros(n) for k in cles}
    log["force"] = np.zeros((n, 3))
    u = 0.0
    detail = {}
    for k in range(n):
        t = k * DT
        if abs(t - sc.t_ajout) < DT / 2:
            proc.Tp += sc.dT_ajout
        if abs(t - sc.t_ambiance) < DT / 2:
            proc.T_base += sc.dT_ambiance
        mes = proc.mesure_temperature()
        if k % int(TS / DT) == 0:
            u = regulateur.calcul(CONSIGNE, mes)
            detail = getattr(regulateur, "detail", {})
        proc.pas(u)
        log["t"][k], log["Tp"][k], log["mes"][k], log["u"][k] = t, proc.Tp, mes, u
        log["eta"][k], log["couple"][k], log["eau"][k] = proc.eta, proc.couple(), proc.temperature_eau()
        if detail:
            log["e"][k], log["de"][k], log["du"][k] = detail["e"], detail["de"], detail["du"]
            log["force"][k] = detail["force"]
    return log


def _retour_dans_bande(t, T, debut, fin, bande=1.0):
    """Temps (min) après `debut` au bout duquel T reste dans consigne ± bande jusqu'à `fin`."""
    m = (t >= debut) & (t < fin)
    hors = np.abs(T[m] - CONSIGNE) > bande
    if not hors.any():
        return 0.0
    dernier = np.nonzero(hors)[0][-1]
    if dernier == hors.size - 1:
        return float("inf")
    return float((t[m][dernier + 1] - debut) / 60.0)


def performances(log, scenario=None):
    sc = scenario or Scenario()
    t, T, u = log["t"], log["Tp"], log["u"]
    avant = (t >= sc.t_ajout - 180) & (t < sc.t_ajout)
    return {
        "temps_reponse_min": _retour_dans_bande(t, T, 0.0, sc.t_ajout),
        "T_max": float(T.max()),
        "erreur_statique": float(abs(CONSIGNE - T[avant].mean())),
        "rejet_ajout_min": _retour_dans_bande(t, T, sc.t_ajout, sc.t_ambiance),
        "rejet_ambiance_min": _retour_dans_bande(t, T, sc.t_ambiance, sc.duree),
        "ouverture_moyenne": float(u.mean()),
        "rendement_final": float(log["eta"][-1]),
    }


# ----------------------------------------------------------------------------
# Capteur logiciel : perceptron multicouche (numpy)
# ----------------------------------------------------------------------------
class Perceptron:
    """4 entrées -> couche cachée tanh -> 1 sortie linéaire, apprentissage Adam."""

    def __init__(self, n_entrees=4, n_caches=10, graine=0):
        r = np.random.default_rng(graine)
        self.W1 = r.normal(0, 0.5, (n_entrees, n_caches))
        self.b1 = np.zeros(n_caches)
        self.W2 = r.normal(0, 0.5, (n_caches, 1))
        self.b2 = np.zeros(1)
        self.mx = self.sx = self.my = self.sy = None

    def _avant(self, X):
        H = np.tanh(X @ self.W1 + self.b1)
        return H, H @ self.W2 + self.b2

    def entrainer(self, X, y, epoques=3000, pas=0.01):
        self.mx, self.sx = X.mean(0), X.std(0)
        self.my, self.sy = y.mean(), y.std()
        Xn, yn = (X - self.mx) / self.sx, ((y - self.my) / self.sy).reshape(-1, 1)
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        for it in range(1, epoques + 1):
            H, out = self._avant(Xn)
            d = 2 * (out - yn) / len(Xn)
            dH = (d @ self.W2.T) * (1 - H ** 2)
            grads = [Xn.T @ dH, dH.sum(0), H.T @ d, d.sum(0)]
            for p, g, mi, vi in zip(params, grads, m, v):
                mi[:] = 0.9 * mi + 0.1 * g
                vi[:] = 0.999 * vi + 0.001 * g * g
                p -= pas * (mi / (1 - 0.9 ** it)) / (np.sqrt(vi / (1 - 0.999 ** it)) + 1e-8)

    def predire(self, X):
        return (self._avant((np.atleast_2d(X) - self.mx) / self.sx)[1] * self.sy + self.my).ravel()


def entrees_capteur(log, C0_mesure):
    """Entrées du capteur : température moyenne, couple relatif, temps (min), couple initial."""
    t = log["t"]
    T_moy = np.cumsum(log["mes"]) / np.arange(1, t.size + 1)
    noyau = np.ones(60) / 60
    couple = np.convolve(np.pad(log["couple"], (59, 0), mode="edge"), noyau, mode="valid")
    return np.column_stack([T_moy, couple / C0_mesure, t / 60.0, np.full(t.size, C0_mesure)])


def lot_aleatoire(r):
    """Lot tiré au hasard : la variabilité d'un lot à l'autre est une hypothèse de simulation."""
    C0 = r.uniform(80, 120)
    return Lot(K=r.uniform(0.2, 0.4), tau=r.uniform(6, 11) * 60, L=r.uniform(45, 90),
               T0=r.uniform(15, 21), eta_max=24.0 - 0.06 * C0 + r.normal(0, 0.6), C0=C0)


def base_apprentissage(n_lots, graine):
    """Historique synthétique de lots conduits par le régulateur flou."""
    r = np.random.default_rng(graine)
    X, y = [], []
    for i in range(n_lots):
        lot = lot_aleatoire(r)
        log = simuler(RegulateurFlou(), lot, graine=graine * 1000 + i)
        C0_mes = log["couple"][:60].mean()
        ech = slice(120, None, 60)                    # un point par minute
        X.append(entrees_capteur(log, C0_mes)[ech])
        y.append(log["eta"][ech])
    return np.vstack(X), np.concatenate(y)
