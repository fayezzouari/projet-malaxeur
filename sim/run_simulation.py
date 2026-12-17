"""Lance toutes les simulations, écrit les figures et le fichier de résultats."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from malaxeur import (CONSIGNE, SEUIL_ALARME, Lot, Perceptron, RegulateurFlou, RegulateurPI,
                      Scenario, appartenances, base_apprentissage, entrees_capteur, inference,
                      lot_aleatoire, performances, simuler)

FIG = Path(__file__).resolve().parent.parent / "figures"
FIG.mkdir(exist_ok=True)
BLEU, ORANGE, AQUA, CRITIQUE = "#257de0", "#f47230", "#00b894", "#dc3c3d"
ENCRE, SECOND, GRILLE, AXE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXE, "axes.labelcolor": SECOND, "text.color": ENCRE,
    "xtick.color": SECOND, "ytick.color": SECOND, "axes.grid": True, "grid.color": GRILLE,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "axes.axisbelow": True, "lines.linewidth": 2, "figure.dpi": 150, "savefig.bbox": "tight",
})
SC = Scenario()
LOTS = {"Lot nominal": Lot(),
        "Lot vif (K = 0,4 ; L = 90 s)": Lot(K=0.4, tau=6 * 60, L=90),
        "Lot lent (K = 0,2 ; τ = 11 min)": Lot(K=0.2, tau=11 * 60, L=45)}


def enregistrer(fig, nom):
    fig.savefig(FIG / f"{nom}.pdf")
    fig.savefig(FIG / f"{nom}.png", dpi=200)
    plt.close(fig)


def decor_temperature(ax, evenements=True):
    ax.axhspan(CONSIGNE - 1, CONSIGNE + 1, color="#efefef", zorder=0)
    ax.axhline(CONSIGNE, color=SECOND, lw=1, ls=(0, (4, 3)))
    ax.axhline(SEUIL_ALARME, color=CRITIQUE, lw=1.2, ls=(0, (2, 2)))
    if evenements:
        for t in (SC.t_ajout, SC.t_ambiance):
            ax.axvline(t / 60, color=AXE, lw=1)


# ---------------------------------------------------------------- 1. réponse nominale
nominal = simuler(RegulateurFlou())
perf_nominal = performances(nominal)
tm = nominal["t"] / 60
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, height_ratios=[3, 2])
decor_temperature(a1)
a1.plot(tm, nominal["Tp"], color=BLEU)
a1.set_ylabel("Température de la pâte (°C)")
a1.set_ylim(17, 29.5)
a1.text(44.8, SEUIL_ALARME + 0.15, "seuil qualité 28 °C", color=SECOND, ha="right", fontsize=8.5)
a1.text(0.5, CONSIGNE - 0.85, "bande consigne ± 1 °C", color=SECOND, ha="left", fontsize=8.5)
a1.annotate("ajout de pâte froide\n(−2,5 °C)", (SC.t_ajout / 60, 19.5), xytext=(4, 0),
            textcoords="offset points", fontsize=8.5, color=SECOND)
a1.annotate("ambiance refroidie\n(−3 °C)", (SC.t_ambiance / 60, 19.5), xytext=(4, 0),
            textcoords="offset points", fontsize=8.5, color=SECOND)
a1.set_title("Régulateur flou, lot nominal (simulation)", loc="left", fontsize=11)
a2.plot(tm, nominal["u"], color=BLEU)
for t in (SC.t_ajout, SC.t_ambiance):
    a2.axvline(t / 60, color=AXE, lw=1)
a2.set_ylabel("Ouverture vanne (%)")
a2.set_xlabel("Temps (min)")
a2.set_ylim(0, 100)
a2.set_xlim(0, 45)
enregistrer(fig, "reponse_nominale")

# ---------------------------------------------------------------- 2. flou contre PI, trois lots
comparaison = {}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for ax, (nom, lot) in zip(axes, LOTS.items()):
    lf, lp = simuler(RegulateurFlou(), lot), simuler(RegulateurPI(), lot)
    comparaison[nom] = {"flou": performances(lf), "pi": performances(lp)}
    decor_temperature(ax)
    ax.plot(tm, lp["Tp"], color=ORANGE, label="PI (réglage SIMC)")
    ax.plot(tm, lf["Tp"], color=BLEU, label="Flou")
    ax.set_title(nom, loc="left", fontsize=10)
    ax.set_xlabel("Temps (min)")
    ax.set_xlim(0, 45)
    ax.set_ylim(15, 31.5)
axes[0].set_ylabel("Température de la pâte (°C)")
axes[0].legend(loc="lower right", fontsize=9)
axes[1].text(44, SEUIL_ALARME + 0.2, "28 °C", color=SECOND, ha="right", fontsize=8.5)
fig.suptitle("Même réglage, trois lots différents (simulation)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
enregistrer(fig, "comparaison_lots")

# ---------------------------------------------------------------- 3. régulateur flou
reg = RegulateurFlou()
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), width_ratios=[1, 1, 1.25])
for ax, (an, ap), unite, nom in ((axes[0], reg.a_e, "°C", "Erreur e"), (axes[1], reg.a_de, "°C/min", "Variation Δe")):
    x = np.linspace(-1.5 * an, 1.5 * ap, 301)
    mu = np.array([appartenances(v, an, ap) for v in x])
    for k, lab in enumerate("NZP"):
        ax.plot(x, mu[:, k], color=ENCRE, lw=1.8)
        ax.text((-1.25 * an, 0, 1.25 * ap)[k], 1.04, lab, ha="center", fontsize=10)
    ax.set_xlabel(f"{nom} ({unite})")
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xticks([-an, 0, ap])
axes[0].set_ylabel("Degré d'appartenance μ")
E = np.linspace(-1.5 * reg.a_e[0], 1.5 * reg.a_e[1], 61)
D = np.linspace(-1.5 * reg.a_de[0], 1.5 * reg.a_de[1], 61)
Z = np.array([[inference(e, d, reg.a_e, reg.a_de)[0] * reg.g_u for e in E] for d in D])
carte = LinearSegmentedColormap.from_list("div", [BLEU, "#efefef", ORANGE])
im = axes[2].pcolormesh(E, D, Z, cmap=carte, vmin=-reg.g_u, vmax=reg.g_u, shading="auto")
axes[2].grid(False)
axes[2].set_xlabel("Erreur e (°C)")
axes[2].set_ylabel("Variation Δe (°C/min)")
cb = fig.colorbar(im, ax=axes[2])
cb.set_label("Vitesse de vanne (%/min)\nfermer  ←  →  ouvrir", color=SECOND)
cb.outline.set_visible(False)
axes[2].set_title("Surface de commande", loc="left", fontsize=10)
fig.tight_layout()
enregistrer(fig, "regulateur_flou")

# ---------------------------------------------------------------- 4. capteur logiciel
X_app, y_app = base_apprentissage(150, graine=1)
X_test, y_test = base_apprentissage(50, graine=2)
reseau = Perceptron()
reseau.entrainer(X_app, y_app)
pred = reseau.predire(X_test)
rmse = float(np.sqrt(np.mean((pred - y_test) ** 2)))
r2 = float(1 - np.sum((pred - y_test) ** 2) / np.sum((y_test - y_test.mean()) ** 2))
C0_mes = nominal["couple"][:60].mean()
eta_est = reseau.predire(entrees_capteur(nominal, C0_mes))
eta_est[:120] = np.nan
# durée conseillée : gain estimé < 0,1 %/min sur 3 min, après 20 min au minimum
pente = (eta_est[180:] - eta_est[:-180]) / 3.0
candidats = np.nonzero((pente < 0.1) & (nominal["t"][180:] >= 20 * 60))[0]
duree_conseillee = float(nominal["t"][180 + candidats[0]] / 60) if candidats.size else 45.0
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
a1.scatter(y_test, pred, s=8, color=BLEU, alpha=0.35, linewidths=0)
lim = [0, max(y_test.max(), pred.max()) + 1]
a1.plot(lim, lim, color=SECOND, lw=1)
a1.set_xlim(lim), a1.set_ylim(lim)
a1.set_xlabel("Rendement simulé (%)")
a1.set_ylabel("Rendement estimé par le réseau (%)")
a1.set_title(f"50 lots de test synthétiques : R² = {r2:.3f}, RMSE = {rmse:.2f} point", loc="left", fontsize=10)
a2.plot(tm, nominal["eta"], color=SECOND, lw=1.5, label="Rendement simulé")
a2.plot(tm, eta_est, color=BLEU, label="Estimation du réseau")
a2.axvline(duree_conseillee, color=AXE, lw=1)
a2.text(duree_conseillee - 0.5, 6, f"durée conseillée\n{duree_conseillee:.0f} min", ha="right", fontsize=8.5, color=SECOND)
a2.set_xlabel("Temps (min)")
a2.set_ylabel("Rendement (%)")
a2.set_xlim(0, 45), a2.set_ylim(0, 22)
a2.legend(loc="upper left", fontsize=9)
a2.set_title("Lot nominal (simulation)", loc="left", fontsize=10)
fig.tight_layout()
enregistrer(fig, "capteur_logiciel")
np.savez(FIG.parent / "sim" / "reseau.npz", W1=reseau.W1, b1=reseau.b1, W2=reseau.W2, b2=reseau.b2,
         mx=reseau.mx, sx=reseau.sx, my=reseau.my, sy=reseau.sy)

# ---------------------------------------------------------------- 5. robustesse, 200 lots aléatoires
r = np.random.default_rng(7)
mc = {"flou": [], "pi": []}
for i in range(200):
    lot = lot_aleatoire(r)
    mc["flou"].append(performances(simuler(RegulateurFlou(), lot, graine=i)))
    mc["pi"].append(performances(simuler(RegulateurPI(), lot, graine=i)))
resume_mc = {}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
bords = np.arange(27.0, 31.01, 0.2)
for ax, cle, nom, coul in ((axes[0], "flou", "Flou", BLEU), (axes[1], "pi", "PI (réglage SIMC)", ORANGE)):
    Tmax = np.array([p["T_max"] for p in mc[cle]])
    tr = np.array([p["temps_reponse_min"] for p in mc[cle]])
    resume_mc[cle] = {"depassement_28_pct": float((Tmax > SEUIL_ALARME).mean() * 100),
                      "T_max_pire": float(Tmax.max()), "T_max_median": float(np.median(Tmax)),
                      "temps_reponse_median": float(np.median(tr)),
                      "temps_reponse_sous_10_pct": float((tr < 10).mean() * 100)}
    ax.hist(np.clip(Tmax, 27, 30.99), bins=bords, color=coul, edgecolor="white", linewidth=1)
    ax.axvline(SEUIL_ALARME, color=CRITIQUE, lw=1.2, ls=(0, (2, 2)))
    ax.set_title(f"{nom} : {resume_mc[cle]['depassement_28_pct']:.0f} % des lots dépassent 28 °C",
                 loc="left", fontsize=10)
    ax.set_xlabel("Température maximale atteinte (°C)")
axes[0].set_ylabel("Nombre de lots (sur 200)")
fig.suptitle("Robustesse sur 200 lots aléatoires (simulation)", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
enregistrer(fig, "robustesse")

resultats = {"reglage_flou": {"a_e": reg.a_e, "a_de": reg.a_de, "g_u": reg.g_u, "filtre_s": reg.filtre},
             "reglage_pi": {"Kc": RegulateurPI().Kc, "Ti_s": RegulateurPI().Ti},
             "nominal": perf_nominal, "comparaison": comparaison, "monte_carlo": resume_mc,
             "capteur": {"r2": r2, "rmse": rmse, "duree_conseillee_min": duree_conseillee,
                         "lots_apprentissage": 150, "lots_test": 50}}
(FIG.parent / "resultats.json").write_text(json.dumps(resultats, indent=2, ensure_ascii=False))
print(json.dumps(resultats, indent=2, ensure_ascii=False))
