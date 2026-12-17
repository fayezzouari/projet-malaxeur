"""Vidéo de démonstration : écran de supervision animé à partir de la simulation nominale."""
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

from malaxeur import (CONSIGNE, SEUIL_ALARME, Perceptron, RegulateurFlou, Scenario,
                      entrees_capteur, simuler)

RACINE = Path(__file__).resolve().parent.parent
BLEU, ORANGE, CRITIQUE, BON = "#257de0", "#f47230", "#dc3c3d", "#0aac23"
ENCRE, SECOND, GRILLE, AXE, PLAN = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f9f9f9"
SEUIL_BAS = 25.5
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXE, "axes.labelcolor": SECOND, "text.color": ENCRE,
    "xtick.color": SECOND, "ytick.color": SECOND, "axes.grid": True, "grid.color": GRILLE,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "animation.ffmpeg_path": imageio_ffmpeg.get_ffmpeg_exe(),
})

# ------------------------------------------------------------------ données
SC = Scenario()
log = simuler(RegulateurFlou())
poids = np.load(RACINE / "sim" / "reseau.npz")
reseau = Perceptron()
for cle in poids.files:
    setattr(reseau, cle, poids[cle])
eta_est = reseau.predire(entrees_capteur(log, log["couple"][:60].mean()))
eta_est[:120] = np.nan
t, Tp, u = log["t"], log["Tp"], log["u"]
tm = t / 60
couple = np.convolve(np.pad(log["couple"], (9, 0), mode="edge"), np.ones(10) / 10, mode="valid")

# événements et alarmes déduits des signaux
dans_bande = np.abs(Tp - CONSIGNE) <= 1.0
k_bande = int(np.argmax(dans_bande))
alarme_basse = (np.arange(t.size) > k_bande) & (Tp < SEUIL_BAS)
alarme_haute = Tp > SEUIL_ALARME
pente = (eta_est[180:] - eta_est[:-180]) / 3.0
cand = np.nonzero((pente < 0.1) & (t[180:] >= 20 * 60))[0]
k_conseil = 180 + int(cand[0]) if cand.size else t.size - 1


def hms(sec):
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


evenements = [(0, "Chargement, consigne 27 °C"),
              (t[k_bande], "Entrée dans la bande ± 1 °C"),
              (SC.t_ajout, "Ajout de pâte froide"),
              (SC.t_ambiance, "Ambiance refroidie"),
              (t[k_conseil], "Durée conseillée atteinte")]
for nom, masque in (("temp. basse", alarme_basse), ("temp. haute", alarme_haute)):
    fronts = np.diff(masque.astype(int))
    evenements += [(t[k + 1], f"ALARME {nom}") for k in np.nonzero(fronts == 1)[0]]
    evenements += [(t[k + 1], f"Fin alarme {nom}") for k in np.nonzero(fronts == -1)[0]]
evenements.sort(key=lambda e: e[0])

# ------------------------------------------------------------------ mise en page
fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=PLAN)
fig.text(0.02, 0.955, "Supervision du malaxeur n° 1", fontsize=17, weight="bold")
fig.text(0.02, 0.922, "Simulation : régulateur flou, lot nominal, deux perturbations", fontsize=10, color=SECOND)
txt_horloge = fig.text(0.98, 0.955, "", fontsize=17, weight="bold", ha="right", family="monospace")
txt_phase = fig.text(0.98, 0.922, "", fontsize=10, color=SECOND, ha="right")

syn = fig.add_axes([0.02, 0.50, 0.40, 0.40])
syn.set_xlim(0, 10), syn.set_ylim(0, 7), syn.axis("off")
chaud = LinearSegmentedColormap.from_list("eau", ["#fde8dc", ORANGE])
enveloppe = FancyBboxPatch((1.6, 1.5), 7.0, 3.2, boxstyle="round,pad=0.02,rounding_size=0.5",
                           fc="#fde8dc", ec=SECOND, lw=1.2)
cuve = FancyBboxPatch((1.95, 1.85), 6.3, 2.5, boxstyle="round,pad=0.02,rounding_size=0.35",
                      fc="#c9c48a", ec=SECOND, lw=1)
syn.add_patch(enveloppe), syn.add_patch(cuve)
syn.add_patch(Rectangle((0.2, 2.6), 0.9, 1.0, fc="white", ec=SECOND, lw=1.2))
syn.text(0.65, 3.1, "M", ha="center", va="center", weight="bold")
syn.plot([1.1, 8.0], [3.1, 3.1], color=ENCRE, lw=2.5)
pales = [syn.plot([], [], color=ENCRE, lw=5, solid_capstyle="round")[0] for _ in range(5)]
X_PALES = np.linspace(2.9, 7.3, 5)
syn.plot([5.1, 5.1], [4.75, 6.7], color=SECOND, lw=3)
syn.add_patch(Polygon([[4.8, 6.05], [5.4, 5.55], [5.4, 6.05], [4.8, 5.55]], fc="white", ec=ENCRE, lw=1.2))
syn.text(5.6, 6.45, "Eau chaude", fontsize=9, color=SECOND)
txt_vanne = syn.text(5.6, 5.75, "", fontsize=11, weight="bold")
syn.plot([7.6, 7.6], [4.3, 5.3], color=ENCRE, lw=1.5)
txt_cuve = syn.text(7.75, 5.1, "", fontsize=11, weight="bold")
syn.text(2.2, 5.0, "Double enveloppe", fontsize=9, color=SECOND)
txt_eau = syn.text(2.2, 0.95, "", fontsize=9, color=SECOND)
syn.annotate("", (9.9, 1.2), (8.65, 1.2), arrowprops=dict(arrowstyle="-|>", color=SECOND, lw=1.5))
syn.text(8.7, 0.7, "vers décanteur", fontsize=8.5, color=SECOND)

# tuiles de valeurs
tuiles = {}
for i, (cle, titre) in enumerate([("T", "Température pâte"), ("u", "Ouverture vanne"), ("C", "Couple moteur"),
                                  ("eta", "Rendement estimé"), ("reste", "Temps restant"), ("du", "Action floue")]):
    x, y = 0.03 + 0.135 * (i % 3), 0.405 - 0.085 * (i // 3)
    fig.text(x, y + 0.035, titre, fontsize=8.5, color=SECOND)
    tuiles[cle] = fig.text(x, y, "", fontsize=14, weight="bold")

# alarmes et journal
fig.text(0.03, 0.235, "Alarmes", fontsize=10, weight="bold")
lampes = {}
for i, (cle, nom) in enumerate([("haute", "Température > 28 °C"), ("basse", f"Température < {SEUIL_BAS:.1f} °C".replace(".", ",")),
                                ("couple", "Surcouple moteur")]):
    lampes[cle] = (fig.text(0.03, 0.20 - 0.032 * i, "●", fontsize=12, color=BON),
                   fig.text(0.05, 0.20 - 0.032 * i, "", fontsize=9.5), nom)
fig.text(0.265, 0.235, "Journal", fontsize=10, weight="bold")
txt_journal = fig.text(0.265, 0.212, "", fontsize=8.6, va="top", family="monospace", linespacing=1.5)

# courbes
axT = fig.add_axes([0.50, 0.60, 0.47, 0.29])
axU = fig.add_axes([0.50, 0.335, 0.47, 0.20], sharex=axT)
axE = fig.add_axes([0.50, 0.075, 0.47, 0.20], sharex=axT)
axT.axhspan(CONSIGNE - 1, CONSIGNE + 1, color="#efefef", zorder=0)
axT.axhline(CONSIGNE, color=SECOND, lw=1, ls=(0, (4, 3)))
axT.axhline(SEUIL_ALARME, color=CRITIQUE, lw=1.2, ls=(0, (2, 2)))
axT.text(44.7, SEUIL_ALARME + 0.2, "seuil 28 °C", ha="right", fontsize=8.5, color=SECOND)
axT.text(44.7, CONSIGNE - 0.85, "consigne ± 1 °C", ha="right", fontsize=8.5, color=SECOND)
axT.set_ylim(17, 29.8), axT.set_xlim(0, 45)
axT.set_title("Température de la pâte (°C)", loc="left", fontsize=10)
axU.set_ylim(0, 100), axU.set_title("Ouverture de la vanne d'eau chaude (%)", loc="left", fontsize=10)
axE.set_ylim(0, 20), axE.set_title("Rendement estimé par le réseau de neurones (%)", loc="left", fontsize=10)
axE.set_xlabel("Temps (min)")
plt.setp(axT.get_xticklabels(), visible=False), plt.setp(axU.get_xticklabels(), visible=False)
lT, = axT.plot([], [], color=BLEU, lw=2)
lU, = axU.plot([], [], color=BLEU, lw=2)
lE, = axE.plot([], [], color=BLEU, lw=2)
pT, = axT.plot([], [], "o", color=BLEU, ms=7, mec="white", mew=1.5)
marques = [(ax.axvline(e / 60, color=AXE, lw=1, visible=False), e) for ax in (axT, axU, axE)
           for e in (SC.t_ajout, SC.t_ambiance)]


def fr(x, n=1):
    return f"{x:.{n}f}".replace(".", ",")


def dessiner(k):
    sec = t[k]
    txt_horloge.set_text(hms(sec))
    if k >= t.size - 1:
        phase = "Malaxage terminé, vidange vers le décanteur"
    elif k < k_bande:
        phase = "Montée en température"
    elif k >= k_conseil:
        phase = "Régulation, durée conseillée atteinte"
    else:
        phase = "Régulation à 27 °C"
    txt_phase.set_text(phase)
    enveloppe.set_facecolor(to_hex(chaud(np.clip((log["eau"][k] - 15) / 25, 0, 1))))
    angle = sec * 2 * np.pi * 18 / 60 / 6          # 18 tr/min, ralenti 6 fois pour rester lisible
    for i, (p, x) in enumerate(zip(pales, X_PALES)):
        h = 0.95 * np.cos(angle + i * np.pi / 2.5)
        p.set_data([x, x], [3.1 - h, 3.1 + h])
    txt_vanne.set_text(f"Vanne {fr(u[k], 0)} %")
    txt_eau.set_text(f"Eau de l'enveloppe : {fr(log['eau'][k])} °C")
    txt_cuve.set_text(f"Pt100 {fr(Tp[k])} °C")
    tuiles["T"].set_text(f"{fr(Tp[k])} °C")
    tuiles["u"].set_text(f"{fr(u[k], 0)} %")
    tuiles["C"].set_text(f"{fr(couple[k], 0)} N.m")
    tuiles["eta"].set_text("—" if np.isnan(eta_est[k]) else f"{fr(eta_est[k])} %")
    tuiles["reste"].set_text(hms(max(0.0, SC.duree - sec)))
    du = log["du"][k] * RegulateurFlou().g_u
    tuiles["du"].set_text(("Ouvrir " if du > 0.5 else "Fermer " if du < -0.5 else "Maintenir ") + f"{fr(abs(du))} %/min")
    for cle, actif in (("haute", alarme_haute[k]), ("basse", alarme_basse[k]), ("couple", False)):
        point, texte, nom = lampes[cle]
        point.set_text("▲" if actif else "●"), point.set_color(CRITIQUE if actif else BON)
        texte.set_text(f"{nom} : {'ALARME' if actif else 'normal'}")
        texte.set_weight("bold" if actif else "normal")
    passes = [f"{hms(e)}  {msg}" for e, msg in evenements if e <= sec]
    txt_journal.set_text("\n".join(passes[-5:]))
    lT.set_data(tm[:k + 1], Tp[:k + 1]), lU.set_data(tm[:k + 1], u[:k + 1]), lE.set_data(tm[:k + 1], eta_est[:k + 1])
    pT.set_data([tm[k]], [Tp[k]])
    for ligne, e in marques:
        ligne.set_visible(sec >= e)


if __name__ == "__main__":
    for nom, minute in (("supervision_montee", 6), ("supervision_alarme", 19), ("supervision_regime", 41)):
        dessiner(int(minute * 60))
        fig.savefig(RACINE / "figures" / f"{nom}.png", dpi=150, facecolor=PLAN)
    images = list(range(0, t.size, 3)) + [t.size - 1] * 60      # 3 s simulées par image, 2,5 s d'arrêt final
    ecrivain = FFMpegWriter(fps=24, codec="libx264", bitrate=2500, extra_args=["-pix_fmt", "yuv420p"])
    with ecrivain.saving(fig, str(RACINE / "demo_simulation.mp4"), dpi=100):
        for k in images:
            dessiner(k)
            ecrivain.grab_frame(facecolor=PLAN)
    print("images :", len(images), "durée (s) :", len(images) / 24)
