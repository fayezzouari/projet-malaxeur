# Commande floue et supervision d'un malaxeur d'huile d'olive

Projet de TP « Conduite et Supervision Industrielle » et « Soft Computing » (IIA5).
Suite du cahier des charges `../rapport_malaxeur_huile_olive.pdf`.

## Contenu

| Élément | Fichier |
|---|---|
| Présentation | `presentation/presentation.pdf` |
| Vidéo de démonstration (40 s) | `demo_simulation.mp4` |
| Modèle, régulateurs, capteur logiciel | `sim/malaxeur.py` |
| Simulations et figures | `sim/run_simulation.py` |
| Écran de supervision animé | `sim/make_video.py` |
| Bloc automate S7-1200 (SCL, non compilé) | `plc/FB_RegulateurFlou.scl` |
| Résultats chiffrés | `resultats.json` |
| Figures | `figures/` |

## Plan de conception

1. **Modèle du procédé.** Premier ordre avec retard entre l'ouverture de la vanne et la
   température de la pâte : K = 0,3 °C/%, τ = 8 min, L = 1 min. Ces valeurs sont des
   hypothèses, à identifier sur une vraie installation.
2. **Régulateur flou.** Mamdani, entrées e et Δe, sortie Δu intégrée, 9 règles,
   inférence max-min, centre de gravité.
3. **Réglage.** Recherche par grille sur 24 lots (20 lots aléatoires et 4 lots choisis),
   avec pour critère la rapidité, le rejet de perturbation et l'absence de dépassement de 28 °C.
4. **Validation.** Scénario nominal avec deux perturbations, comparaison à un PI réglé par la
   méthode SIMC, puis 200 lots aléatoires indépendants de ceux du réglage.
5. **Capteur logiciel.** Perceptron multicouche qui estime le rendement à partir de la
   température moyenne, du couple relatif, du temps et du couple initial.
6. **Supervision.** Synoptique, courbes, alarmes et journal, démontrés par l'écran animé.
7. **Automate.** Le même algorithme écrit en SCL pour un S7-1200.

## Réglage retenu

| Paramètre | Valeur |
|---|---|
| Cassures de l'erreur e | −6 °C et +6 °C |
| Cassures de la variation Δe | −1,5 °C/min (pâte qui chauffe) et +2,2 °C/min |
| Vitesse maximale de la vanne | 16 %/min |
| Période d'échantillonnage | 5 s |
| Filtre de la dérivée | 15 s |

Le cahier des charges montrait des cassures à ±2 °C. La simulation a conduit à les élargir à
±6 °C et à rendre Δe asymétrique : le régulateur réagit plus fort quand la pâte chauffe vite.

## Résultats principaux (simulation)

| Critère | Visé | Obtenu, lot nominal |
|---|---|---|
| Temps de réponse | < 10 min | 9,8 min |
| Température maximale | ≤ 28 °C | 27,05 °C |
| Retour après ajout de pâte froide | < 5 min | 3,4 min |
| Écart résiduel avant perturbation | nul | 0,12 °C |

Sur 200 lots aléatoires : le régulateur flou ne dépasse jamais 28 °C (pire cas 27,86 °C),
le PI dépasse 28 °C sur 14,5 % des lots (pire cas 30,3 °C). En contrepartie le flou est plus
lent : temps de réponse médian de 9,9 min contre 5,7 min, et seulement 51,5 % des lots
passent sous 10 min.

## Limites

- Tout est simulé. Aucune mesure réelle n'a été utilisée.
- La variabilité des lots (K de 0,2 à 0,4, τ de 6 à 11 min, L de 45 à 90 s) est une hypothèse.
- Le modèle de rendement et de couple est inventé pour produire des données d'apprentissage.
  Le score du réseau (R² = 0,988) mesure donc sa capacité à retrouver ce modèle, pas sa
  précision sur une vraie huilerie.
- Le bloc SCL n'a pas été compilé dans TIA Portal.

## Relancer

```sh
uv venv .venv && uv pip install -p .venv/bin/python -r requirements.txt
cd sim
../.venv/bin/python run_simulation.py   # figures et resultats.json, environ 1 min
../.venv/bin/python make_video.py       # captures et demo_simulation.mp4, environ 1 min
cd ../presentation && pdflatex presentation.tex && pdflatex presentation.tex
```
