# jolliffe_primo

Tests de platitude d'histogrammes (rang, ou tout histogramme d'effectifs)
par décomposition de la statistique du chi² en composantes orthogonales
associées à des formes de déviation choisies (biais/tendance linéaire,
sur/sous-dispersion aux extrémités ou en "V", convexité, "vague").

Références :
- Jolliffe, I. T., & Primo, C. (2008). *Evaluating rank histograms using
  decompositions of the chi-square test statistic.* Monthly Weather
  Review, 136(6), 2133–2139.
- Zamo, M., Bel, L., & Mestre, O. (2020). *Sequential aggregation of
  probabilistic forecasts — Application to wind speed ensemble
  forecasts.* arXiv:2005.03540 (contraste "wave" et usage opérationnel
  du test avec correction Benjamini-Hochberg).

## Installation

```bash
pip install -e .
```

Dépendances : `numpy`, `scipy`, `dask[array]`, `polars`.

## Démarrage rapide

```python
import numpy as np
from jolliffe_primo import FlatnessTest, rank_histogram, pool_counts

# 1. Histogramme de rangs à partir d'une prévision d'ensemble
#    obs: shape (n_loc, n_time) ; members: shape (n_loc, n_time, M)
weights = rank_histogram(obs, members, tie_break="average")
counts = pool_counts(weights, axis=1)  # un histogramme par point de grille

# 2. Test de platitude : biais (linéaire) + sur/sous-dispersion en V
test = FlatnessTest(k=members.shape[-1] + 1, shapes=("linear", "v_shape"))
result = test.fit(counts)

result.T                                   # chi² global, shape (n_loc,)
result.components["linear"].pvalue          # p-value du biais, par point
result.residual.statistic                    # déviation non expliquée
result.summary()                              # polars.DataFrame récapitulatif
```

Pour un histogramme d'effectifs quelconque (pas nécessairement un
histogramme de rangs), on saute juste l'étape 1 et on appelle
`chi2_decompose` (ou `FlatnessTest.fit`) directement sur des comptages
`(..., k)`, avec des contrastes personnalisés si besoin :

```python
from jolliffe_primo import ContrastSet, chi2_decompose
import numpy as np

my_shape = np.array([...])  # vecteur de longueur k, sera orthonormalisé
cs = ContrastSet(["linear", my_shape], k=len(my_shape))
result = chi2_decompose(counts, cs, expected=my_expected_counts)
```

## Passage à l'échelle

- Toutes les opérations de `decomposition.py` sont vectorisées sur les
  axes précédant l'axe des bins (dernier axe) : un seul appel traite
  simultanément des milliers de points de grille / échéances.
- Support natif de `dask.array` : passez des `counts`/`expected` en
  `dask.array.Array` pour paralléliser/chunker le calcul (l'axe des
  bins doit rester en un seul chunk).
- `benjamini_hochberg` permet de contrôler le taux de fausses
  découvertes lors de tests multiples (un test par point de grille,
  échéance, etc.), comme dans Zamo et al. (2020).

## Structure

```
jolliffe_primo/
├── contrasts.py       # vecteurs de contraste nommés + ContrastSet
├── rankhist.py         # histogramme de rangs (avec gestion des ex-aequo)
├── decomposition.py    # cœur : chi2_decompose (numpy + dask)
├── results.py          # DecompositionResult / ComponentResult
├── api.py               # FlatnessTest, compare_decompositions
└── multitest.py         # Benjamini-Hochberg (implémentation interne)

tests/
├── test_paper_examples.py  # validation numérique exacte contre le papier
└── test_core.py             # histogramme de rangs, dask, batching, BH

examples/
└── end_to_end.py            # simulation complète + détection de biais
```

## Validation

`tests/test_paper_examples.py` reproduit exactement l'exemple numérique
de la Section 2 de Jolliffe & Primo (2008, k=4) : T=8.72, u₁²=8.712,
u₂²=0 pour le premier cas ; T=6.80, u₁²=0.032, u₂²=6.76 pour le second.

```bash
pytest tests/ -v
```
