# TP3 — Réseaux convolutifs : classification d'images sur ImageNet

**Auteur :** Rodrick-Aurell Zegang

## Préparation

ImageNet (ILSVRC 2012) est stocké sur les nœuds de calcul dans `/mnt/ssd/imagenet/2012`
(dossiers `train/` et `val/` de 1 000 classes chacun, et fichier `meta.bin` utilisé par
`torchvision.datasets.ImageNet`). La bibliothèque `tqdm` a été ajoutée à l'environnement `deeplearning`.

## Exercice 1 — Préparation d'ImageNet et augmentation de données

```python
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(227),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(227),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])
```

Le nombre de workers du DataLoader est lu depuis `SLURM_CPUS_PER_TASK` (8 au maximum), pour ne jamais
lancer plus de processus de chargement que de CPU alloués par Slurm.

Test de chargement sur un sous-ensemble (1 000 images d'entraînement, 250 de validation) :

```
Batch : torch.Size([8, 3, 227, 227]) | labels : [75, 518, 936, 327, 894, 824, 58, 561]
Moyenne : -0.299 | Ecart-type : 1.065
```

Après normalisation, les valeurs sont centrées autour de 0 avec un écart-type proche de 1 (l'écart
à 0 et à 1 vient de la petite taille de l'échantillon : 8 images).

**1. Que se passe-t-il si l'on oublie `transforms.Normalize` ? Pourquoi calculer les statistiques
uniquement sur le jeu d'entraînement ?**

Sans normalisation, les entrées restent dans [0, 1] après `ToTensor()` : elles sont **toutes positives**
et centrées autour de 0,45 au lieu de 0. Plusieurs effets en découlent :
- pour un neurone de la première couche, le gradient par rapport à ses poids vaut δ · x ; comme tous les
  x sont positifs, toutes les composantes de ce gradient ont **le même signe** que δ. Les poids ne peuvent
  alors évoluer que tous dans le même sens à chaque pas, ce qui force une trajectoire en zig-zag et ralentit
  la convergence ;
- les échelles des canaux ne sont pas homogènes : la surface de la loss est **mal conditionnée** (vallées
  étroites), ce qui impose un learning rate plus petit pour rester stable ;
- les activations des premières couches sont décalées, ce qui peut les pousser vers des zones où
  l'apprentissage est plus lent, et rend l'initialisation par défaut des poids moins adaptée.

Les statistiques (moyenne, écart-type) font partie du modèle : elles doivent être estimées **uniquement sur
le jeu d'entraînement**. Les calculer sur la validation ou le test ferait entrer dans le prétraitement des
informations sur des données censées être inconnues : c'est une **fuite de données**, qui rend l'évaluation
optimiste. Les valeurs `IMAGENET_MEAN` / `IMAGENET_STD` utilisées ici sont les statistiques calculées sur
le jeu d'entraînement d'ImageNet, puis appliquées telles quelles à la validation.

**2. Pourquoi `RandomResizedCrop` et `RandomHorizontalFlip` sur l'entraînement, mais `Resize` +
`CenterCrop` sans flip sur la validation ?**

Sur l'entraînement, ces transformations aléatoires sont une **augmentation de données** : à chaque époque,
le modèle voit une version différente de chaque image (cadrage, échelle, proportions, orientation). Cela
augmente artificiellement la diversité des données, rend le modèle **invariant** à la position, à la taille
de l'objet et au retournement horizontal, et agit comme une **régularisation** qui limite le sur-apprentissage.

Sur la validation, on veut au contraire une mesure **déterministe et reproductible** : la même image doit
toujours donner la même entrée, afin que les scores soient comparables d'une époque et d'un modèle à l'autre.
`Resize(256)` suivi de `CenterCrop(227)` conserve la partie centrale de l'image, où se trouve généralement
l'objet, dans des conditions proches de l'usage réel. Ajouter de l'aléatoire rendrait l'évaluation bruitée,
sans rien apporter.

**3. Exemple de tâche où `RandomHorizontalFlip` serait néfaste**

Le flip est néfaste dès que l'orientation gauche/droite **fait partie de l'étiquette**. Parmi les exemples,
nous pouvons citer :
- la reconnaissance de **caractères ou de texte** : un « b » retourné devient un « d », et un chiffre comme
  « 2 » ou « 7 » retourné n'est plus un chiffre valide ;
- la classification de **panneaux de signalisation** : un panneau « tourner à gauche » retourné devient
  « tourner à droite », ce qui fausse directement l'étiquette ;
- certaines images **médicales**, où la latéralité est significative : sur une radiographie thoracique, le
  cœur se trouve normalement à gauche, et une image retournée ressemblerait à une anomalie anatomique
  (situs inversus).

  ## Exercice 2 — MLP vs AlexNet

### Étape 1 — MLP (baseline)

```python
class MLP(nn.Module):
    def __init__(self, input_size=3 * 227 * 227, hidden_size=256, num_classes=1000):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        x = torch.flatten(x, 1)
        return self.classifier(x)
```

**1. Nombre exact de paramètres**

L'image aplatie contient 3 × 227 × 227 = 154 587 valeurs. Une couche `Linear(n_in, n_out)` possède
n_in × n_out poids et n_out biais.

| Couche                    | Poids                       | Biais | Total avec biais |
|---------------------------|-----------------------------|-------|------------------|
| Linear1 (154 587 → 256)   | 154 587 × 256 = 39 574 272  | 256   | 39 574 528       |
| Linear2 (256 → 256)       | 256 × 256 = 65 536          | 256   | 65 792           |
| Linear3 (256 → 1 000)     | 256 × 1 000 = 256 000       | 1 000 | 257 000          |
| **Total**                 | **39 895 808**              | 1 512 | **39 897 320**   |

- **Avec les biais : 39 897 320 paramètres** (vérifié avec `count_parameters(MLP())`).
- **Sans les biais : 39 895 808 paramètres.**

La **première couche** concentre à elle seule 39 574 528 / 39 897 320 ≈ **99,2 %** des paramètres :
chacun des 256 neurones cachés est relié à chacun des 154 587 pixels.

**2. Défaut structurel majeur du MLP sur une image aplatie**

En aplatissant l'image, le MLP **détruit sa structure spatiale** : chaque pixel devient une entrée
indépendante, et le réseau ignore quels pixels sont voisins. Il traiterait de la même façon une image
dont on aurait mélangé les pixels selon une permutation fixe. Il n'exploite donc pas la **localité** (les
motifs utiles, comme les bords ou les textures, sont formés de pixels proches).

Le MLP n'a pas non plus d'**invariance par translation** : un même objet décalé de quelques pixels
active des poids complètement différents, et le réseau doit réapprendre ce motif à chaque position
possible. À l'inverse, une convolution applique le même petit filtre partout sur l'image (partage de
poids), ce qui exploite la localité, apporte l'invariance aux translations et réduit fortement le nombre
de paramètres.

### Étape 2 — Analyse d'AlexNet

Formules utilisées (entrée H × W, noyau K, stride S, padding P) :
- taille de sortie : $H' = \lfloor (H - K + 2P) / S \rfloor + 1$ ;
- paramètres d'une convolution : $C_{out} \times (C_{in} \times K \times K) + C_{out}$ ;
- paramètres d'une couche linéaire : $n_{in} \times n_{out} + n_{out}$ ;
- mémoire de sortie : $C \times H' \times W' \times 4$ octets, divisée par 1 024 pour obtenir des KB
  (flottants 32 bits, pour une seule image).

Les ReLU sont appliqués `inplace` : leur sortie remplace celle de la couche qui précède, la mémoire est
donc comptée une seule fois par bloc « Conv + ReLU » ou « Linear + ReLU ».

| Couche | Taille entrée (C, H×W) | Hyperparamètres (Filtres, K, S, P) | Taille sortie (C, H×W) | # Paramètres (avec biais) | Mémoire sortie (KB) |
|---|---|---|---|---|---|
| Conv1 + ReLU | 3, 227×227 | 64, 11×11, S=4, P=2 | 64, 56×56 | 23 296 | 784 |
| MaxPool1 | 64, 56×56 | -, 3×3, S=2, P=0 | 64, 27×27 | 0 | 182,25 |
| Conv2 + ReLU | 64, 27×27 | 192, 5×5, S=1, P=2 | 192, 27×27 | 307 392 | 546,75 |
| MaxPool2 | 192, 27×27 | -, 3×3, S=2, P=0 | 192, 13×13 | 0 | 126,75 |
| Conv3 + ReLU | 192, 13×13 | 384, 3×3, S=1, P=1 | 384, 13×13 | 663 936 | 253,5 |
| Conv4 + ReLU | 384, 13×13 | 256, 3×3, S=1, P=1 | 256, 13×13 | 884 992 | 169 |
| Conv5 + ReLU | 256, 13×13 | 256, 3×3, S=1, P=1 | 256, 13×13 | 590 080 | 169 |
| MaxPool3 | 256, 13×13 | -, 3×3, S=2, P=0 | 256, 6×6 | 0 | 36 |
| Flatten + Dropout | 256, 6×6 | p = 0.5 | 9 216 (1D) | 0 | 36 |
| Linear1 + ReLU + Dropout | 9 216 | 4096 neurones (p = 0.5) | 4 096 | 37 752 832 | 16 |
| Linear2 + ReLU | 4 096 | 4096 neurones | 4 096 | 16 781 312 | 16 |
| Linear3 (Sortie) | 4 096 | 1000 classes | 1 000 | 4 097 000 | 3,91 |
| **Total** | | | | **61 100 840** | **≈ 2 339** |

Détail des calculs :
- Conv1 : $\lfloor (227 - 11 + 4)/4 \rfloor + 1 = 56$ ; $64 \times (3 \times 11 \times 11) + 64 = 23\,296$ ;
  $64 \times 56 \times 56 \times 4 / 1024 = 784$ KB.
- MaxPool1 : $\lfloor (56 - 3)/2 \rfloor + 1 = 27$.
- Conv2 : $\lfloor (27 - 5 + 4)/1 \rfloor + 1 = 27$ ; $192 \times (64 \times 25) + 192 = 307\,392$.
- MaxPool2 : $\lfloor (27 - 3)/2 \rfloor + 1 = 13$.
- Conv3 : $384 \times (192 \times 9) + 384 = 663\,936$ ; Conv4 : $256 \times (384 \times 9) + 256 = 884\,992$ ;
  Conv5 : $256 \times (256 \times 9) + 256 = 590\,080$ (taille conservée : $13 - 3 + 2 + 1 = 13$).
- MaxPool3 : $\lfloor (13 - 3)/2 \rfloor + 1 = 6$, d'où $256 \times 6 \times 6 = 9\,216$ valeurs après Flatten.
- Linear1 : $9\,216 \times 4\,096 + 4\,096 = 37\,752\,832$ ; Linear2 : $4\,096^2 + 4\,096 = 16\,781\,312$ ;
  Linear3 : $4\,096 \times 1\,000 + 1\,000 = 4\,097\,000$.

**Où se concentrent les paramètres et la mémoire des activations ?**

- **Paramètres** : les 5 convolutions totalisent seulement 2 469 696 paramètres, contre 58 631 144 pour
  les 3 couches linéaires. Les couches entièrement connectées concentrent donc **environ 96 % des poids**,
  la seule Linear1 en représentant à elle seule environ 62 %.
- **Mémoire des activations** : à l'inverse, les couches convolutives et de pooling produisent environ
  2 267 KB sur 2 339 KB, soit **environ 97 % de la mémoire**, et Conv1 seule en occupe 784 KB (un tiers).
  Les couches linéaires ne produisent que des vecteurs de 4 096 ou 1 000 valeurs (36 KB au total en
  comptant la sortie du Flatten).

**Comparaison avec le MLP : le paradoxe**

Le MLP de l'étape 1 ne produit que 256 + 256 + 1 000 = 1 512 activations, soit 1 512 × 4 = 6 048 octets
≈ **5,9 KB par image**, contre **≈ 2 340 KB** pour AlexNet, soit environ 400 fois plus. Pourtant, les deux
réseaux ont un nombre de paramètres du même ordre de grandeur (≈ 40 M contre ≈ 61 M).

Ce paradoxe vient de la nature des deux opérations :
- dans une **couche linéaire**, chaque poids sert une seule fois par image : beaucoup de paramètres,
  mais une sortie minuscule (un vecteur de quelques centaines de valeurs) ;
- dans une **convolution**, un petit filtre (peu de paramètres grâce au **partage de poids**) est appliqué
  à **chaque position** de l'image, et produit une carte de caractéristiques complète par filtre
  (par exemple 64 × 56 × 56 ≈ 200 000 valeurs pour Conv1, avec seulement 23 296 paramètres).

Le nombre de paramètres détermine la taille du modèle à stocker, mais c'est le volume des activations,
qu'il faut conserver pendant le forward pour calculer la backpropagation, qui domine la mémoire GPU à
l'entraînement. Celui-ci est en plus multiplié par la taille du batch (≈ 2 340 KB × 256 ≈ 585 Mo pour
un batch de 256 images dans AlexNet, contre ≈ 1,5 Mo pour le MLP).

### Implémentation d'AlexNet et vérification

Trous complétés : Conv2 en `kernel_size=5, padding=2`, Conv3 à Conv5 en `kernel_size=3, padding=1`,
et première couche linéaire en `nn.Linear(256 * 6 * 6, 4096)`, puisque la sortie de MaxPool3 est de
taille 256 × 6 × 6 = 9 216.

Vérification avec `count_parameters` et un passage d'une image fictive dans la partie convolutive :

```
MLP     : 39,897,320
AlexNet : 61,100,840
Sortie features : (1, 256, 6, 6)
```

Les nombres de paramètres obtenus par PyTorch sont identiques aux calculs théoriques (MLP : 39 897 320 ;
AlexNet : 61 100 840), et la taille de sortie de la partie convolutive (256 × 6 × 6) confirme la chaîne
de dimensions du tableau (227 → 56 → 27 → 27 → 13 → 13 → 6).


## Exercice 3 — Boucle d'entraînement, early stopping et comparaison rapide

Fonction `evaluate` (avec `model.eval()`) et boucle `train_model` (avec `model.train()` à chaque époque,
Adam lr = 1e-4, weight decay = 1e-5, batch 256), complétées par un **early stopping** de patience 5 :

```python
if val_loss < best_val_loss:
    best_val_loss = val_loss
    early_stop_counter = 0
    torch.save(model.state_dict(), f"best_{run_tag}.pth")
else:
    early_stop_counter += 1
    if early_stop_counter >= patience:
        print("Early stopping déclenché !")
        break
```

Le meilleur modèle (plus faible loss de validation) est sauvegardé à chaque amélioration ; l'entraînement
s'arrête si la loss de validation ne s'améliore pas pendant 5 époques consécutives.

Les tests rapides sont lancés via Slurm avec `run_quick.sh` (8 CPU pour le chargement des images, 24 Go de
RAM, compte `csc_8607`, QOS `normal`), le modèle et la taille du sous-ensemble étant passés en arguments :

```bash
sbatch run_quick.sh mlp 20000 10      # job 63231
sbatch run_quick.sh alexnet 20000 10  # job 63232
```

Sous-ensemble : 20 000 images d'entraînement et 5 000 de validation (10 époques chacun).

| Époque | MLP Train Loss | MLP Val Loss | MLP Val Acc | AlexNet Train Loss | AlexNet Val Loss | AlexNet Val Acc |
|--------|------|------|--------|------|------|--------|
| 1      | 7,2025 | 7,0022 | 0,10 % | 6,9080 | 6,9052 | 0,06 % |
| 5      | 6,9057 | 6,9400 | 0,18 % | 6,7084 | 6,7195 | 0,34 % |
| 10     | 6,7933 | 6,8794 | 0,34 % | 6,3064 | 6,3948 | **1,24 %** |

![Courbes TensorBoard MLP vs AlexNet (cyan = AlexNet, gris = MLP, smoothing = 0)](../TP1/image/tb_mlp_vs_alexnet.png)

**1. Rôle de `model.eval()` et `model.train()` vis-à-vis du Dropout**

`model.train()` met le modèle en **mode entraînement** : les couches `nn.Dropout` sont actives et mettent
aléatoirement à zéro 50 % des activations (p = 0,5) à chaque passage, en multipliant les activations
conservées par 1 / (1 − p) = 2 pour garder la même espérance. `model.eval()` met le modèle en **mode
évaluation** : le Dropout est désactivé et laisse passer toutes les activations telles quelles, ce qui rend
la prédiction déterministe et exploite l'ensemble du réseau.

Si l'on oubliait `model.eval()`, l'évaluation se ferait avec la moitié des neurones aléatoirement éteints :
les prédictions seraient **bruitées et non reproductibles** (deux évaluations du même modèle donneraient des
scores différents), et généralement **dégradées**. Les métriques de validation sous-estimeraient la
performance réelle du modèle, et les décisions prises à partir d'elles (early stopping, sauvegarde du
meilleur modèle, choix d'hyperparamètres) seraient faussées.

**2. Valeurs théoriques à l'initialisation et cohérence avec nos premières époques**

Avec 1 000 classes équilibrées, un modèle qui choisit au hasard a une accuracy de 1 / 1 000 = **0,1 %**.
S'il attribue une probabilité uniforme de 1/1 000 à chaque classe, la cross-entropy vaut
$-\ln(1/1000) = \ln(1000) \approx$ **6,908**.

Nos premières époques sont cohérentes avec ces valeurs :
- AlexNet commence exactement à la valeur théorique (train loss 6,9080, accuracy 0,10 % / 0,06 %) ;
- le MLP a une accuracy du même ordre (0,18 % / 0,10 %), mais une loss initiale un peu plus élevée
  (7,20 en train, 7,00 en validation) : ses logits de départ ne sont pas parfaitement égaux et donnent
  des probabilités déjà « confiantes » sur de mauvaises classes, ce que la cross-entropy pénalise davantage
  que la prédiction uniforme. Sa loss redescend vers ln(1000) dès la 2e époque.

**3. Comparaison des courbes : lequel apprend le mieux, lequel sur-apprend le plus vite ?**

**AlexNet apprend nettement mieux.** Ses deux losses baissent régulièrement (val : 6,91 → 6,39) et sa
val accuracy atteint 1,24 % après 10 époques, soit **12 fois le hasard**, avec une progression qui ne
montre pas de signe de ralentissement. Le MLP ne dépasse pas 0,34 % (environ 3 fois le hasard).

**Le MLP montre le plus tôt des signes de sur-apprentissage** : sa loss d'entraînement continue de baisser
régulièrement (7,20 → 6,79), alors que sa loss de validation **plafonne** dès l'époque 3 (autour de
6,94-6,88) et que sa val accuracy stagne et oscille autour de 0,3 %. Le modèle progresse donc sur les
images qu'il voit sans que cela se transfère à de nouvelles images. Pour AlexNet, les deux losses
diminuent ensemble, et la val accuracy dépasse même la train accuracy (effet du Dropout et de
l'augmentation, actifs seulement pendant l'entraînement).

Cela s'explique par l'architecture :
- le MLP consacre 99 % de ses ~40 M de paramètres à relier chaque pixel à chaque neurone, **sans aucun a
  priori spatial** et sans Dropout : avec seulement 20 images par classe en moyenne, il a tendance à
  mémoriser des combinaisons de pixels propres aux images d'entraînement plutôt que des motifs
  généralisables ;
- AlexNet exploite la **localité** et le **partage de poids** des convolutions : ses filtres apprennent des
  motifs (bords, textures) réutilisables partout dans l'image, ce qui généralise beaucoup mieux, et son
  classifieur est régularisé par le **Dropout**.

*Remarque :* sur 10 époques, aucun des deux modèles ne sur-apprend encore fortement (écart final train/val
de la loss d'environ 0,09 pour les deux) : c'est la dynamique des courbes de validation, qui stagnent pour
le MLP et continuent de progresser pour AlexNet, qui distingue les deux modèles.

### Étape 2 — Impact de la profondeur

Variante `AlexNetDeep` : 3 convolutions supplémentaires (256 → 256, 3×3, padding 1, suivies d'un ReLU)
insérées juste après Conv5, avant MaxPool3. La taille spatiale est conservée (13×13), le classifieur est
inchangé. Nombre de paramètres : 61 100 840 + 3 × 590 080 = **62 871 080** (vérifié avec
`count_parameters`). Test rapide dans les mêmes conditions que l'AlexNet standard
(`sbatch run_quick.sh alexnet_deep 20000 10`, job 63252).

| Époque | AlexNet Train Loss | AlexNet Val Loss | AlexNetDeep Train Loss | AlexNetDeep Val Loss |
|--------|--------|--------|--------|--------|
| 1      | 6,9080 | 6,9052 | 6,9081 | 6,9076 |
| 2      | 6,8812 | 6,8763 | 6,9025 | 6,9077 |
| 3      | 6,8167 | 6,8302 | 6,8954 | 6,9109 |
| 5      | 6,7084 | 6,7195 | 6,7962 | 6,8207 |
| 10     | 6,3064 | 6,3948 | 6,5619 | 6,6319 |
| **Val Acc (ép. 10)** | | **1,24 %** | | **0,42 %** |

**Sur-apprentissage ou sous-apprentissage ?**

Il s'agit de **sous-apprentissage (underfitting)**. Pendant les 3 premières époques, le réseau profond
reste bloqué autour de ln(1000) ≈ 6,91, la loss d'un modèle qui prédit au hasard, et sa loss de validation
augmente même légèrement (6,911 à l'époque 3). Surtout, ses **deux** losses, entraînement et validation,
restent hautes : le modèle n'arrive pas à réduire sa propre erreur d'entraînement. Le sur-apprentissage se
traduirait au contraire par une loss d'entraînement qui baisse pendant que celle de validation stagne ou
remonte. Le réseau finit par démarrer à l'époque 4, mais conserve un retard important sur l'AlexNet
standard (val accuracy de 0,42 % contre 1,24 % après 10 époques), alors qu'il a strictement plus de
capacité.

**Explication du point de vue de la propagation du gradient**

Par la règle de la chaîne, le gradient qui atteint une couche est le **produit** des dérivées de toutes les
couches situées au-dessus d'elle. En ajoutant 3 couches, on allonge cette chaîne de multiplications. Si, à
l'initialisation, chaque couche tend à réduire légèrement l'amplitude du signal (facteurs inférieurs à 1,
moitié des activations annulées par les ReLU), le gradient s'**atténue de façon exponentielle** avec la
profondeur : c'est le problème du **gradient évanescent (vanishing gradient)**. Les premières couches
reçoivent alors des gradients très faibles et n'apprennent presque pas ; le réseau passe plusieurs époques
avec un signal d'apprentissage trop faible avant de trouver une direction de descente utile.

Ce réseau ne dispose d'aucun mécanisme pour compenser cet effet : ni normalisation des activations
(Batch Normalization), ni initialisation spécialement adaptée aux ReLU (initialisation de He), ni
connexions résiduelles. C'est précisément pour contourner ce problème que les architectures profondes
modernes comme **ResNet** utilisent des connexions résiduelles, qui offrent au gradient un chemin direct
vers les premières couches.

## Exercice 4 — Entraînement long d'AlexNet sur ImageNet complet

Script `run_imagenet.sh` : celui du sujet, complété par `--account=csc_8607` et `--qos=normal`, exigés par
le cluster. Le modèle et la configuration sont passés en arguments au script Python
(`python -u train_imagenet.py alexnet None 50`, soit `subset_size=None` et `num_epochs=50`), sans modifier
le code. Job `63253`, sur `starfighter-slurm-node-03-1` (GPU NVIDIA L4, 8 CPU, 24 Go de RAM).

**Arrêt du job.** Le job a été interrompu après 2 h 31 min 30 s, au tout début de la 6e époque
(`sacct` : état `FAILED`, code de sortie `0:15`, soit un signal SIGTERM). La mémoire RAM réellement utilisée
(`MaxRSS` = 25 131 348 K ≈ 24 Go) a atteint la limite demandée (`--mem=24G`) : le job a été arrêté pour
dépassement de mémoire. L'explication la plus probable est la croissance progressive de la mémoire des
8 workers du DataLoader, qui dupliquent peu à peu les métadonnées du dataset (1,28 million de chemins d'images).
Les 5 époques complètes obtenues suffisent pour répondre aux questions ; pour un entraînement de 50 époques,
il faudrait augmenter `--mem` ou réduire le nombre de workers.

### Profilage temporel et matériel

**Durée d'une époque complète.** D'après les barres de progression `tqdm` (fichier `.err`), la phase
d'entraînement sur les 1,28 million d'images (5 005 batchs de 256) dure entre **24 min 39 s et 25 min 02 s**
selon les époques (environ 3,4 batchs/s, soit ~860 images/s). La barre de validation étant effacée en fin de
passage (`leave=False`), sa durée a été estimée à partir de la durée totale du job : sur 2 h 31 min 30 s,
5 × ~24 min 45 s d'entraînement laissent environ 27 min pour le démarrage et les 5 validations, soit
**environ 5 min par validation** (50 000 images). Une époque complète (entraînement + validation) dure donc
**environ 30 minutes**.

**Durée de 100 époques sans early stopping.** À cette vitesse, 100 époques prendraient
100 × ~30 min ≈ **50 heures**, soit plus de deux jours de GPU (environ 41 heures pour la seule phase
d'entraînement). C'est bien au-delà de la limite de 4 h demandée ici : un entraînement complet nécessiterait
de reprendre l'entraînement par étapes à partir de checkpoints sauvegardés.

### Analyse de l'entraînement au fil de l'eau

![Courbes TensorBoard d'AlexNet sur ImageNet complet (smoothing = 0)](../TP1/image/tb_alexnet_full.png)

| Époque | Train Loss | Train Acc | Val Loss | Val Acc |
|--------|------------|-----------|----------|---------|
| 1      | 5,6983     | 4,51 %    | 4,7436   | 11,24 % |
| 2      | 4,7201     | 12,24 %   | 4,0831   | 19,16 % |
| 3      | 4,2938     | 17,43 %   | 3,6900   | 24,67 % |
| 4      | 4,0157     | 21,08 %   | 3,4859   | 28,07 % |
| 5      | 3,8225     | 23,79 %   | 3,3035   | **30,97 %** |

Les quatre courbes progressent régulièrement : après 5 époques, AlexNet atteint **31 % d'accuracy en
validation**, soit environ 310 fois le hasard (0,1 %), contre 1,24 % après 10 époques sur le sous-ensemble.

**Écart entre Loss/Train et Loss/Validation : comparaison avec le sous-ensemble**

Sur le sous-ensemble de 20 000 images (exercice 3), la loss de validation restait au-dessus de celle
d'entraînement (écart d'environ +0,09 pour AlexNet à l'époque 10), et pour le MLP elle plafonnait pendant
que la loss d'entraînement continuait de baisser. Sur le dataset complet, on n'observe **aucun
sur-apprentissage** : les deux losses baissent ensemble, et la loss de validation reste même **inférieure**
à celle d'entraînement à chaque époque (3,30 contre 3,82 à l'époque 5).

Le sur-apprentissage est beaucoup plus faible ici car :
- **le volume de données est 64 fois plus grand** : 1,28 million d'images, soit environ 1 280 par classe,
  contre environ 20 par classe dans le sous-ensemble. Le réseau ne peut plus mémoriser les exemples
  individuels et doit apprendre des motifs généraux ;
- **l'augmentation de données** démultiplie encore cette diversité : grâce aux recadrages et retournements
  aléatoires, le modèle ne voit jamais deux fois exactement la même image ;
- on n'en est qu'aux **5 premières époques** : le modèle n'a vu chaque image que 5 fois, ce qui laisse peu
  d'occasions de la mémoriser.

**Observation surprenante : pourquoi la loss de validation est-elle inférieure à la loss d'entraînement ?**

Deux mécanismes, actifs pendant l'entraînement mais désactivés pendant la validation, l'expliquent :
1. **Le Dropout** (p = 0,5 sur les deux premières couches linéaires) : en mode `train()`, la moitié des
   neurones du classifieur sont éteints aléatoirement, ce qui dégrade les prédictions et augmente la loss.
   En mode `eval()`, le réseau utilise tous ses neurones et prédit mieux.
2. **L'augmentation de données** : les images d'entraînement subissent `RandomResizedCrop`, qui peut ne
   garder qu'une petite partie de l'image (parfois sans l'objet entier), avec des proportions déformées, et
   `RandomHorizontalFlip`. Ces exemples sont **plus difficiles** que les images de validation, simplement
   redimensionnées et recadrées au centre (`Resize` + `CenterCrop`), où l'objet est généralement bien visible.

S'y ajoute un effet de mesure : la loss d'entraînement est une **moyenne sur toute l'époque**, calculée
pendant que les poids s'améliorent, tandis que la loss de validation est mesurée **à la fin de l'époque**,
avec le modèle le plus à jour. On note d'ailleurs que l'écart se réduit au fil des époques
(0,95 à l'époque 1, 0,52 à l'époque 5), à mesure que l'apprentissage ralentit.

## Conclusion

Ce TP a permis de passer de la théorie des réseaux convolutifs à un entraînement réel à grande échelle :
- le **calcul des dimensions, des paramètres et de la mémoire** d'AlexNet, vérifié par PyTorch, montre que
  les poids se concentrent dans les couches entièrement connectées (≈ 96 %), alors que la mémoire des
  activations se concentre dans les couches convolutives (≈ 97 %) ;
- sur un petit sous-ensemble (20 000 images), AlexNet apprend nettement mieux que le MLP grâce à la
  localité et au partage de poids des convolutions, et une version plus profonde sans normalisation ni
  connexions résiduelles peine à démarrer (gradient évanescent) ;
- sur ImageNet complet, avec augmentation de données, AlexNet atteint 31 % d'accuracy en validation après
  5 époques, sans sur-apprentissage, mais au prix d'environ 30 minutes par époque : un entraînement complet
  demanderait plusieurs jours de GPU et une gestion attentive des ressources (le job a été arrêté pour
  dépassement de la mémoire RAM réservée).