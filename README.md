# 📚 FICHE DE RÉVISION - TP5 MODÈLES DE DIFFUSION

## 🎯 PARTIE 1 : BUT ET CONCEPT DU TP

### Objectif Principal

Le but de ce TP est de comprendre les **modèles de diffusion probabilistes** (DDPM - Denoising Diffusion Probabilistic Models) pour générer des images réalistes.

### Le Problème

**Question** : Comment générer une image réaliste **depuis du bruit pur** ?

**Exemple** : Générer un visage depuis du bruit TV → 👤

### Solution : Modèles de Diffusion

**2 processus complémentaires** :

1. **Forward Diffusion (Ajout de bruit)** : Image propre → Bruit pur (t=0 à T)
2. **Reverse Diffusion (Débruitage)** : Bruit pur → Image propre (t=T à 0)

**Analogie** :
- **Forward** : Verser de l'encre dans l'eau claire (processus naturel, irréversible)
- **Reverse** : Retirer l'encre petit à petit pour retrouver l'eau claire (appris par le réseau)

### Idée Centrale ⚠️ CRUCIAL

**L'apprentissage ne se fait QUE sur le forward** (bruitage), mais le but est d'**inverser ce processus** pour générer.

**Processus** :
1. On apprend à **prédire le bruit** ajouté à chaque étape
2. En prédisant le bruit, on peut le **soustraire** pour débruiter
3. En répétant 500 fois, on transforme du bruit pur en image

---

## 🔬 PARTIE 2 : FORWARD DIFFUSION (Théorie)

### Principe

On **ajoute progressivement du bruit gaussien** à une image propre en T étapes (typiquement T=500 ou 1000).

### Formule Récursive

À chaque step $t$, on applique :

$$x_t = \sqrt{1 - \beta_t} \cdot x_{t-1} + \sqrt{\beta_t} \cdot \epsilon$$

Où :
- $x_t$ = Image bruitée au step $t$
- $\beta_t$ = Variance du bruit (augmente avec $t$)
- $\epsilon \sim \mathcal{N}(0, I)$ = Bruit gaussien standard

**Propriétés** :
- $\beta_t$ petit au début (bruit léger)
- $\beta_t$ grand à la fin (bruit fort)
- $\beta_t \in [0.0001, 0.02]$ typiquement

### Variables Auxiliaires

Pour simplifier les calculs, on définit :

$$\alpha_t = 1 - \beta_t$$

$$\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s = \alpha_1 \cdot \alpha_2 \cdot ... \cdot \alpha_t$$

$\bar{\alpha}_t$ est le **produit cumulé** des $\alpha$ : il diminue de 1 vers 0 quand $t$ augmente.

### Formule Fermée (Astuce DDPM) ⚠️ TRÈS IMPORTANT

Au lieu de boucler sur tous les steps $1 \rightarrow 2 \rightarrow ... \rightarrow t$, on peut **sauter directement** à $t$ :

$$x_t = \sqrt{\bar{\alpha}_t} \cdot x_0 + \sqrt{1 - \bar{\alpha}_t} \cdot \epsilon$$

**Pourquoi cette formule est cruciale ?**
- Entraînement **beaucoup plus rapide** (pas besoin de 500 étapes)
- On peut bruiter une image à n'importe quel step $t$ en 1 seule opération
- C'est **l'astuce clé** des DDPM

### Code du Forward

```python
# Paramètres
beta_min = 0.0001
beta_max = 0.02
t_max = 500

# Variance croissante linéairement
beta_t_vec = np.linspace(beta_min, beta_max, t_max)
alpha_t_vec = 1 - beta_t_vec

# Produit cumulé
alpha_bar_t_vec = np.cumprod(alpha_t_vec)  # [α₁, α₁α₂, α₁α₂α₃, ...]

# Bruitage direct à n'importe quel step t
t = 250  # Step intermédiaire
alpha_bar_t = alpha_bar_t_vec[t]
eps = torch.randn_like(img)
noisy_img = torch.sqrt(alpha_bar_t) * img + torch.sqrt(1 - alpha_bar_t) * eps
```

### Exemple Concret

**Image initiale** : $x_0 = [0.8, 0.5, 0.2]$ (3 pixels RGB normalisés)

**Step t=0** (pas de bruit) :
```
ᾱ₀ = 1.0
x₀ = √1.0 × [0.8, 0.5, 0.2] + √0.0 × ε = [0.8, 0.5, 0.2]
```

**Step t=250** (bruit moyen, ~50% du processus) :
```
ᾱ₂₅₀ ≈ 0.3
ε = [0.5, -0.2, 0.8]
x₂₅₀ = √0.3 × [0.8, 0.5, 0.2] + √0.7 × [0.5, -0.2, 0.8]
    = [0.44, 0.27, 0.11] + [0.42, -0.17, 0.67]
    = [0.86, 0.10, 0.78]  ← Mélange signal + bruit
```

**Step t=500** (bruit pur, fin du processus) :
```
ᾱ₅₀₀ ≈ 0.0
x₅₀₀ ≈ √0.0 × x₀ + √1.0 × ε ≈ ε  ← Presque que du bruit gaussien
```

### Visualisation du Processus

```
t=0              t=250            t=500
x₀ (propre)      x₂₅₀ (bruité)    x₅₀₀ (bruit pur)
   👤       →         👤?      →         📺
  Claire           Floue            Neige TV
100% signal      30% signal       0% signal
0% bruit         70% bruit        100% bruit
```

### Interprétation Probabiliste

Le forward diffusion définit une **chaîne de Markov** :

$$q(x_t | x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t} x_{t-1}, \beta_t I)$$

Chaque étape est une **gaussienne** centrée sur $x_{t-1}$ légèrement bruité.

---

## 🧠 PARTIE 3 : ENTRAÎNEMENT DU MODÈLE

### Objectif

Apprendre un réseau $\epsilon_\theta(x_t, t)$ qui **prédit le bruit $\epsilon$** ajouté à l'image au step $t$.

**Notation** :
- $\epsilon$ = bruit réel ajouté
- $\epsilon_\theta(x_t, t)$ = bruit prédit par le réseau

### Algorithme d'Entraînement

```
Pour chaque image x₀ dans le dataset :
    1. Choisir un step aléatoire t ~ Uniform(1, T)
    2. Générer du bruit ε ~ N(0, I)
    3. Créer image bruitée : xₜ = √ᾱₜ·x₀ + √(1-ᾱₜ)·ε
    4. Prédire le bruit : ε̂ = εθ(xₜ, t)
    5. Calculer loss : L = ||ε̂ - ε||²
    6. Backprop et mise à jour des poids
```

**Points clés** :
- On **n'utilise pas** toutes les étapes à chaque fois
- On sample **aléatoirement** un $t$ différent par batch
- Le réseau apprend à débruiter à **tous les niveaux** simultanément

### Code d'Entraînement

```python
for epoch in range(epochs):
    for image in dataloader:
        img = image.to(device)  # (B, 3, 128, 128)
        
        # 1. Step aléatoire pour chaque image du batch
        t = np.random.randint(0, t_max, size=(batch_size,))
        
        # 2. Bruit gaussien
        eps = torch.randn(img.size(), device=device)
        
        # 3. Image bruitée (formule fermée)
        alpha_bar_t = alpha_bar_t_vec[t]  # Shape: (B,)
        alpha_bar_t = torch.from_numpy(alpha_bar_t).view(B, 1, 1, 1).float()
        noisy_img = torch.sqrt(alpha_bar_t) * img + torch.sqrt(1-alpha_bar_t) * eps
        
        # 4. Prédiction du bruit
        t_tensor = torch.tensor(t, dtype=torch.float32, device=device)
        predicted_noise = model(noisy_img, t_tensor)
        
        # 5. Loss (MSE entre bruit prédit et bruit réel)
        loss = F.mse_loss(predicted_noise, eps)
        
        # 6. Backprop
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### Pourquoi Prédire le Bruit ? ⚠️ QUESTION D'EXAMEN

**Alternatives possibles** :
1. Prédire directement $x_0$ (l'image propre)
2. Prédire $x_{t-1}$ (l'image un peu moins bruitée)
3. Prédire $\epsilon$ (le bruit ajouté) ✅

**Pourquoi prédire le bruit est meilleur ?**

1. **Statistiques stables** :
   - Le bruit $\epsilon$ est toujours $\mathcal{N}(0, I)$ (moyenne 0, variance 1)
   - L'image $x_0$ a des statistiques complexes et variables

2. **Apprentissage plus facile** :
   - Centré sur 0 → gradients plus stables
   - Pas de dépendance à la distribution des images

3. **Équivalence mathématique** :
   - Prédire $\epsilon$ permet de reconstruire $x_0$ : $x_0 = \frac{x_t - \sqrt{1-\bar{\alpha}_t} \epsilon}{\sqrt{\bar{\alpha}_t}}$

### Détail du Reshape

```python
alpha_bar_t = torch.from_numpy(alpha_bar_t).view(B, 1, 1, 1).float()
```

**Pourquoi `.view(B, 1, 1, 1)` ?**

Pour le **broadcasting** avec l'image $(B, 3, H, W)$ :
- $(B,)$ → $(B, 1, 1, 1)$ permet de multiplier chaque image du batch par son propre $\bar{\alpha}_t$

**Exemple** :
```python
# Batch de 2 images
alpha_bar_t = [0.5, 0.3]  # Shape: (2,)
alpha_bar_t = [[[[0.5]]], [[[0.3]]]]  # Shape: (2, 1, 1, 1)

# Multiplie image 0 par 0.5, image 1 par 0.3
noisy_img = alpha_bar_t * img  # Broadcasting automatique
```

---

## 🎨 PARTIE 4 : GÉNÉRATION (Reverse Diffusion)

### ⚠️ LA PARTIE CRUCIALE (Souvent manquante dans les implémentations)

Le **sampling** (génération d'images) est le processus **inverse** du forward diffusion.

### Algorithme de Sampling

```
Départ : x_T ~ N(0, I)  (bruit gaussien pur)

Pour t = T, T-1, T-2, ..., 1 :
    1. Prédire le bruit : ε̂ = εθ(xₜ, t)
    2. Calculer la moyenne : μₜ₋₁ = (xₜ - (1-αₜ)/√(1-ᾱₜ) · ε̂) / √αₜ
    3. Calculer la variance : σₜ = √(βₜ · (1-ᾱₜ₋₁)/(1-ᾱₜ))
    4. Ajouter du bruit stochastique : xₜ₋₁ = μₜ₋₁ + σₜ·z  (z ~ N(0,I))

Résultat final : x₀ (image générée)
```

### Code Complet de Génération

```python
def generate_image(model, t_max, alpha_t_vec, alpha_bar_t_vec, device):
    """
    Génère une image depuis du bruit pur.
    
    Args:
        model: Réseau entraîné (UNet)
        t_max: Nombre de steps (500)
        alpha_t_vec: Vecteur des αₜ
        alpha_bar_t_vec: Vecteur des ᾱₜ (produit cumulé)
        device: 'cuda' ou 'cpu'
    
    Returns:
        Image générée (1, 3, H, W)
    """
    model.eval()
    
    # ========== ÉTAPE 1 : Départ avec bruit pur ==========
    x_t = torch.randn((1, 3, 128, 128), device=device)
    
    with torch.no_grad():
        # ========== ÉTAPE 2 : Boucle de débruitage inverse ==========
        for t in reversed(range(t_max)):  # 499 → 498 → ... → 1 → 0
            
            # Paramètres pour le step t
            alpha_t = alpha_t_vec[t]
            alpha_bar_t = alpha_bar_t_vec[t]
            
            # ========== ÉTAPE 3 : Prédire le bruit ==========
            t_tensor = torch.tensor([t], dtype=torch.float32, device=device)
            predicted_noise = model(x_t, t_tensor)
            
            # ========== ÉTAPE 4 : Calculer la moyenne de p(x_{t-1} | x_t) ==========
            # Formule : μ = (1/√αₜ) × (xₜ - ((1-αₜ)/√(1-ᾱₜ)) × ε̂)
            coef1 = 1 / torch.sqrt(torch.tensor(alpha_t, device=device))
            coef2 = (1 - alpha_t) / torch.sqrt(torch.tensor(1 - alpha_bar_t, device=device))
            mean = coef1 * (x_t - coef2 * predicted_noise)
            
            # ========== ÉTAPE 5 : Ajouter du bruit stochastique ==========
            if t > 0:  # Pas de bruit à la dernière étape (t=0)
                # Calculer σₜ
                alpha_bar_t_prev = alpha_bar_t_vec[t-1] if t > 0 else 1.0
                beta_t = 1 - alpha_t
                sigma_t = torch.sqrt(
                    beta_t * (1 - alpha_bar_t_prev) / (1 - alpha_bar_t)
                )
                
                # Générer bruit z ~ N(0, I)
                z = torch.randn_like(x_t)
                
                # Mise à jour stochastique
                x_t = mean + sigma_t * z
            else:
                # À t=0, pas de bruit ajouté
                x_t = mean
    
    # ========== ÉTAPE 6 : Retourner l'image générée ==========
    return x_t


# ========== Utilisation ==========
# Préparer les paramètres
alpha_t_vec = 1 - np.linspace(0.0001, 0.02, t_max)
alpha_bar_t_vec = np.cumprod(alpha_t_vec)

# Générer une image
generated_img = generate_image(model, t_max, alpha_t_vec, alpha_bar_t_vec, device)

# Dénormaliser pour affichage [-1,1] → [0,1]
img_display = (generated_img[0].cpu() + 1.0) / 2.0
img_display = torch.clamp(img_display, 0, 1)

# Afficher
plt.imshow(img_display.permute(1, 2, 0).numpy())
plt.axis('off')
plt.title('Image générée par diffusion')
plt.show()
```

### Explication Ligne par Ligne

#### ÉTAPE 1 : Départ avec Bruit Pur

```python
x_t = torch.randn((1, 3, 128, 128), device=device)
```

**Analogie** : On démarre avec une TV qui affiche de la neige aléatoire 📺

**Shape** : (1, 3, 128, 128) = 1 image, 3 canaux RGB, 128×128 pixels

#### ÉTAPE 2 : Boucle Inverse

```python
for t in reversed(range(t_max)):  # 499 → 498 → ... → 0
```

On parcourt **à l'envers** : du bruit pur ($t=499$) vers l'image propre ($t=0$).

**Pourquoi à l'envers ?** Car on veut **inverser** le processus de bruitage.

#### ÉTAPE 3 : Prédiction du Bruit

```python
predicted_noise = model(x_t, torch.tensor([t]))
```

Le réseau regarde $x_t$ (image bruitée actuelle) et le step $t$, puis prédit : "Le bruit présent dans cette image ressemble à $\hat{\epsilon}$".

#### ÉTAPE 4 : Calcul de la Moyenne

```python
mean = coef1 * (x_t - coef2 * predicted_noise)
```

**Formule dérivée du théorème de Bayes** :

$$\mu_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}} \epsilon_\theta(x_t, t) \right)$$

**Interprétation** : "Si je retire le bruit prédit de $x_t$, je devrais obtenir une version un peu moins bruitée $x_{t-1}$".

**Pourquoi cette formule ?**
- Provient de la manipulation de la formule forward : $x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1-\bar{\alpha}_t} \epsilon$
- On isole $x_0$, puis on l'utilise pour estimer $x_{t-1}$

#### ÉTAPE 5 : Ajout de Bruit Stochastique

```python
if t > 0:
    sigma_t = sqrt(...)
    z = torch.randn_like(x_t)
    x_t = mean + sigma_t * z
```

**⚠️ QUESTION D'EXAMEN** : Pourquoi ajouter du bruit alors qu'on débruite ?

**Réponse** : Pour maintenir une **distribution probabiliste correcte**.

**3 raisons** :

1. **Diversité** : Sans bruit, le processus devient déterministe → toujours la même image
2. **Distribution correcte** : La formule mathématique exacte de $p(x_{t-1}|x_t)$ inclut une composante stochastique
3. **Éviter mode collapse** : Permet de générer des images variées

**Analogie** : Marcher en reculant avec de petits pas aléatoires pour revenir au point de départ. Sans les pas aléatoires, on suivrait toujours exactement le même chemin.

**Variance $\sigma_t$** :

$$\sigma_t = \sqrt{\frac{\beta_t (1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t}}$$

Cette formule garantit que la variance totale reste cohérente.

**Note** : À $t=0$ (dernière étape), on n'ajoute **pas de bruit** car on veut l'image finale déterministe.

---

## 🔧 PARTIE 5 : ARCHITECTURE UNET

### Pourquoi UNet pour la Diffusion ?

**3 raisons principales** :

1. **Skip connections** : Préservent les détails de l'image pendant l'encodage/décodage
2. **Multi-résolution** : Capturent les structures à différentes échelles (textures fines + formes globales)
3. **Time embedding** : Peut intégrer l'information du timestep $t$ à tous les niveaux

### Structure du UNet

```python
class UNetModel(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, model_channels=128, ...):
        super().__init__()
        
        # ========== TIME EMBEDDING ==========
        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            nn.Linear(model_channels, time_embed_dim),
            nn.SiLU(),  # Swish activation
            nn.Linear(time_embed_dim, time_embed_dim)
        )
        
        # ========== ENCODEUR (downsampling) ==========
        self.input_blocks = nn.ModuleList([
            TimestepEmbedSequential(
                nn.Conv2d(in_channels, model_channels, 3, padding=1)
            ),
            # ... plus de blocs résidentiels + downsampling
        ])
        
        # ========== BOTTLENECK ==========
        self.middle_block = TimestepEmbedSequential(
            ResBlock(model_channels, time_embed_dim),
            AttentionBlock(model_channels),
            ResBlock(model_channels, time_embed_dim)
        )
        
        # ========== DÉCODEUR (upsampling) ==========
        self.output_blocks = nn.ModuleList([
            # ... blocs résidentiels + upsampling + skips
        ])
        
        # ========== COUCHE DE SORTIE ==========
        self.out = nn.Sequential(
            nn.GroupNorm(32, model_channels),
            nn.SiLU(),
            nn.Conv2d(model_channels, out_channels, 3, padding=1)
        )
    
    def forward(self, x, timesteps):
        # ========== 1. TIME EMBEDDING ==========
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))
        
        # ========== 2. ENCODEUR ==========
        hs = []  # Stocke les features pour les skip connections
        for module in self.input_blocks:
            x = module(x, emb)  # ⚠️ Conditionné sur le timestep
            hs.append(x)
        
        # ========== 3. BOTTLENECK ==========
        x = self.middle_block(x, emb)
        
        # ========== 4. DÉCODEUR avec SKIPS ==========
        for module in self.output_blocks:
            x = torch.cat([x, hs.pop()], dim=1)  # Skip connection
            x = module(x, emb)
        
        # ========== 5. SORTIE ==========
        return self.out(x)  # Prédiction du bruit
```

### Time Embedding (Sinusoidal) ⚠️ IMPORTANT

**Problème** : Comment indiquer au réseau "tu es au step $t=250$" ?

**Solution** : Sinusoidal positional embedding (inspiré des Transformers).

```python
def timestep_embedding(timesteps, dim, max_period=10000):
    """
    Crée un embedding unique pour chaque timestep.
    
    Args:
        timesteps: Tensor (B,) avec les steps
        dim: Dimension de l'embedding (128, 256, etc.)
        max_period: Fréquence maximale
    
    Returns:
        Embedding (B, dim)
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float32) / half
    ).to(timesteps.device)
    
    args = timesteps[:, None].float() * freqs[None, :]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    
    return embedding

# Exemple d'utilisation
t = torch.tensor([0, 100, 250, 499])
emb = timestep_embedding(t, dim=128)  # (4, 128)

# Chaque step a un vecteur unique :
# t=0   → [cos(0·freq₁), ..., sin(0·freqₙ)]
# t=100 → [cos(100·freq₁), ..., sin(100·freqₙ)]
# etc.
```

**Pourquoi sinusoïdal ?**

1. **Unique** : Chaque $t$ a un embedding différent
2. **Lisse** : Les steps proches ont des embeddings similaires
3. **Généralisable** : Peut s'étendre à des $t$ non vus pendant l'entraînement

**Analogie** : C'est comme donner une "carte d'identité" unique à chaque step que le réseau peut lire.

### ResBlock avec Time Embedding

```python
class ResBlock(nn.Module):
    def __init__(self, channels, emb_channels):
        super().__init__()
        self.in_layers = nn.Sequential(
            nn.GroupNorm(32, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1)
        )
        
        # Projection du time embedding
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, channels)
        )
        
        self.out_layers = nn.Sequential(
            nn.GroupNorm(32, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1)
        )
    
    def forward(self, x, emb):
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb)[:, :, None, None]  # (B, C, 1, 1)
        h = h + emb_out  # Ajoute l'info temporelle
        h = self.out_layers(h)
        return x + h  # Connexion résiduelle
```

**Point clé** : Le time embedding est **ajouté** aux features à chaque niveau du réseau.

---

## 📊 PARTIE 6 : RÉSULTATS ET COMPARAISON

### Paramètres Typiques du TP

| Paramètre | Valeur |
|-----------|--------|
| **Image size** | 128×128 |
| **Timesteps (T)** | 500 ou 1000 |
| **Batch size** | 8 ou 16 |
| **Learning rate** | 1e-4 |
| **Optimizer** | Adam (β₁=0.9, β₂=0.999) |
| **Loss** | MSE (Mean Squared Error) |
| **Dataset** | Visages (CelebA), CIFAR-10, etc. |
| **β schedule** | Linéaire [0.0001, 0.02] |

### Résultats Attendus

**Training loss** :
- Décroissance progressive sur plusieurs epochs
- Converge vers ~0.01-0.05
- Oscillations normales dues au sampling aléatoire de $t$

**Images générées** :
- Visages réalistes après 500 steps de débruitage
- Détails cohérents (yeux, nez, bouche)
- Variété importante (chaque génération différente)

**Temps de génération** :
- ~10-20 secondes par image (500 forward passes sur GPU)
- Beaucoup plus lent que les GANs (1 forward pass)

### Courbe d'Apprentissage

```
Loss
  |
0.5|     ╲
    |      ╲___
0.1 |         ╲____
    |              ╲_____
0.05|___________________╲_______
    |__________________________|
    0    10k   20k   30k   40k  Steps
```

---

## 🎓 POINTS CLÉS POUR L'EXAMEN

### Questions de Compréhension Probables

**1. Qu'est-ce qu'un modèle de diffusion ?**
- Modèle génératif qui apprend à **inverser un processus de bruitage progressif**
- 2 phases : Forward (bruitage) et Reverse (débruitage appris)

**2. Différence entre Forward et Reverse diffusion ?**
- **Forward** : Bruitage progressif, équation fermée $x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1-\bar{\alpha}_t} \epsilon$
- **Reverse** : Débruitage progressif, appris par un réseau neuronal

**3. Pourquoi prédire le bruit et pas l'image ?** ⚠️ CRUCIAL
- **Statistiques stables** : Bruit toujours $\mathcal{N}(0,I)$ (centré, variance 1)
- **Apprentissage plus facile** : Pas de dépendance aux statistiques complexes des images
- **Équivalence mathématique** : On peut retrouver $x_0$ à partir de $\epsilon$

**4. Formule fermée du forward : pourquoi importante ?**
- Permet de bruiter directement à n'importe quel step $t$ sans boucler
- Entraînement **beaucoup plus rapide**
- $x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1-\bar{\alpha}_t} \epsilon$

**5. Rôle du time embedding ?**
- Permet au réseau de **s'adapter** au niveau de bruit actuel
- Chaque step $t$ a une "signature" unique (sinusoidal embedding)
- Intégré à tous les niveaux du UNet

**6. Pourquoi ajouter du bruit pendant le sampling ?** ⚠️ QUESTION PIÈGE
- Maintenir une **distribution probabiliste correcte**
- Éviter le **mode collapse** (diversité des générations)
- Composante stochastique nécessaire dans $p(x_{t-1}|x_t)$
- Exception : pas de bruit à $t=0$ (image finale)

**7. Quelle est la différence avec les GANs ?**
- **Diffusion** : Processus itératif (500+ steps), stable, diversité garantie
- **GANs** : 1 seul forward pass, plus rapide mais instable (mode collapse)

**8. Limites des modèles de diffusion ?**
- **Lent** : 500+ forward passes par image
- **Coûteux** : Beaucoup de calculs pour générer
- Solutions : DDIM (sampling accéléré), Latent Diffusion

**9. Rôle de $\alpha_t$ et $\bar{\alpha}_t$ ?**
- $\alpha_t = 1 - \beta_t$ : "Part du signal conservé" à chaque step
- $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$ : "Part du signal conservé" cumulée jusqu'au step $t$
- $\bar{\alpha}_t$ diminue de 1 vers 0

**10. Pourquoi UNet pour la diffusion ?**
- **Skip connections** : Préserve les détails fins
- **Multi-résolution** : Capture structures à différentes échelles
- **Conditionnement temporel** : Time embedding intégré partout

### Blocs de Code à Maîtriser

**1. Forward diffusion (bruitage)** :
```python
alpha_bar_t = alpha_bar_t_vec[t]
eps = torch.randn_like(img)
noisy_img = torch.sqrt(alpha_bar_t) * img + torch.sqrt(1-alpha_bar_t) * eps
```

**2. Entraînement** :
```python
t = np.random.randint(0, t_max, size=(B,))
eps = torch.randn_like(img)
noisy_img = forward_diffusion(img, t, alpha_bar_t_vec)
predicted_noise = model(noisy_img, t)
loss = F.mse_loss(predicted_noise, eps)
```

**3. Reverse diffusion (génération)** :
```python
x_t = torch.randn((1, 3, H, W))
for t in reversed(range(T)):
    predicted_noise = model(x_t, t)
    mean = (x_t - coef * predicted_noise) / sqrt(alpha_t)
    if t > 0:
        x_t = mean + sigma_t * torch.randn_like(x_t)
    else:
        x_t = mean
```

**4. Time embedding** :
```python
freqs = torch.exp(-math.log(10000) * torch.arange(0, dim//2) / (dim//2))
args = timesteps[:, None] * freqs[None, :]
emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
```

### Formules Importantes

**Forward diffusion (formule fermée)** :

$x_t = \sqrt{\bar{\alpha}_t} \cdot x_0 + \sqrt{1 - \bar{\alpha}_t} \cdot \epsilon$

Où $\bar{\alpha}_t = \prod_{s=1}^{t} (1 - \beta_s)$

**Loss d'entraînement** :

$L = \mathbb{E}_{t, x_0, \epsilon} \left[ ||\epsilon - \epsilon_\theta(x_t, t)||^2 \right]$

**Reverse diffusion (sampling)** :

$x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}} \epsilon_\theta(x_t, t) \right) + \sigma_t z$

Où $\sigma_t = \sqrt{\frac{\beta_t (1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t}}$ et $z \sim \mathcal{N}(0, I)$

**Distribution conditionnelle** :

$q(x_t | x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t} x_{t-1}, \beta_t I)$

---

## 📋 RÉSUMÉ RAPIDE

### Pipeline Complet des Modèles de Diffusion

```
ENTRAÎNEMENT :
Image propre x₀
    ↓
Sample t ~ Uniform(1, T)
    ↓
Bruitage : xₜ = √ᾱₜ·x₀ + √(1-ᾱₜ)·ε
    ↓
Prédiction : ε̂ = UNet(xₜ, t)
    ↓
Loss : ||ε̂ - ε||²
    ↓
Backprop

GÉNÉRATION :
Bruit pur x_T ~ N(0,I)
    ↓
Pour t = T → 0 :
    Prédire ε̂ = UNet(xₜ, t)
    Calculer μₜ₋₁
    Ajouter bruit : xₜ₋₁ = μₜ₋₁ + σₜ·z
    ↓
Image générée x₀
```

### Évolution de $\bar{\alpha}_t$

```
t=0         t=250       t=500
ᾱ=1.0       ᾱ≈0.3       ᾱ≈0.0
100% signal  30% signal   0% signal
0% bruit    70% bruit   100% bruit
```

### Comparaison avec les TPs Précédents

| Aspect | TP1 (Neural Prior) | TP2 (Style Transfer) | TP3 (SE Block) | TP4 (PointNet) | TP5 (Diffusion) |
|--------|-------------------|---------------------|----------------|----------------|-----------------|
| **Type** | Reconstruction | Style transfer | Classification | Classification 3D | Génération |
| **Données** | 1 image | 2 images | CIFAR-10 | Nuages 3D | Dataset visages |
| **Mécanisme** | Prior implicite | Gram matrix | Attention canaux | MaxPool + T-Net | Forward + Reverse |
| **Optimisé** | Poids réseau | Pixels | Poids | Poids | Poids |
| **Output** | Image reconstruite | Image stylisée | Classe | Classe 3D | Image générée |
| **Innovation** | UNet from scratch | VGG features | SE Block | Invariance ordre | Processus stochastique |

---

## 💡 ASTUCES POUR L'EXAMEN

### Concepts Fondamentaux à Retenir

1. **Formule fermée** = clé de l'efficacité DDPM
2. **Prédire le bruit** > Prédire l'image
3. **Time embedding** = identité de chaque step
4. **Bruit stochastique** nécessaire pendant sampling (sauf t=0)
5. **$\bar{\alpha}_t$** diminue de 1 vers 0 (signal → bruit)

### Pièges à Éviter

❌ **"On enlève tout le bruit d'un coup"** → Non, c'est progressif (500 steps)  
❌ **"Pas besoin de bruit pendant le sampling"** → Si, pour la diversité  
❌ **"On entraîne sur toute la séquence"** → Non, on sample un $t$ aléatoire  
❌ **"Les diffusion models sont plus rapides que les GANs"** → Non, plus lents  
❌ **"$\alpha_t$ et $\bar{\alpha}_t$ sont pareils"** → Non, $\bar{\alpha}_t$ est le produit cumulé

### Schéma Mental

**Forward** : Image → + Bruit → + Bruit → ... → Bruit pur  
**Reverse** : Bruit pur → - Bruit → - Bruit → ... → Image

**Apprentissage** : Le réseau apprend **UNIQUEMENT** à prédire le bruit à chaque step  
**Génération** : On utilise cette prédiction pour **retirer** progressivement le bruit

---

**Voilà ! Tu as maintenant une compréhension complète du TP5 - Modèles de Diffusion** 🎉

**Résumé en 3 mots** : **Bruit → Réseau → Image** !

**Points essentiels** :
- ✅ Forward : formule fermée $x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1-\bar{\alpha}_t} \epsilon$
- ✅ Loss : $||\epsilon - \epsilon_\theta(x_t, t)||^2$
- ✅ Reverse : boucle de 500 steps avec prédiction + débruitage
- ✅ Time embedding : sinusoidal pour chaque step
- ✅ Bruit stochastique nécessaire (sauf à t=0)

**N'oublie pas d'implémenter la boucle de génération complète !** 🚀
