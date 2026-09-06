# DeepJoin: Learning a Joint Occupancy, Signed Distance, and Normal Field Function for Shape Repair

**Authors:** Nikolas Lamb, Sean Banerjee, Natasha Kholgade Banerjee (Clarkson University)
**Published:** arXiv:2211.12400, November 2022
**Code:** [GitHub](https://github.com/Terascale-All-sensing-Research-Studio/DeepJoin)

---

## 1. Problem Statement

Automated **shape repair** for fractured 3D objects. Given a fractured object mesh, the goal is to generate a high-resolution 3D-printable **restoration shape** that fits precisely into the fractured region to make the object whole again.

### Motivation
- Household objects get damaged (fracturing, denting, part loss)
- Parts may be destroyed, making reassembly impossible
- Manual repair using 3D design tools requires expertise
- Existing automated methods are limited (symmetry-based, require complete proxy, low-res voxels)

---

## 2. Key Insight

A **fractured shape is NOT a partial shape** — it contains *novel geometry* (the exposed fracture surface) not present in the complete shape. This distinguishes shape repair from shape completion.

The approach **deconstructs** a fractured shape into two latent components:
1. A **complete shape** (what the object should look like intact)
2. A **break surface** (separating the fractured part from the restoration part)

---

## 3. Shape Representation Formalism

### Definitions

| Term | Notation | Definition |
|------|----------|------------|
| Complete shape | $C$ | The full, unbroken object |
| Break surface | — | A 2D surface that separates the fractured and restoration regions (blue in diagram) |
| Break shape | $B$ | Set of points on the fractured side of the break surface |
| Break complement | $B'$ | Set of points on the restoration side |
| Fractured shape | $F$ | $C \cap B$ — the remaining part after fracture |
| Restoration shape | $R$ | $C \cap B'$ — the part that needs to be fabricated |
| Fractured surface | — | Surface shared by $F$ and the break surface (green in diagram) |

### CSG Formulation

For a point **x**, three implicit functions are predicted:

| Function | Notation | Description |
|----------|----------|-------------|
| **Occupancy** | $o_S(\mathbf{x}) \in \{0,1\}$ | 1 = inside shape; 0 = outside/boundary |
| **Signed Distance (SDF)** | $s_S(\mathbf{x}) \in \mathbb{R}$ | Negative inside, positive outside |
| **Normal Field (NF)** | $\mathbf{n}_S(\mathbf{x}) \in \mathbb{S}^3$ | Surface normal of the closest point on $S$ |

### Relationship Equations

**Occupancy** (product t-norm relaxation of logical operators):

$$o_F(\mathbf{x}) = o_C(\mathbf{x}) \cdot o_B(\mathbf{x})$$
$$o_R(\mathbf{x}) = o_C(\mathbf{x}) \cdot (1 - o_B(\mathbf{x}))$$

This means: the fractured shape = complete shape *carved out* by the break shape in occupancy space.

**SDF for Fractured Shape:**

$$s_F(\mathbf{x}) = \begin{cases} s_B(\mathbf{x}), & \text{if } o_B(\mathbf{x}) = 0 \text{ or } s_B(\mathbf{x}) > s_C(\mathbf{x}) \\ s_C(\mathbf{x}), & \text{otherwise} \end{cases}$$

**SDF for Restoration Shape:**

$$s_R(\mathbf{x}) = \begin{cases} -s_B(\mathbf{x}), & \text{if } o_B(\mathbf{x}) = 1 \text{ or } -s_B(\mathbf{x}) > s_C(\mathbf{x}) \\ s_C(\mathbf{x}), & \text{otherwise} \end{cases}$$

**NF for Fractured Shape:**

$$\mathbf{n}_F(\mathbf{x}) = \begin{cases} \mathbf{n}_B(\mathbf{x}), & \text{if } o_B(\mathbf{x}) = 0 \text{ or } s_B(\mathbf{x}) > s_C(\mathbf{x}) \\ \mathbf{n}_C(\mathbf{x}), & \text{otherwise} \end{cases}$$

**NF for Restoration Shape:**

$$\mathbf{n}_R(\mathbf{x}) = \begin{cases} -\mathbf{n}_B(\mathbf{x}), & \text{if } o_B(\mathbf{x}) = 1 \text{ or } -s_B(\mathbf{x}) > s_C(\mathbf{x}) \\ \mathbf{n}_C(\mathbf{x}), & \text{otherwise} \end{cases}$$

The NF is negated for the restoration shape because normals at the fracture face point in opposite directions from the break surface.

### Why Three Features?

| Combination | Result |
|-------------|--------|
| SDF only | Cannot learn stable break shape representation → **no restorations predicted** |
| Occupancy only | Low CD (0.099) but only **89.4% non-empty** — frequently fails to converge |
| SDF + NF | Higher CD (0.179); predicts more restorations (96.1%) |
| Occ + SDF | Good CD (0.074), high non-empty rate (98.9%) |
| **Occ + SDF + NF** | **Best CD (0.062)**, high non-empty rate (98.8%) |

The occupancy partitions the space (break vs. complete), enabling the network to treat estimation of the complete and break SDF as **two partial shape completion tasks**. The NF captures surface roughness differences between fractured and intact regions (important for materials like ceramic).

---

## 4. Network Architecture

Uses the **autodecoder** architecture (based on DeepSDF):

- Network $f_C$ for the complete shape, conditioned on latent code $\mathbf{z}_C \in \mathbb{R}^{128}$
- Network $f_B$ for the break shape, conditioned on latent code $\mathbf{z}_B \in \mathbb{R}^{64}$

Each network takes a 3D point **x** and its latent code as input, and outputs $(o, s, \mathbf{n})$ — occupancy, SDF, and NF values.

The outputs for $F$ and $R$ are **computed analytically** from the outputs for $C$ and $B$ using the relationship equations above (no separate networks for $F$/$R$).

---

## 5. Training

### Loss Function

Seven loss terms, summed over all latent codes in the training set:

$$\mathcal{L}_{\text{train}} = \sum_{\mathbf{z}_C, \mathbf{z}_B} \left( \mathcal{L}_{CB} + \mathcal{L}_F + \mathcal{L}_R + \lambda_{\text{reg}} \mathcal{L}_{\text{reg}} \right)$$

**Complete & Break Loss ($\mathcal{L}_{CB}$):** Binary cross-entropy on occupancy + L1 on SDF + L2 on NF, for both $C$ and $B$.

**Fractured Shape Loss ($\mathcal{L}_F$):** BCE on fractured occupancy (from Eq. 1) + piecewise SDF loss + piecewise NF loss. The SDF/NF loss selects between break and complete predictions based on the *predicted* break occupancy and SDF values (Eq. 10-11).

**Restoration Shape Loss ($\mathcal{L}_R$):** BCE on restoration occupancy (from Eq. 2) + piecewise SDF loss (negating break SDF predictions) + piecewise NF loss (Eq. 12-14).

**Regularization:** Laplacian prior on both latent codes: $\mathcal{L}_{\text{reg}} = ||\mathbf{z}_B||_1 + ||\mathbf{z}_C||_1$

**Loss weights:** $\lambda_s = 1.0$, $\lambda_n = 0.1$, $\lambda_{\text{reg}} = 10^{-4}$

**Optimizer:** Adam

---

## 6. Inference

At test time, given a novel fractured shape:

1. Sample occupancy, SDF, and NF points from the fractured shape
2. **Optimize latent codes** $\mathbf{z}_C$, $\mathbf{z}_B$ to minimize $\mathcal{L}_{\text{inf}} = \mathcal{L}_F + \lambda_{\text{reg}} \mathcal{L}_{\text{reg}}$
3. Predict the restoration SDF using Boolean subtraction in SDF space: $s_R(\mathbf{x}) = \max(f_s^C(\mathbf{z}_C, \mathbf{x}), -f_s^B(\mathbf{z}_B, \mathbf{x}))$
4. Extract the restoration mesh via **Marching Cubes** at $256^3$ resolution

The Boolean subtraction formulation at inference time avoids surface artifacts that can occur when estimating break surface occupancy slightly differently from the SDF.

---

## 7. Data & Evaluation

### Datasets
| Dataset | Type | Usage |
|---------|------|-------|
| **ShapeNet** (jars, bottles, mugs, airplanes, chairs, cars, tables, sofas) | Synthetic | Train per-class (8 classes, 24,208 meshes after filtering) |
| **Google Scanned Objects** | Real 3D scans | Train one network on all (1,042 meshes) |
| **QP Cultural Heritage** | Greek pottery style | Test-only on ShapeNet jar network (333 meshes) |
| **Real Fractured Objects** | Physically broken + 3D scanned | Test-only (5 objects) |

### Synthetic Fracture Generation
- Fracture meshes using random geometric primitives (Lamb et al. 2021)
- 15 attempts per mesh; discard if <5% or >20% of vertices removed
- Bottles/jars/mugs fractured 3x/3x/10x (small classes); others 1x
- Break surfaces fitted with thin-plate splines (TPS)

### Metrics
| Metric | Description |
|--------|-------------|
| **Chamfer Distance (CD)** | Overall accuracy of predicted restoration vs. ground truth |
| **Normal Consistency (NC)** | How well surface normals match ground truth |
| **Non-Fractured Region Error (NFRE)** | % of non-fractured surface points that have a spurious neighbor on the predicted restoration — measures surface artifacts |
| **Non-Empty % (NE%)** | Percentage of predictions that produce a non-empty mesh |

---

## 8. Results

### Quantitative (ShapeNet, mean over 8 classes)

| Method | CD ↓ | NC ↑ | NFRE ↓ | NE% ↑ |
|--------|------|------|--------|------|
| DeepSDF + subtraction | 0.072 | 0.583 | 0.181 | 100% |
| ONet + subtraction | 0.141 | 0.423 | 0.634 | 100% |
| ESSC + subtraction | 0.115 | 0.289 | 0.152 | 100% |
| **DeepJoin (Occ+SDF+NF)** | **0.062** | **0.631** | **0.038** | 98.8% |

### Key Findings

1. **DeepJoin outperforms all baselines** on CD, NC, and NFRE
2. DeepSDF has good CD but exhibits **surface artifacts** on the non-fractured region (NFRE = 0.181)
3. ONet shows **massive artifacts** (NFRE = 0.634) covering most of the fractured surface
4. ESSC restorations are **too coarse** (32³ voxels) and don't join precisely to the fractured shape
5. Subtraction-based approaches produce artifacts because slight mismatches between the completed shape and the input fractured shape create spurious geometry
6. DeepJoin generates **closely-joining restorations** without surface artifacts
7. Works on **asymmetric objects** and objects with symmetric fractures (unlike symmetry-based methods)
8. Generalizes to:
   - **Google Scanned Objects** (CD = 0.117) — real 3D scans of household items
   - **QP Cultural Heritage** (CD = 0.144) — ancient Greek pottery, never seen during training
   - **Real fractured objects** — 3D printed repairs for a candlestick and mug shown to work physically

---

## 9. Limitations

1. **1.2% failure rate** — break surface predicted away from actual fracture; fallback to subtraction-based restoration possible since complete shape is also predicted
2. **Concave breaks** — TPS-based break surface representation cannot model concave fracture surfaces
3. **Small restorations** — may predict undersized or mislocated restorations for very small fracture regions
4. **Single-component fractures only** — cannot handle multi-fracture assembly

---

## 10. Architecture Summary

```
Input: Fractured Shape F
        │
        ▼
┌───────────────────────────────────────┐
│  Joint Autodecoder (one per shape)    │
│  ┌─────────────────┐ ┌──────────────┐ │
│  │ Complete Network │ │Break Network │ │
│  │    f_C(z_C, x)   │ │ f_B(z_B, x)  │ │
│  │  → o_C, s_C, n_C │ │ → o_B,s_B,n_B│ │
│  └────────┬─────────┘ └──────┬───────┘ │
│           │                  │         │
│           └────┬─────────────┘         │
│                ▼                       │
│   CSG-based analytical composition    │
│   o_F, s_F, n_F  │  o_R, s_R, n_R    │
└───────────────────────────────────────┘
        │
        ▼
  Optimization over z_C, z_B
        │
        ▼
  Restoration SDF via Boolean subtraction
  s_R(x) = max(s_C(x), -s_B(x))
        │
        ▼
  Marching Cubes @ 256³ → Restoration Mesh
```
