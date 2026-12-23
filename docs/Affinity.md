Beskeder
Indlæser …

12.05
Nikolaj
# How affinity gradients flow through Boltz-2 from a relaxed molecule

## 1. What we are doing

We use a frozen Boltz-2 model as a differentiable scoring function.

The input we change is a relaxed molecular graph: probability distributions over atom identities, formal charges and bond types. The protein context and the three-dimensional reference pose remain fixed during an optimization step.

We compute Boltz-2’s affinity outputs, turn those outputs into a loss, and differentiate that loss back to the molecular probabilities.

There is no VAE in this explanation. We treat the molecular distributions as being controlled directly by optimizable logits.

The essential computation is:

$$
\text{molecular logits}
\rightarrow
\text{molecular probabilities}
\rightarrow
\text{Boltz input features}
\rightarrow
\text{Boltz representations}
\rightarrow
\text{affinity outputs}
\rightarrow
\text{loss}.
$$

Backpropagation follows these operations in reverse.

*We do not need to differentiate through coordinate diffusion because we supply the affinity module with an already available, fixed pose.*

However, the affinity module still uses that pose. Bypassing diffusion does not make affinity prediction independent of geometry.

---

## 2. Where affinity fits into the Boltz-2 architecture

Boltz-2 contains separate components for:

1. Embedding the molecular and protein inputs.
2. Processing those inputs in its main representation trunk.
3. Generating three-dimensional coordinates through diffusion.
4. Predicting structural confidence.
5. Predicting binding affinity.

For the affinity pathway, distinguish between:

- *Representations:* learned tensors describing the protein, ligand and their interactions.
- *Coordinates:* explicit three-dimensional positions of atoms.

The affinity module uses both.

In ordinary prediction, Boltz generates coordinates and selects a predicted pose before affinity evaluation. In the fixed-pose optimization approach, we retain a prepared pose and repeatedly recompute the chemistry-dependent representations.

text
Ordinary structure-and-affinity prediction:

Discrete protein + ligand
           │
           ▼
      Input embedding
           │
           ▼
       Main trunk ─────────────────────┐
           │                           │
           ▼                           │
     Structure diffusion               │
           │                           │
           ▼                           ▼
     Predicted coordinates ───► Affinity module
                                      │
                                      ▼
                                Affinity outputs

The differentiable optimization pathway is:

text
Relaxed molecular graph
           │
           ▼
  Continuous feature adapter
           │
           ├─────────────────────────────────────┐
           ▼                                     ▼
  Main input embedding                 Affinity input embedding
           │                                     │
           ▼                                     │
       Main trunk                                │
           │                                     │
           ▼                                     │
  Final pair representation ──────────────────────┤
                                                 ▼
Fixed reference coordinates ───────────► Affinity module
                                                 │
                                                 ▼
                                           Affinity loss

The main trunk and affinity module remain pretrained and frozen.

The reference pose can originate from an earlier ordinary Boltz prediction. Its generation is outside the differentiable optimization loop.

The Boltz-2 paper’s Figure 2 gives the overall architectural picture. Appendix B.5 and Algorithm 1 describe the affinity module specifically.

---

## 3. What the relaxed molecule contains

For a fixed set of \(N\) occupied atom slots, write the relaxed molecule as:

\[
P=\{a_i,c_i,b_{ij}\}.
\]

Here:

- \(a_i(t)\) is the probability that atom slot \(i\) has element type \(t\).
- \(c_i(q)\) is the probability that slot \(i\) has formal charge \(q\).
- \(b_{ij}(k)\) is the probability that slots \(i,j\) have bond category \(k\).

Each categorical distribution sums to one.

An example graph representation uses:

| Component | Representation |
|---|---|
| Capacity | 50 heavy-atom slots |
| Atom categories | NO_ATOM, C, N, O, F, P, S, Cl, Br, I |
| Formal charges | −2, −1, 0, +1, +2 |
| Bond categories | NONE, SINGLE, DOUBLE, TRIPLE, AROMATIC |

These are choices for the relaxed representation, not universal Boltz requirements.

Bonds are symmetric:

\[
b_{ij}=b_{ji},
\]

and the diagonal is fixed to NONE.

### Probabilities are produced from logits

For example:

\[
a_i(t)
=
\frac{\exp(\alpha_{i,t}/\tau)}
{\sum_u \exp(\alpha_{i,u}/\tau)},
\]

where \(\alpha\) contains atom logits and \(\tau\) is the temperature.

Equivalent categorical parameterizations can be used for charges and bonds.

Updating logits preserves normalized probability distributions automatically.

### Occupancy is fixed within this calculation

The prepared Boltz context has explicit mappings from relaxed atom slots to native Boltz atom and token rows.

For each occupied slot, the element probabilities are conditioned on that slot existing. Its NO_ATOM probability is therefore zero in the graph passed to the fixed-occupancy calculation.

Absent slots remain absent.

Changing the active atom count between steps would require a separate discrete context-change operation. It is not an ordinary derivative through the fixed-context affinity calculation described here.

---

## 4. How the relaxed graph becomes Boltz input

The standard Boltz interface accepts a discrete ligand description, such as SMILES or a CCD identifier.

A differentiable relaxation does not repeatedly convert a soft graph into SMILES inside the gradient path.

Instead, selected numerical features are changed after native preparation and featurization.

### 4.1 Element identity

Boltz has a native element feature vector with 128 channels.

We map supported element probabilities into the corresponding channels:

\[
e_i
=
\sum_t a_i(t)\operatorname{onehot}(Z_t),
\]

where \(Z_t\) is the atomic number of element \(t\).

For example, an atom with:

text
70% carbon
30% nitrogen

is represented by:

text
native carbon channel:   0.70
native nitrogen channel: 0.30
other element channels:  0.00

This replaces the corresponding ligand element feature.

The protein’s element features remain unchanged.

When the native network applies a linear projection \(W\), this gives:

\[
We_i
=
0.70W\operatorname{onehot}(C)
+
0.30W\operatorname{onehot}(N).
\]

Thus, the first linear chemical projection becomes a weighted combination of native element projections.

### 4.2 Formal charge

The categorical charge distribution becomes an expected numerical charge:

\[
\bar q_i
=
\sum_q q\,c_i(q).
\]

For example:

text
80% neutral
20% charge +1

becomes an expected charge of \(+0.2\).

This mapping is differentiable, but it loses information. A 50/50 mixture of −1 and +1 has the same mean charge as a completely neutral atom.

Boltz therefore receives the expected charge, not the complete uncertainty over charge states.

### 4.3 Bond connectivity

Boltz has a connectivity feature separate from its typed-bond embedding.

We supply:

\[
u_{ij}=1-b_{ij}(\mathrm{NONE}).
\]

This is the probability that any bond exists.

It is *not* the expected numerical bond order.

For example:

text
20% NONE
50% SINGLE
30% DOUBLE

gives connectivity:

\[
u_{ij}=0.8.
\]

### 4.4 Bond type

Native typed bonds ordinarily use an integer lookup into a learned embedding table.

We replace the lookup with an expectation:

\[
v_{ij}
=
\sum_k b_{ij}(k)E_{\mathrm{native}(k)}.
\]

The mapping translates the relaxed vocabulary into native Boltz bond categories. The NONE embedding participates too.

At a one-hot distribution, this reduces to the native lookup. Between one-hot states, it interpolates between native bond embeddings.

### 4.5 What stays fixed

During the differentiable calculation, we do not regenerate:

- atom names;
- reference conformers;
- atom-to-token mappings;
- protein sequences or MSA features;
- the protein crop;
- masks and token indices;
- the prepared complex pose.

This makes the calculation well-defined and repeatable, but also makes it a partial relaxation of native molecular input.

---

## 5. The main input embedding

The native input embedder includes atom-level feature projection and atom attention.

Its atom features contain element identity, charge, reference coordinates and, depending on the model configuration, additional information such as atom-name features.

These are processed into token representations.

For an atom-tokenized small molecule, each ligand heavy atom maps to one ligand token. Protein residues generally use a coarser tokenization.

Consequently, the token system is not simply “one token per atom throughout the whole complex.”

There are also two distinct kinds of geometry:

1. *Reference geometry in the input features*, such as a ligand reference conformer.
2. *The predicted complex pose supplied to the affinity module.*

Both remain fixed in this optimization setup.

The chemical feature channels can change while the network continues to use those reference geometries.

---

## 6. The main trunk: single and pair representations

After embedding, Boltz maintains two principal representation types:

\[
S\in\mathbb{R}^{T\times d_s}
\]

and:

\[
Z\in\mathbb{R}^{T\times T\times d_p},
\]

where \(T\) is the total number of tokens.

- \(S_i\) describes token \(i\).
- \(Z_{ij}\) describes the relationship between tokens \(i,j\).

These are internal Boltz representations, not VAE latent vectors.

### Pair initialization

A simplified description of the initial pair representation is:

\[
Z^0_{ij}
=
W_LU_i
+
W_RU_j
+
R_{ij}
+
W_bu_{ij}
+
v_{ij}
+
K_{ij}.
\]

Here:

- \(U_i\) is the input embedding.
- \(R_{ij}\) is native relative-position information.
- \(u_{ij}\) is relaxed connectivity.
- \(v_{ij}\) is the expected typed-bond embedding.
- \(K_{ij}\) represents fixed conditioning features.

This shows that bonds have a direct route into Boltz’s pair representation. They do not need to be expressed only through atom embeddings.

### Pairformer processing

The trunk updates its single and pair states using attention, transitions and triangle operations with residual updates.

Triangle operations allow a relation between \(i,j\) to depend on relations involving a third token \(k\).

Therefore, although the input graph contains categorical marginals, the affinity score is not computed independently for each atom or bond. The network couples those inputs through its internal representations.

A ligand element change can influence many protein–ligand and ligand–ligand pair states.

Fixed protein input features do not mean that all protein hidden states remain constant.

### Recycling

The trunk can repeat its processing with recycled representations.

A differentiable implementation retains input gradients through the configured passes.

A configuration of:

text
recycling_steps = 0

means one trunk pass with no additional recycling passes. It does not mean the trunk is skipped.

The recycle count matters: a cheaper optimization configuration is not automatically equivalent to the standard inference configuration.

---

## 7. A second chemical path enters the affinity module directly

The final trunk pair representation is not the affinity module’s only chemistry-dependent input.

Boltz also computes input embeddings using affinity-specific profile features.

These embeddings enter the affinity module directly.

There are therefore two routes:

text
Route A:
Relaxed chemistry
 → input embedding
 → main trunk
 → final pair representation
 → affinity module

Route B:
Relaxed chemistry
 → affinity input embedding
 → affinity module

Both routes contribute gradients to the molecular input.

Keeping Route B attached while accidentally detaching Route A would produce an incomplete derivative.

---

## 8. What the affinity module actually computes

The affinity module combines:

1. The trunk’s final pair representation.
2. The affinity input embeddings.
3. Geometric information derived from the supplied pose.

A schematic formulation is:

\[
Q_{ij}
=
W_Z\operatorname{LN}(Z_{ij})
+
W_AU_i^{\mathrm{aff}}
+
W_BU_j^{\mathrm{aff}}.
\]

It adds geometry-conditioned information, processes the result with a pair-only Pairformer, pools selected pairs, and predicts two outputs.

### Geometry enters through distance categories

The supplied atom coordinates are mapped to representative token coordinates.

Pairwise distances are then assigned to categorical distance bins. The examined Boltz-2 implementation uses 64 bins with boundaries spanning 2–22 Å.

Those categories are embedded and used to condition the pair states.

This geometric input is computed from the supplied pose. It is distinct from the separate predicted-distogram head used elsewhere in Boltz.

### Pair processing and pooling

The affinity-specific pair mask focuses on protein–ligand and intra-ligand relationships.

After processing, masked mean pooling produces a single vector:

\[
g
=
\frac{\sum_{ij}M_{ij}V_{ij}}
{\sum_{ij}M_{ij}+\epsilon}.
\]

Self-pairs are excluded from the final pooling mask.

Protein–protein context can still influence affinity indirectly through the main trunk.

### Output MLPs

The pooled vector passes through a shared MLP and separate prediction branches:

text
Pooled pair vector
       │
       ▼
Linear → ReLU → Linear → ReLU
       │
       ├──► regression MLP ─────────────► affinity value
       │
       └──► classification MLP
                         │
                         ▼
                  scalar linear map ──► binder logit

The affinity module does not execute coordinate denoising to produce these outputs.

---

## 9. What the two affinity outputs mean

### Continuous affinity value

The documented native output is an IC50-like logarithmic affinity measure, conventionally expressed as:

\[
a\approx\log_{10}(\mathrm{IC50\ in\ \mu M}).
\]

Lower values indicate stronger predicted binding.

The paper explains that supervision includes related experimental quantities, so this should not be interpreted as an exact physical IC50 measurement or a binding free energy.

### Binder-classification logit

The classifier produces a raw logit \(\ell\).

Its reported probability is:

\[
p_{\mathrm{binder}}=\sigma(\ell).
\]

Larger logits imply larger predicted binder probabilities.

The regression and classification outputs serve different purposes and need not move together.

### Ensemble handling

When the native affinity ensemble is enabled, both members are evaluated.

Their regression values are averaged:

\[
\bar a=\frac{a_1+a_2}{2}.
\]

Their reported binder probabilities are averaged:

\[
\bar p
=
\frac{\sigma(\ell_1)+\sigma(\ell_2)}{2}.
\]

For the DBMol-style affinity objective, we separately use:

\[
\bar\ell=\frac{\ell_1+\ell_2}{2}.
\]

These operations are not interchangeable:

\[
\operatorname{logit}(\bar p)\neq\bar\ell
\]

in general.

### Molecular-weight calibration

Native inference can apply an additional molecular-weight correction.

In the fixed-context relaxation described here, that correction is disabled because a prepared reference molecular weight becomes stale when element identities change.

Consequently, the optimized regression output is the uncorrected head ensemble value. It must not be silently equated with the fully calibrated native output.

---

## 10. The affinity-only loss

If we optimize only the continuous output, the objective can be:

\[
L_{\mathrm{regression}}=\bar a.
\]

The affinity component of the DBMol-style objective instead uses:

\[
L_{\mathrm{affinity}}
=
w_a\bar a-w_\ell\bar\ell.
\]

With equal coefficients:

\[
w_a=w_\ell=1,
\]

this becomes:

\[
L_{\mathrm{affinity}}=\bar a-\bar\ell.
\]

Minimization encourages both lower predicted regression values and higher binder logits.

This is not an MSE against a desired affinity target. There is no chosen “perfect affinity” label.

It is also a molecular design objective, not Boltz’s original training loss.

Using the raw binder logit avoids adding the output sigmoid’s saturation factor to that objective. It does not prevent small or unstable derivatives elsewhere in the network.

This explanation excludes contact, confidence and chemistry-repair losses.

---

## 11. Exactly how backpropagation works

Let:

- \(P\) be the relaxed graph;
- \(F(P)\) be its adapted native features;
- \(Z(P)\) be the final trunk pair states;
- \(U_{\mathrm{aff}}(P)\) be the direct affinity input embeddings;
- \(R_0\) be the fixed pose;
- \(C\) be the fixed remaining context.

Then:

\[
L(P)
=
\mathcal L\left(
A_\theta\left(
Z(P),
U_{\mathrm{aff}}(P),
R_0,
C
\right)
\right).
\]

The parameters \(\theta\) are fixed.

The molecular derivative includes both chemical routes:

\[
\nabla_P L
=
J_Z(P)^\top\nabla_ZL
+
J_{U_{\mathrm{aff}}}(P)^\top
\nabla_{U_{\mathrm{aff}}}L.
\]

In practical terms:

text
Affinity loss
      │
      ▼
Prediction MLPs
      │
      ▼
Pooling and affinity Pairformer
      │
      ├──────────────────────────┐
      ▼                          ▼
Main trunk pair states    Affinity input embeddings
      │                          │
      ▼                          │
Main trunk and embedding         │
      │                          │
      └────────────┬─────────────┘
                   ▼
          Continuous input features
                   │
                   ▼
       Atom / charge / bond probabilities
                   │
                   ▼
             Molecular logits

### Why frozen weights still permit gradients

For a simple frozen linear layer:

\[
y=Wx,
\]

we still have:

\[
\frac{\partial y}{\partial x}=W.
\]

There is no need to update \(W\) to differentiate with respect to \(x\).

Accordingly:

model.eval()
model.requires_grad_(False)

is compatible with input optimization.

Wrapping the whole differentiable forward in torch.no_grad() is not.

### Why ordinary inference cannot simply be used unchanged

The examined native Boltz forward disables trunk autograd in evaluation and detaches representations passed to the affinity modules.

Merely setting the molecular inputs to requires_grad=True does not undo those boundaries.

A differentiable implementation must compose the trained modules with the chemical paths attached, while retaining fixed parameters, evaluation behavior and detached coordinates.

---

## 12. A concrete example of an atom changing

Consider only carbon and nitrogen at one occupied slot:

\[
p_C=0.7,\qquad p_N=0.3.
\]

Suppose the local affinity-loss derivative favors moving probability from carbon to nitrogen:

\[
\frac{\partial L}{\partial p_N}
-
\frac{\partial L}{\partial p_C}
=-0.4.
\]

At temperature one, the two-category softmax gives:

\[
\frac{\partial L}{\partial\alpha_N}
=
p_Np_C
\left(
\frac{\partial L}{\partial p_N}
-
\frac{\partial L}{\partial p_C}
\right)
=-0.084.
\]

Gradient descent increases the nitrogen logit and decreases the carbon logit.

After recomputing softmax, nitrogen becomes more probable.

This is an illustrative calculation, not a measured experimental result.

The same principle applies to bond categories and charge categories. The derivatives depend on the entire coupled protein–ligand calculation.

No atom argmax or molecular sampling is needed to obtain this gradient.

---

## 13. What bypassing diffusion leaves out

Ordinary structure prediction produces coordinates that depend on the molecule:

\[
R=R(P).
\]

An idealized pose-dependent objective would be:

\[
L_{\mathrm{full}}(P)=L(P,R(P)).
\]

Where its operations are differentiable:

\[
\nabla_P L_{\mathrm{full}}
=
\left.\nabla_P L\right|_R
+
J_R(P)^\top\nabla_RL.
\]

The fixed-pose calculation retains the first contribution:

\[
\nabla_P L_{\mathrm{fixed}}
=
\left.\nabla_P L\right|_{R=R_0}.
\]

It omits the contribution describing how the pose would change after a chemical modification.

Therefore, the gradient answers:

At this supplied pose and reference context, which chemical feature changes improve the model’s affinity objective?


It does not directly answer:

After regenerating the entire complex structure, which chemical changes would improve affinity?


For example, a change from a single to a double bond may receive a favorable fixed-pose score even though the existing coordinates are unsuitable for that double bond.

A newly generated pose may change that conclusion.

### Diffusion is not fundamentally impossible to differentiate through

Neural denoisers can support derivatives, and some iterative samplers can be differentiated with suitable treatment of randomness and memory.

However, that would be a different, more expensive implementation.

There is an additional issue here: the native affinity geometry pathway uses hard distance-bin assignments. Those assignments do not provide ordinary useful coordinate derivatives across bin boundaries.

Simply removing the coordinate detach and unrolling diffusion would therefore not automatically produce a useful end-to-end geometry gradient through this affinity interface.

---

## 14. What the relaxed score does not guarantee

### It is not an average over real molecules

Although the first chemical projections can be probability-weighted embeddings, the later network is nonlinear.

In general:

\[
f(\mathbb E[X])\neq\mathbb E[f(X)].
\]

A soft graph’s Boltz score is therefore not automatically the expected score of hard molecules sampled from that graph.

### Validity is not enforced by affinity

The relaxed distributions can describe inconsistent valence, charge, aromaticity or connectivity.

The affinity objective does not guarantee chemical validity or synthesizability.

### The auxiliary context can become inconsistent

Element and bond probabilities change while atom names, reference geometry and other prepared features stay fixed.

A good score can partly reflect exploitation of that unusual input combination.

### Fixed occupancy does not optimize atom count smoothly

The fixed-context derivative contains no ordinary birth/death gradient for atom rows.

A separate active-set procedure would be needed to change the number of atoms.

### Better predicted affinity is not demonstrated binding

An optimization can improve a model score without producing a useful molecule.

We must distinguish:

1. Correct implementation of the derivative.
2. Improvement of the fixed-pose objective.
3. Chemical validity after discretization.
4. Improvement under fresh native structure prediction.
5. Actual experimental binding.

Success at one level does not establish the next.

---

## 15. How to check that the pathway is implemented correctly

Relevant checks include:

1. *Hard-input/native parity:* one-hot chemistry should reproduce the native computation at the same pose, context, recycling settings and calibration policy.
2. *Repeatability:* MSA selection, context and other randomness must remain fixed during derivative comparisons.
3. *Feature mapping checks:* independently verify element, charge, connectivity and typed-bond expectations.
4. *Attachment checks:* verify that both the main-trunk route and direct affinity-embedding route contribute as intended.
5. *Derivative consistency:* compare independent forward- and reverse-mode derivatives on declared directions.
6. *Targeted numerical checks:* finite differences are useful where numerical resolution and local branch behavior permit them.
7. *Actual trial evaluation:* recompute the objective after a proposed update instead of assuming a local gradient guarantees descent at a finite step size.
8. *Fresh molecular evaluation:* discretize candidates, check their chemistry, and run ordinary native predictions with newly generated poses.

Local automatic-derivative consistency and full-network finite-difference agreement are different properties.

Neither establishes global smoothness, chemical validity or improved experimental binding.