# Erdős Problem #513 / Tao $C_{51}$: Exact-$\mathbb{Q}$ and Pure-Kernel Lean 4.36.0 Proof of $B \le 121/200 = 0.60500$

This repository contains the complete exact rational ($\mathbb{Q}$) certificates, independent zero-float and 35-digit interval verifiers, adversarial mutation test suite, pure-kernel `Init`-only Lean 4.36.0 formalization, and LaTeX manuscript proving the strict rational upper bound

$$
B \;:=\; \sup_{f \text{ transcendental entire}} \liminf_{r \to \infty} \frac{\mu(r,f)}{M(r,f)} \;\le\; \frac{121}{200} \;=\; 0.60500
\qquad \left(\gamma_0 = \frac{200}{121} \approx 1.65289256\right),
$$

improving the standing world record $B \le 31/50 = 0.62000$ (Uma, Dec 5, 2026) and eliminating **43.0%** of the remaining open gap $[0.58508, 0.62000]$.

## Five-Pillar Architecture

1. **Pillar 1 (`cert/pillar1_monotone.json`):** Complete jump-step trichotomy reducing all non-monotone sequences via $\liminf q_k$ and all eventually non-decreasing unbounded sequences $q_k \to \infty$ (via reverse-$Q_5$ duality and an exact 18-witness $|w| \le 564/1000$ monotone doubling cap) to unilateral boundary caps.
2. **Pillar 2 (`cert/pillar2.json`):** Uniform-in-phase-invariant $Q_4/Q_5$ algebraic duality over $\mathbb{T}^2$ with exact resonant remainder $\Delta_{\mathrm{res}}(p,q)$ (resolving $106$ of $141$ resonant coprime pairs purely algebraically), exact Pythagorean circle coverings (`pyth28`, `pyth16`), `(2,3)` joint bounds, and 8 exact Pythagorean tripling sectors with direct single-polynomial $\operatorname{Re}(b(3))$ bounds.
3. **Pillar 3 (`cert/pillar3_L1.json`):** Exact doubling transition identity ($b(2)=uv$, $b(3)=u^2$, $|b(4)| \le \beta_{(3,2)}|u|^3$), 4D feasibility elimination to $5{,}762$ surviving $h=1/32$ boxes enclosed in $463$ fine / $149$ coarse disc clusters, and complete $L=1$ closure.
4. **Pillar 4 (`cert/pillar4_L2.json.gz`):** Polynomial two-jump coupled duality $\langle G_{k_0+1}, T_1\rangle + \langle G_{k_0}, T_2\rangle$ (`860` witnesses) augmented in the hardest core near $w \approx -1/3$ by Polar-Grouped Scale-Invariant Three-Jump (`481` witnesses, `10,892` leaves) and Four-Jump (`18,041` witnesses, `444,307` leaves) Coupled Duality over $(G_{k_0-1}, G_{k_0}, G_{k_0+1}, G_{k_0+2})$ (zero 4D $(u,v)$ grids!), closing 100% of $L=2$ chains across an exact upper half-plane dyadic quadtree (area $= 2$).
5. **Pillar 5 (`cert/pillar5_graph.json`):** Three-stage adaptive directed transition-graph Disc-8 contraction ($423 \to 74 \to 296 \to 4 \to 16 \to 0$ boxes) eliminating all $L \ge 3$ finite chains and all infinite chains.

## Independent Verification (4 Engines)

### 1. Zero-Float Standard-Library Verifier (`AST = (0, 0, 0, 0)`)
Uses only `gzip`, `json`, `sys`, `os`, `hashlib`, `fractions.Fraction`, and integer `math.{gcd,lcm,isqrt}` (zero floats, zero `complex`, zero NumPy/SciPy):
```bash
python -u verify_zero_float.py
```

### 2. Independent 35-dps Interval Verifier (`mpmath.iv`)
```bash
python -u verify_mpmath_iv.py
```

### 3. Adversarial Mutation Suite (16 tests: AST audit + positive + 14 negative controls)
```bash
pytest -W error -v tests/test_adversarial.py
```

### 4. Pure-Kernel Lean 4.36.0 Formalization (`Init`-only, `-DwarningAsError=true`)
Zero `sorry`, zero `Classical.choice`, zero `native_decide` (`Lean.ofReduceBool`, `Lean.trustCompiler`):
```bash
cd lean_verify
lake build
lake env lean AuditAxioms.lean
```

## Certificate SHA-256 Manifest

| File | Pillar | SHA-256 |
|---|---|---|
| `cert/pillar1_monotone.json` | Pillar 1 (monotone $q_k \to \infty$) | `ad112814f2578d99fba515c91dd0ce05b6417f36f8f8ab0674cd29870cd23728` |
| `cert/pillar2.json` | Pillar 2 ($Q_4/Q_5$, pairs, tripling) | `5a1e236334c8725a8f99cb8ac78892b75f0fd76104b264b4abf7cad958759210` |
| `cert/pillar3_L1.json` | Pillar 3 (Doubling 4D & $L=1$) | `4617beb52665f8eec1a2dd956c3c319fb75b8ceb6ff2106e874f7b270f26bc3b` |
| `cert/pillar4_L2.json.gz` | Pillar 4 ($L=2$ 2/3/4-jump) | `c71dabc8559dd59887fef9428258311f5e1c6f641ec04a9e541648ae89fd8ae0` |
| `cert/pillar5_graph.json` | Pillar 5 ($L \ge 3$ & infinite chains) | `1ae62b4b7d7c723460a6925eef65531de6f88efa9893d07f39d641451779c232` |

## License

MIT License — see [`LICENSE`](LICENSE).
