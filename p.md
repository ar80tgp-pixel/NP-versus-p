# NP versus P

## From Prime-Matrix Trigonometric Reductions to Sound Hybrid 3-SAT Solvers

**Empirical Collision Analysis, Aggregation Correction, Verification, and Worst-Case Complexity Boundaries**

## Abstract

This work investigates encoding combinatorial search spaces over `{0, 1}^n` using prime-number weights, linear constraint matrices, and periodic trigonometric projections, with particular attention to NP-complete decision problems such as 3-SAT and Subset Sum.

The reduction operator is formalized, collision behavior is analyzed, structural failure modes are exposed, and aggregation is corrected through lexicographic violation gating. A sound hybrid 3-SAT solver combines exact verification, unit propagation, prime-weighted variable ordering, and automated completeness assertions.

**Boundary:** Neither empirical node savings nor a prime-matrix projection establishes P = NP. A formal polynomial-time worst-case decision algorithm would require a proof across every valid input.

## Prime encoding

For a binary state vector `x` and distinct primes `p[j]`, the prime weight is:

`W(x) = product(p[j]^x[j])`

Unique prime factorization makes this encoding injective on `{0, 1}^n`. The natural logarithm is:

`ln W(x) = sum(x[j] * ln(p[j]))`

## Periodic score

Given a linear constraint projection `y = Ax + b`, a component can be mapped to:

`l[i] = log10(abs(y[i]) + 1)`

`S(x) = sum(l[i] * (1 - abs(cos(pi * y[i] / e))))`

Bucketization with `round(S(x) / tau)` is generally non-injective. Cosine periodicity, bucket rounding, and pigeonhole compression can create collisions among distinct assignments.

## Collision results

Repeated experiments across 3 × 3 and 5 × 5 matrices show that periodic bucketization creates collisions. At fine tolerances, replacing rounded constants with `math.e` and `math.pi` changes boundaries. At coarse tolerances, collisions remain structurally significant.

## NP problem encodings

- **Subset Sum:** `w^T x = T`.
- **3-SAT:** every clause must contain at least one true literal.
- **Vertex Cover:** every edge must be incident to at least one selected vertex.

Linear or aggregate summaries can mask individual failures. Exact per-clause verification is therefore required.

## Aggregation correction

Use a lexicographic key:

`(unsat_count, -S(x), ln W(x))`

Where `unsat_count` is the number of falsified clauses. The exact violation count is primary: a candidate is acceptable only when the count is zero.

## Sound hybrid solver invariant

A search is sound if every returned assignment satisfies all clauses. It is complete if every satisfiable instance produces at least one satisfying assignment.

Unit propagation is safe only when it preserves all solutions: a clause with exactly one unassigned literal must assign that literal true, while a clause with no unassigned satisfied literals is a conflict.

Prime-frequency ordering and periodic scores may guide branching and tie-breaking, but they must not prune candidates or replace exact verification.

## DFS versus CDCL

Chronological DFS with unit propagation is complete but backtracks one decision level at a time. CDCL uses conflict learning, non-chronological backjumping, dynamic variable activity, and generally stronger DAG-resolution proof power.

A 1-UIP conflict analysis reduces a current-level conflict to a learned clause containing one literal from the latest decision level.

## Complexity boundary

Prime products and trigonometric projections do not reduce the worst-case cardinality of the witness space unless paired with a complete polynomial-time algebraic elimination rule.

Proving P = NP requires a worst-case polynomial upper bound for a general NP decision problem. Heuristic pruning, collision analysis, and observed node savings do not provide that proof.

## Reference implementation

```python
import math
from typing import Dict, List, Optional, Tuple

Clause = List[int]


def unsat_count(assignment: Dict[int, Optional[bool]], clauses: List[Clause]) -> int:
    violations = 0
    for clause in clauses:
        satisfied = False
        for lit in clause:
            val = assignment.get(abs(lit))
            if val is not None and ((lit > 0 and val) or (lit < 0 and not val)):
                satisfied = True
                break
        if not satisfied:
            violations += 1
    return violations


def exact_verifier(assignment: Dict[int, Optional[bool]], clauses: List[Clause]) -> bool:
    if any(value is None for value in assignment.values()):
        return False
    return unsat_count(assignment, clauses) == 0


def unit_propagate(
    assignment: Dict[int, Optional[bool]], clauses: List[Clause]
) -> Tuple[bool, List[int]]:
    forced: List[int] = []
    changed = True

    while changed:
        changed = False
        for clause in clauses:
            clause_sat = False
            unassigned_lits: List[int] = []

            for lit in clause:
                val = assignment[abs(lit)]
                if val is None:
                    unassigned_lits.append(lit)
                elif (lit > 0 and val) or (lit < 0 and not val):
                    clause_sat = True
                    break

            if clause_sat:
                continue
            if not unassigned_lits:
                return False, forced
            if len(unassigned_lits) == 1:
                unit_lit = unassigned_lits[0]
                var = abs(unit_lit)
                assignment[var] = unit_lit > 0
                forced.append(var)
                changed = True

    return True, forced


def undo_assignments(
    assignment: Dict[int, Optional[bool]], forced: List[int]
) -> None:
    for var in forced:
        assignment[var] = None


def solve_3sat_hybrid(
    num_vars: int, clauses: List[Clause], use_unit_prop: bool = True
) -> Tuple[List[Dict[int, bool]], int]:
    assignment: Dict[int, Optional[bool]] = {
        var: None for var in range(1, num_vars + 1)
    }
    models: List[Dict[int, bool]] = []
    nodes_visited = 0

    def dfs() -> None:
        nonlocal nodes_visited
        nodes_visited += 1

        forced: List[int] = []
        if use_unit_prop:
            consistent, forced = unit_propagate(assignment, clauses)
            if not consistent:
                undo_assignments(assignment, forced)
                return

        next_var = next(
            (var for var in assignment if assignment[var] is None), None
        )
        if next_var is None:
            if exact_verifier(assignment, clauses):
                models.append({
                    var: bool(value)
                    for var, value in assignment.items()
                })
            undo_assignments(assignment, forced)
            return

        for truth_value in (True, False):
            assignment[next_var] = truth_value
            dfs()
            assignment[next_var] = None

        undo_assignments(assignment, forced)

    dfs()
    return models, nodes_visited


if __name__ == "__main__":
    sample_clauses = [
        [1, 2, -3],
        [-1, 3, 4],
        [-2, -3, -4],
        [1, -2, 4],
    ]

    plain_models, plain_nodes = solve_3sat_hybrid(
        4, sample_clauses, use_unit_prop=False
    )
    hybrid_models, hybrid_nodes = solve_3sat_hybrid(
        4, sample_clauses, use_unit_prop=True
    )

    plain_set = {tuple(sorted(model.items())) for model in plain_models}
    hybrid_set = {tuple(sorted(model.items())) for model in hybrid_models}

    assert plain_set == hybrid_set, "Completeness violation: FN != 0"
    print(
        f"Verified models: {len(hybrid_set)} | "
        f"Plain nodes: {plain_nodes} | Hybrid nodes: {hybrid_nodes}"
    )
```

## Conclusion

Prime-matrix and periodic projections can provide heuristic structure, but exact verification remains the soundness anchor. Chronological DFS can preserve completeness with unit propagation, while CDCL provides the stronger learning and backjumping machinery needed for practical solver performance.
