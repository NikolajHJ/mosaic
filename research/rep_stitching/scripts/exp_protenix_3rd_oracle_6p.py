"""Independent 3rd-Oracle Structural Cross-Validation (Protenix Base v1.0.0) across ALL 6 DBMol Targets:
Tests 86 molecules across BRD4, 2P15, 3ZME, 4ZZN, 2IOK, 3A2I:
  - crystal_ref                  : native co-crystallized ligand (6 targets)
  - closed_loop_boltz2_guided_5s : top 5-seed Boltz-2-verified closed-loop leads (COATI R2-R5 / Pilot4-5)
                                   where Protenix Base was NEVER used in optimization (strictly held-out 3rd oracle!)
  - zero_boltz2_5s               : top 5-seed Boltz-2-verified strictly Zero-Boltz-2 leads (LOPO N=64/N=16, InvPB Zero-Vina, VirtBZ, etc.)
  - random_prior_control         : un-steered valid drug-like prior molecules (5 per target)

Computes exact paired 6-target Wilcoxon p-values comparing Closed-Loop and Zero-Boltz-2 champions
against Random Prior negative controls and Crystal references on independent Protenix Base contact probability.
"""
import itertools, json, sys, time
from pathlib import Path

sys.path.insert(0, "/work3/s224177/stitching_mol_20261219/scripts")
import numpy as np
from pub_bench_part3_gpu_oracle import run_protenix_contact_batch

ROOT = Path("/work3/s224177/stitching_mol_20261219")
STD6 = ["brd4", "2p15", "3zme", "4zzn", "2iok", "3a2i"]


def exact_wilcoxon_p(diffs):
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    ranks = [0.0] * n
    for r, idx in enumerate(order, 1):
        ranks[idx] = float(r)
    w_obs = sum(ranks[i] for i in range(n) if nz[i] > 0)
    w_tot = n * (n + 1) / 2.0
    w_min = min(w_obs, w_tot - w_obs)
    cnt = sum(
        1
        for bits in itertools.product([0, 1], repeat=n)
        if min(sum(ranks[i] for i in range(n) if bits[i]), w_tot - sum(ranks[i] for i in range(n) if bits[i])) <= w_min + 1e-12
    )
    return round(cnt / (2 ** n), 5)


def main():
    t0 = time.time()
    all_per_target = {}
    cats = ["crystal_ref", "closed_loop_boltz2_guided_5s", "zero_boltz2_5s", "random_prior_control"]
    cat_means = {c: [] for c in cats}
    cat_bests = {c: [] for c in cats}
    cat_maxc = {c: [] for c in cats}

    for tgt in STD6:
        p_in = ROOT / f"data/px3rd/px3rd_{tgt}.json"
        rows = json.loads(p_in.read_text())
        need = list(dict.fromkeys(r["smiles"] for r in rows if r.get("smiles")))
        print(f"\n=== [Protenix 3rd Oracle] {tgt.upper()} ({len(need)} unique mols) ===", flush=True)
        px_map = run_protenix_contact_batch(tgt, need, n_cycle=4, seed=17)
        for r in rows:
            res = px_map.get(r["smiles"], {"px_ok": False})
            r.update(res)
        (ROOT / f"results/protenix_3rd_oracle_{tgt}.json").write_text(json.dumps(rows, indent=2) + "\n")

        tsum = {}
        for c in cats:
            sub = [r for r in rows if r.get("category") == c and r.get("px_ok") and r.get("px_contact") is not None]
            if sub:
                cs = [float(r["px_contact"]) for r in sub]
                cms = [float(r["px_contact_max"]) for r in sub]
                m_c = round(float(np.mean(cs)), 4)
                b_c = round(float(max(cs)), 4)
                m_mx = round(float(np.mean(cms)), 4)
                tsum[c] = {"n": len(sub), "px_contact_mean": m_c, "px_contact_best": b_c, "px_contact_max_mean": m_mx}
                cat_means[c].append(m_c)
                cat_bests[c].append(b_c)
                cat_maxc[c].append(m_mx)
            else:
                tsum[c] = None
        all_per_target[tgt] = {"summary": tsum, "rows": rows}
        print(
            f"  {tgt.upper():4s}: crystal={tsum['crystal_ref']['px_contact_mean']:.4f} | "
            f"closed_loop={tsum['closed_loop_boltz2_guided_5s']['px_contact_mean']:.4f} (best {tsum['closed_loop_boltz2_guided_5s']['px_contact_best']:.4f}) | "
            f"zero_bz={tsum['zero_boltz2_5s']['px_contact_mean']:.4f} (best {tsum['zero_boltz2_5s']['px_contact_best']:.4f}) | "
            f"rand_prior={tsum['random_prior_control']['px_contact_mean']:.4f}",
            flush=True,
        )

    # Paired 6-target Wilcoxon tests
    cl_vs_rand = [a - b for a, b in zip(cat_means["closed_loop_boltz2_guided_5s"], cat_means["random_prior_control"])]
    zbz_vs_rand = [a - b for a, b in zip(cat_means["zero_boltz2_5s"], cat_means["random_prior_control"])]
    cl_vs_cryst = [a - b for a, b in zip(cat_means["closed_loop_boltz2_guided_5s"], cat_means["crystal_ref"])]
    cl_best_vs_cryst = [a - b for a, b in zip(cat_bests["closed_loop_boltz2_guided_5s"], cat_means["crystal_ref"])]
    zbz_best_vs_cryst = [a - b for a, b in zip(cat_bests["zero_boltz2_5s"], cat_means["crystal_ref"])]

    summary = {
        "n_targets": len(STD6),
        "per_category_6p_mean": {
            c: {
                "px_contact_mean": round(float(np.mean(cat_means[c])), 4),
                "px_contact_best_mean": round(float(np.mean(cat_bests[c])), 4),
                "px_contact_max_mean": round(float(np.mean(cat_maxc[c])), 4),
            }
            for c in cats
        },
        "paired_wilcoxon_6p": {
            "closed_loop_mean_vs_random_prior": {
                "delta": round(float(np.mean(cl_vs_rand)), 4),
                "wins": f"{sum(1 for d in cl_vs_rand if d > 0)}/6",
                "wilcoxon_p": exact_wilcoxon_p(cl_vs_rand),
            },
            "zero_boltz2_mean_vs_random_prior": {
                "delta": round(float(np.mean(zbz_vs_rand)), 4),
                "wins": f"{sum(1 for d in zbz_vs_rand if d > 0)}/6",
                "wilcoxon_p": exact_wilcoxon_p(zbz_vs_rand),
            },
            "closed_loop_mean_vs_crystal": {
                "delta": round(float(np.mean(cl_vs_cryst)), 4),
                "wins": f"{sum(1 for d in cl_vs_cryst if d > 0)}/6",
                "wilcoxon_p": exact_wilcoxon_p(cl_vs_cryst),
            },
            "closed_loop_best_vs_crystal": {
                "delta": round(float(np.mean(cl_best_vs_cryst)), 4),
                "wins": f"{sum(1 for d in cl_best_vs_cryst if d > 0)}/6",
                "wilcoxon_p": exact_wilcoxon_p(cl_best_vs_cryst),
            },
            "zero_boltz2_best_vs_crystal": {
                "delta": round(float(np.mean(zbz_best_vs_cryst)), 4),
                "wins": f"{sum(1 for d in zbz_best_vs_cryst if d > 0)}/6",
                "wilcoxon_p": exact_wilcoxon_p(zbz_best_vs_cryst),
            },
        },
        "elapsed_s": round(time.time() - t0, 1),
    }

    out = {"summary": summary, "per_target": all_per_target}
    p_out = ROOT / "results/exp_protenix_3rd_oracle_6p.json"
    p_out.write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== INDEPENDENT 3RD-ORACLE PROTENIX BASE 6-TARGET SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"SAVED {p_out}", flush=True)


if __name__ == "__main__":
    main()
