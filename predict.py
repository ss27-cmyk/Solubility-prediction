"""Predict aqueous solubility (logS) for new molecules from SMILES strings.

    python predict.py "CC(=O)Oc1ccccc1C(=O)O"            # one molecule
    python predict.py "CCO" "c1ccccc1" "CCCCCCCCCC"       # several
    python predict.py                                      # interactive prompt
"""
import sys

import solubility as sol


def show(res):
    print(f"  canonical SMILES : {res['smiles']}")
    print(f"  predicted logS   : {res['logS']:.2f} (+/- {res['std']:.2f} spread across trees)  -> {res['class']}")
    print(f"  approx. solubility: {res['mg_per_mL']:.3g} mg/mL ({res['mol_per_L']:.3g} mol/L)")
    flag = "" if res["max_similarity"] >= 0.4 else "  [LOW: outside the training domain, treat with caution]"
    print(f"  closest training molecule: {res['nearest_smiles']} (Tanimoto {res['max_similarity']:.2f}, "
          f"measured logS {res['nearest_logS']:.2f}){flag}")


def main(smiles_list):
    bundle = sol.load_model()
    for s in smiles_list:
        print(f"\n{s}")
        try:
            show(sol.predict_smiles(s, bundle))
        except ValueError as e:
            print(f"  error: {e}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1:])
    else:
        while True:
            s = input("\nEnter SMILES (blank to quit): ").strip()
            if not s:
                break
            main([s])
