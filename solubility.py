"""Shared code: data loading, featurisation, scaffold splitting and single-molecule prediction."""
import os
import urllib.request
from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

URL = "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "delaney.csv")
MODEL_PATH = os.path.join(HERE, "model.joblib")

DESC_NAMES = ["MolWt", "logP", "TPSA", "H-donors", "H-acceptors",
              "RotBonds", "AromRings", "AromProportion"]
N_BITS = 2048
FP_NAMES = [f"FP bit {i}" for i in range(N_BITS)]
FEATURE_NAMES = DESC_NAMES + FP_NAMES

_morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS)


def load_data():
    """Download (once) and parse the ESOL/Delaney dataset. Returns DataFrame with smiles, logS, mol."""
    if not os.path.exists(DATA_PATH):
        urllib.request.urlretrieve(URL, DATA_PATH)
    df = pd.read_csv(DATA_PATH)[["smiles", "measured log solubility in mols per litre"]]
    df.columns = ["smiles", "logS"]
    df["mol"] = df.smiles.apply(Chem.MolFromSmiles)
    return df[df.mol.notna()].reset_index(drop=True)


def parse_smiles(smiles):
    """Return an RDKit Mol, or None if the SMILES is empty/invalid."""
    smiles = (smiles or "").strip()
    if not smiles:
        return None
    return Chem.MolFromSmiles(smiles)


def descriptors(m):
    return [Descriptors.MolWt(m), Crippen.MolLogP(m), rdMolDescriptors.CalcTPSA(m),
            Lipinski.NumHDonors(m), Lipinski.NumHAcceptors(m),
            rdMolDescriptors.CalcNumRotatableBonds(m), rdMolDescriptors.CalcNumAromaticRings(m),
            sum(a.GetIsAromatic() for a in m.GetAtoms()) / m.GetNumHeavyAtoms()]


def fingerprint(m):
    return _morgan.GetFingerprintAsNumPy(m).astype(np.uint8)


def featurize(mols):
    """Returns (descriptor matrix, fingerprint matrix, combined matrix)."""
    Xd = np.array([descriptors(m) for m in mols], dtype=float)
    Xf = np.array([fingerprint(m) for m in mols], dtype=float)
    return Xd, Xf, np.hstack([Xd, Xf])


# ---------------------------------------------------------------- scaffold splits
def scaffold_groups(mols):
    """Integer scaffold id per molecule (molecules sharing a Murcko scaffold share an id)."""
    ids, out = {}, []
    for m in mols:
        s = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
        out.append(ids.setdefault(s, len(ids)))
    return np.array(out)


def scaffold_split(groups, frac_train=0.8):
    """Deterministic split used in the original project: biggest scaffold families go to train."""
    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    train, test = [], []
    for idx in sorted(members.values(), key=len, reverse=True):
        (train if len(train) < frac_train * len(groups) else test).extend(idx)
    return np.array(train), np.array(test)


def scaffold_kfold(groups, n_splits=5, seed=0):
    """Randomised scaffold K-fold: scaffolds are shuffled, then dealt greedily to the smallest fold.
    No scaffold ever appears in two folds. Yields (train_idx, test_idx)."""
    rng = np.random.RandomState(seed)
    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    fams = list(members.values())
    rng.shuffle(fams)
    fams.sort(key=len, reverse=True)  # stable: big families first, ties stay shuffled
    folds = [[] for _ in range(n_splits)]
    for fam in fams:
        min(folds, key=len).extend(fam)
    for k in range(n_splits):
        test = np.array(sorted(folds[k]))
        train = np.array(sorted(i for j, f in enumerate(folds) if j != k for i in f))
        yield train, test


# ---------------------------------------------------------------- prediction
def load_model(path=MODEL_PATH):
    import joblib
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run `python train.py` first.")
    return joblib.load(path)


def solubility_class(logS):
    if logS > -1: return "Highly soluble"
    if logS > -3: return "Soluble"
    if logS > -5: return "Moderately/poorly soluble"
    return "Poorly soluble"


def predict_smiles(smiles, bundle):
    """Predict logS for one SMILES. Returns dict, or raises ValueError for an invalid SMILES.

    bundle = joblib dict from train.py: model, train_fps (RDKit bit vectors), train_metrics.
    """
    m = parse_smiles(smiles)
    if m is None:
        raise ValueError(f"Could not parse SMILES: {smiles!r}")
    Xd, _, Xc = featurize([m])
    model = bundle["model"]
    tree_preds = np.array([t.predict(Xc)[0] for t in model.estimators_])
    pred = float(tree_preds.mean())
    # Applicability domain: similarity to the closest training molecule
    fp = _morgan.GetFingerprint(m)
    sims = DataStructs.BulkTanimotoSimilarity(fp, bundle["train_fps"])
    nn = int(np.argmax(sims))
    return {
        "smiles": Chem.MolToSmiles(m),
        "logS": pred,
        "std": float(tree_preds.std()),       # spread across trees: a rough uncertainty
        "mol_per_L": 10 ** pred,
        "mg_per_mL": 10 ** pred * Descriptors.MolWt(m),   # g/L == mg/mL
        "class": solubility_class(pred),
        "max_similarity": float(sims[nn]),
        "nearest_smiles": bundle["train_smiles"][nn],
        "nearest_logS": float(bundle["train_logS"][nn]),
        "descriptors": dict(zip(DESC_NAMES, Xd[0])),
        "mol": m,
        "features": Xc,
    }
