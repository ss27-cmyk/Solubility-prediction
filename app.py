"""Streamlit app: enter a SMILES string, get a predicted aqueous solubility.  Run: streamlit run app.py"""
import matplotlib.pyplot as plt
import numpy as np
import shap
import streamlit as st
from rdkit.Chem import Draw

import solubility as sol

st.set_page_config(page_title="Solubility predictor", page_icon="💧", layout="centered")


@st.cache_resource
def get_bundle():
    return sol.load_model()


@st.cache_resource
def get_explainer(_model):
    return shap.TreeExplainer(_model)


EXAMPLES = {
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "Caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "Ethanol": "CCO",
    "Benzene": "c1ccccc1",
    "Ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "Decane": "CCCCCCCCCC",
}

st.title("💧 Aqueous solubility predictor")
st.caption("Random forest trained on the ESOL/Delaney dataset (1,128 molecules). "
           "Predicts logS = log10(solubility in mol/L). A learning project, not for real drug decisions.")

try:
    bundle = get_bundle()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

choice = st.selectbox("Try an example", ["(type my own)"] + list(EXAMPLES))
default = EXAMPLES.get(choice, "")
smiles = st.text_input("SMILES string", value=default, placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O")

if smiles.strip():
    try:
        r = sol.predict_smiles(smiles, bundle)
    except ValueError:
        st.error("That is not a valid SMILES string. Check brackets, ring numbers and atom symbols.")
        st.stop()

    left, right = st.columns([1, 1])
    left.image(Draw.MolToImage(r["mol"], size=(320, 260)), caption=r["smiles"])
    right.metric("Predicted logS", f"{r['logS']:.2f}", help="log10 of solubility in mol/L")
    right.write(f"**{r['class']}**")
    right.write(f"≈ {r['mg_per_mL']:.3g} mg/mL  \n≈ {r['mol_per_L']:.3g} mol/L")
    right.caption(f"Spread across trees: ±{r['std']:.2f} logS")

    if r["max_similarity"] < 0.4:
        st.warning(f"This molecule looks unlike the training data (closest Tanimoto similarity "
                   f"{r['max_similarity']:.2f}), so the prediction may be unreliable.")
    else:
        st.info(f"Closest training molecule: `{r['nearest_smiles']}` (similarity {r['max_similarity']:.2f}, "
                f"measured logS {r['nearest_logS']:.2f})")

    st.subheader("Why this prediction?")
    explainer = get_explainer(bundle["model"])
    sv = explainer.shap_values(r["features"])[0]
    base = float(np.ravel(explainer.expected_value)[0])
    n = len(sol.DESC_NAMES)
    contrib = dict(zip(sol.DESC_NAMES, sv[:n]))
    contrib["Fingerprint bits (all)"] = float(sv[n:].sum())
    items = sorted(contrib.items(), key=lambda kv: abs(kv[1]))
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh([k for k, _ in items], [v for _, v in items],
            color=["#d1495b" if v < 0 else "#2e86ab" for _, v in items])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel(f"SHAP contribution to logS (average molecule = {base:.2f})")
    plt.tight_layout()
    st.pyplot(fig)
    st.caption("Blue pushes the prediction towards more soluble, red towards less soluble.")

    with st.expander("Computed descriptors"):
        st.table({k: [f"{v:.2f}"] for k, v in r["descriptors"].items()})

with st.expander("Model performance"):
    hm = bundle["held_out_metrics"]
    st.write(f"Held-out scaffold test set: R² {hm['R2']:.2f}, RMSE {hm['RMSE']:.2f} logS, MAE {hm['MAE']:.2f}")
    cvs = bundle["cv_summary"].get("RF desc+fingerprints, tuned")
    if cvs:
        st.write(f"Nested scaffold cross-validation: R² {cvs[('R2', 'mean')]:.2f} ± {cvs[('R2', 'std')]:.2f}, "
                 f"RMSE {cvs[('RMSE', 'mean')]:.2f} ± {cvs[('RMSE', 'std')]:.2f}")
