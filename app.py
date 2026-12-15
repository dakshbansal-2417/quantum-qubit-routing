"""Interactive demo: route a quantum circuit onto IBM's 127-qubit FakeBrisbane chip.

    pip install -e ".[app]"
    streamlit run app.py
"""
from __future__ import annotations

import io
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from qroute.cli import route  # noqa: E402
from qroute.load_data import QASMBENCH_SMALL  # noqa: E402
from qroute.plotting import plot_layouts  # noqa: E402

HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'


def _qasm(n, gates):
    return HEADER + f"qreg q[{n}];\n" + "".join(f"cx q[{a}],q[{b}];\n" for a, b in gates)


EXAMPLES = {
    "Triangle (3 qubits, all talk to each other)": _qasm(3, [(0, 1), (1, 2), (0, 2)] * 2),
    "All pairs (4 qubits)": _qasm(4, [(a, b) for a in range(4) for b in range(a + 1, 4)] * 2),
    "Star (5 qubits, one hub)": _qasm(5, [(0, k) for k in range(1, 5)] * 2),
    "QFT-like (5 qubits)": _qasm(5, [(a, b) for a in range(5) for b in range(a + 1, 5)]),
}

st.set_page_config(page_title="qroute: optimal qubit routing", layout="wide")
st.title("Optimal qubit routing on a 127-qubit IBM chip")
st.markdown(
    "A quantum chip can only run a two-qubit gate on qubits that are physically wired "
    "together. Routing places the circuit's qubits on the chip and inserts **SWAP** gates "
    "to bring interacting qubits next to each other. Every SWAP adds noise, so we want as "
    "few as possible.\n\n"
    "- **Easy model**: a convex relaxation (spectral placement), solved in closed form and "
    "certified optimal, but it ignores the chip's wiring.\n"
    "- **Hard model**: an exact mixed-integer program plus an exact search, which finds the "
    "fewest SWAPs and **proves** no solution uses fewer.\n"
    "- **Noise-aware** (optional): instead of fewest SWAPs, maximize the probability the "
    "circuit runs without error, using the chip's real calibration data.")

with st.sidebar:
    st.header("Circuit")
    sources = list(EXAMPLES)
    bench = sorted(p.name for p in QASMBENCH_SMALL.iterdir() if p.is_dir()) \
        if QASMBENCH_SMALL.exists() else []
    choice = st.radio("Source", ["Example", "QASMBench", "Upload"] if bench else ["Example", "Upload"])
    text = None
    if choice == "Example":
        text = EXAMPLES[st.selectbox("Example", sources)]
    elif choice == "QASMBench":
        name = st.selectbox("Circuit", bench, index=bench.index("adder_n4") if "adder_n4" in bench else 0)
        text = (QASMBENCH_SMALL / name / f"{name}.qasm").read_text()
    else:
        up = st.file_uploader("OpenQASM 2 file", type=["qasm"])
        if up is not None:
            text = up.read().decode()
    st.header("Settings")
    objective = st.radio("Objective", ["swaps", "noise"],
                         format_func=lambda o: {"swaps": "Fewest SWAPs",
                                                "noise": "Highest success probability"}[o])
    time_limit = st.slider("Time limit per solver (s)", 10, 300, 60, step=10)
    go = st.button("Route it", type="primary", disabled=text is None)

if text is not None:
    with st.expander("Circuit source"):
        st.code(text[:4000] + ("\n..." if len(text) > 4000 else ""), language="text")

if go:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "circuit.qasm"
        path.write_text(text)
        log = io.StringIO()
        with st.spinner("Solving: easy model, SABRE baseline, exact search and MILP..."):
            try:
                with redirect_stdout(log):
                    out, detail = route(str(path), time_limit=time_limit,
                                        search_limit=time_limit, objective=objective)
            except Exception as exc:                          # bad QASM, too large, ...
                st.error(f"Could not route this circuit: {exc}")
                st.stop()

        hard = out.get("hard", {})
        c = st.columns(4)
        c[0].metric("Logical qubits", out.get("n", "-"))
        c[1].metric("SABRE (Qiskit) SWAPs", out.get("sabre", {}).get("swaps", "-"))
        c[2].metric("Optimal SWAPs", int(hard.get("swaps", 0)),
                    help="proven optimal" if hard.get("status") == "optimal" else "best found")
        c[3].metric("Easy layout + SABRE", out.get("sabre", {}).get("easy_layout_swaps", "-"))
        if hard.get("status") == "optimal":
            st.success("The hard model's answer is **proven optimal**: no routing on this chip "
                       "block uses fewer SWAPs.")
        elif hard.get("status") == "too_large":
            st.warning("Circuit too large for the exact model; showing the SABRE result.")
        else:
            st.info(f"Best found within the time limit; optimum is at least {hard.get('lower_bound')}.")

        if "noise" in out:
            nz = out["noise"]
            d = st.columns(3)
            d[0].metric("Success prob., fewest SWAPs", f"{nz['swap_opt_esp']:.1%}")
            d[1].metric("Success prob., noise-aware", f"{nz['noise_opt_esp']:.1%}",
                        delta=f"{nz['noise_opt_esp'] - nz['swap_opt_esp']:+.1%}")
            d[2].metric("Noise-aware SWAPs", int(nz["swaps"]))

        ver = out.get("verified", {})
        if ver:
            st.write("**Independent checks:** " + " · ".join(
                f"{k} {'✅' if v else ('➖' if v is None else '❌')}" for k, v in ver.items()))

        if detail is not None:
            sub, nodes, easy, final = detail
            png = Path(tmp) / "layout.png"
            from qroute.load_data import load_circuit
            plot_layouts(sub, nodes, load_circuit(path), easy.layout, final, png)
            st.image(str(png), caption="Left: easy layout (dotted pairs need SWAPs). "
                     "Right: optimal layout and where the SWAPs happen.")
        with st.expander("Full solver log"):
            st.code(log.getvalue(), language="text")
        st.download_button("Download result (JSON)",
                           data=__import__("json").dumps(out, indent=2, default=str),
                           file_name="routing.json")
