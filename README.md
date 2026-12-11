# VLSI Grapher (GNN-RE Studio)

**A local web tool that reads a chip's gate-level circuit, draws it as a graph, finds wiring mistakes, and works out which parts of the circuit are adders, multipliers, subtractors, comparators or control logic.**

![GNN-RE Studio showing a circuit, its identified blocks and the assistant panel](ML_VLSI/verification/1_clean_overview.png)

---

## The idea in plain words

When engineers design a chip, they first write it in a readable form: "here is an adder, here is a multiplier". A tool called a **synthesizer** then turns that design into thousands of tiny logic gates (AND, OR, XOR, flip-flops...) wired together. This wiring list is called a **gate-level netlist**.

After synthesis, the readable structure is gone. You are left with a long list such as:

```verilog
XOR2_X1  U2 (.A(a), .B(cin), .Y(sum));
AND2_X1  U4 (.A(a), .B(b),   .Y(c1));
```

Looking at thousands of lines like these, it is very hard for a person to answer simple questions:

- Is every wire actually connected?
- Which gates form the adder, and which form the multiplier?
- What cells does the design use, and how many?

**VLSI Grapher answers these questions automatically.** You give it a netlist (`.v` file), and it shows you:

1. **A picture of the circuit:** every gate is a box, every wire is a line.
2. **Wiring problems:** for example, a wire that is read by a gate but driven by nothing.
3. **Functional blocks:** groups of gates coloured by what they most likely do (adder, multiplier, ...).
4. **A bill of materials:** how many of each cell type the design uses.
5. **A chat assistant:** you can ask "what is wrong with this circuit?" in plain English. The assistant runs locally on your own computer.

This kind of work is called **hardware reverse engineering**. It is used to check third-party chips, to look for hidden or malicious logic, and to understand old designs whose source is lost.

---

## Key words

| Word | Meaning |
|---|---|
| **Gate / cell** | A tiny logic block, e.g. AND, XOR, a flip-flop. Real chips use a *standard-cell library* of these. |
| **Net / wire** | A connection that carries a 0 or 1 from one gate's output to other gates' inputs. |
| **Netlist** | A text file (Verilog `.v`) listing every gate and which nets connect to which pins. |
| **Graph** | The netlist redrawn as dots (gates) and arrows (wires going from the gate that drives a net to every gate that reads it). |
| **Node classification** | Giving each gate a label: Adder, Multiplier, Control, Subtractor or Comparator. |
| **GNN** | Graph Neural Network: a machine-learning model that learns from a gate *and its neighbours*. |

---

## How it works

```
 Netlist (.v)
     │  1. Parse: read every gate, pin and wire
     ▼
 Circuit graph (gates = nodes, wires = edges, 34 features per gate)
     │
     ├── 2. Rule-based checks ──────► wiring errors and warnings (certain facts)
     │
     ├── 3. ML classifier ─────────► label for every gate (best guess with confidence)
     │        │
     │        └─ 4. Group neighbouring gates with the same label ──► functional blocks
     │
     ├── 5. Design insights ───────► bill of materials, logic depth, fan-out
     │
     └── 6. Local AI assistant ────► explains the evidence in plain language
                                      (it can only cite real gates and nets)
     ▼
 Web dashboard: schematic, graph view, issues, BOM, chat
```

**Facts and guesses are kept apart.** A wiring check (e.g. "net `missing_cin` has no driver") is a *fact* that the tool proves from the netlist. A label such as "this gate is part of an adder" is a *prediction*. The dashboard always shows which is which.

### The wiring checks

| Check | What it finds |
|---|---|
| `floating_net` | A wire is read by a gate but nothing drives it (an unplugged wire). |
| `multi_driver` | Two gates drive the same wire at the same time (a short). |
| `missing_pin` | A gate pin is left empty. |
| `undriven_po` | A circuit output is connected to nothing. |
| `dangling_output` | A gate's output goes nowhere. |
| `unused_pi` | A circuit input is never used. |
| `carry_out_unread` / `carry_break` | An adder's carry signal is lost. |
| `combinational_loop` | A loop of gates with no flip-flop in between. |

For simple broken circuits (such as a full adder with one wrong wire) the tool also suggests a **verified repair**: it tries the candidate connections and keeps only the one that makes the circuit match the correct truth table for every input combination.

![A broken full adder: the tool flags the floating wire and proposes the verified repair](ML_VLSI/verification/report_cases/case1_wrong.png)

---

## Screenshots

| | |
|---|---|
| **Wiring fault found on a real benchmark** (a carry wire cut in an 8-bit adder/multiplier) | **Same circuit as a graph** (each dot is a gate, coloured by predicted function) |
| ![Cut carry, schematic](ML_VLSI/verification/2_cut_carry_canvas.png) | ![Cut carry, graph view](ML_VLSI/verification/2_cut_carry_graph.png) |
| **Miswired bits in a 16-bit design**, flagged as a structural warning | **Miswire in the graph view** |
| ![Miswire, schematic](ML_VLSI/verification/3_miswire_canvas.png) | ![Miswire, graph view](ML_VLSI/verification/3_miswire_graph.png) |
| **Uploading your own netlist** (accuracy shows N/A: no ground truth) | **Asking the assistant how to fix a finding** |
| ![Upload](ML_VLSI/verification/4_upload.png) | ![Chat](ML_VLSI/verification/5_chat.png) |
| **A large 64-bit circuit**, schematic | **A large 64-bit circuit** (12,000+ gates), graph |
| ![Big circuit, schematic](ML_VLSI/verification/6_big_canvas.png) | ![Big circuit, graph](ML_VLSI/verification/6_big_graph.png) |
| **Design insights**: inputs/outputs, logic depth, longest path | **Asking about a single gate** |
| ![Insights](ML_VLSI/verification/copilot_1_insights.png) | ![Gate question](ML_VLSI/verification/copilot_2_gate_ask.png) |
| **Follow-up questions** | **Area / power / timing estimates** |
| ![Follow-ups](ML_VLSI/verification/copilot_3_followups.png) | ![PPA](ML_VLSI/verification/copilot_4_ppa.png) |
| **Explaining a functional module** | **Suggested fix** |
| ![Module](ML_VLSI/verification/copilot_5_module.png) | ![Fix](ML_VLSI/verification/copilot_6_fix.png) |
| **Graph view with the assistant** | **Assistant on an uploaded file** |
| ![Graph](ML_VLSI/verification/copilot_7_graph.png) | ![Upload with assistant](ML_VLSI/verification/copilot_8_upload.png) |
| **Bill of materials** | **Cell-usage charts** |
| ![BOM](ML_VLSI/verification/copilot_bom.png) | ![Charts](ML_VLSI/verification/copilot_charts.png) |

### Correct vs broken demo circuits

| Correct | Broken (fault found) |
|---|---|
| **Full adder** ![](ML_VLSI/verification/report_cases/case1_correct.png) | **Full adder, floating sum input** ![](ML_VLSI/verification/report_cases/case1_wrong.png) |
| **Half subtractor** ![](ML_VLSI/verification/report_cases/case2_correct.png) | **Half subtractor, missing pin** ![](ML_VLSI/verification/report_cases/case2_wrong.png) |
| **2-bit counter** ![](ML_VLSI/verification/report_cases/case3_correct.png) | **2-bit counter, two drivers on one wire** ![](ML_VLSI/verification/report_cases/case3_wrong.png) |

---

## The machine-learning part

The classifier is trained on the public **Interconnected-Modules** dataset from the GNN-RE paper (Alrahis et al., IEEE TCAD): 37 circuits synthesized in a 65 nm technology, about 105,000 gates, each labelled as one of 5 classes. The test set has **6,538 gates** in circuits the model never saw during training.

| Model | Test accuracy | Macro-F1 | Wrong gates |
|---|---:|---:|---:|
| GNN-RE, re-run of the authors' released setup | 97.22% | 95.54% | 182 |
| GNN-RE, as reported in the paper | 98.87% | 97.68% | ~74 |
| **Our model (round 3)** | **99.59%** | **98.95%** | **27** |

What our model adds on top of the paper's 34 gate features:

- **Logic depth:** how many gates away each gate is from the circuit's inputs and outputs.
- **Structure fingerprints:** local shape of the graph around each gate (neighbour counts, triangles, ...).
- **Simulation features:** the circuit is simulated with thousands of random inputs; for each gate we measure how often it outputs 1 and which inputs influence it. An adder and a subtractor look alike structurally but behave differently, and this tells them apart.
- **Direction-aware neighbours:** a gate's inputs and outputs are summarised separately, so the last gates of an adder are not confused with the multiplier they feed.
- These features go into a **LightGBM** (gradient-boosted trees) classifier, averaged over 5 seeds.

**Honest notes**

- Our model is *inspired by* GNN-RE; it is a gradient-boosted tree on graph features, not a neural network.
- All settings were chosen by cross-validation on training and validation circuits only. The test set was scored once per round, but there were three rounds, so it has been looked at three times.
- It uses more information than the paper (simulation and wire direction), all taken from the netlist itself without labels.

Full details: [`ML_VLSI/GNN-RE/runs/novel/RESULTS.md`](ML_VLSI/GNN-RE/runs/novel/RESULTS.md).

For a file you upload yourself there is no correct answer to compare against, so the dashboard shows accuracy as **N/A** instead of making up a number.

---

## Getting started

You need **Python 3.8+**. Everything runs on your own computer.

```bash
git clone https://github.com/Krishnavamsi-codes/VLSI-Grapher.git
cd VLSI-Grapher/ML_VLSI
pip install -r requirements.txt
python web_dashboard.py
```

Then open **http://127.0.0.1:8501** in your browser.

1. Pick a circuit from the **Benchmark Library**, or upload your own gate-level `.v` file.
2. Click **Run GNN Reverse Engineering**.
3. Look at the schematic, the graph view, the **Issues** tab and the **Bill of materials**.

**Try the demo faults.** The `demo_faults/` folder has small circuits, each in a correct and a broken version (full adder, half subtractor, 2-bit counter, floating input, two drivers, dead logic). Load a broken one and watch the tool find the problem.

### Optional: the chat assistant

The assistant uses the **Qwen 2.5** model through **Ollama**, running locally.

1. Install Ollama from [ollama.com](https://ollama.com) and start it.
2. Run `ollama pull qwen2.5:3b` once.
3. Copy `.env.example` to `.env` inside `ML_VLSI` (the defaults already point to Ollama).
4. Restart `web_dashboard.py`. The green dot next to **Assistant** means it is connected.

Everything except the chat works without it.

### Run the tests

```bash
cd ML_VLSI
python -m pytest tests
```

---

## Input: what files work

- ✅ **Gate-level Verilog** (after synthesis): cell instances with named pins, Verilog primitives, buses, `assign` aliases.
- ❌ **Behavioural RTL** (`always`, `if`, `case`, ...): this describes behaviour, not gates. Synthesize it first (e.g. with Yosys or Design Compiler), then upload the result. The tool tells you this instead of giving a wrong answer.

---

## Project structure

```
ML_VLSI/
├── web_dashboard.py          Web server and dashboard (start here)
├── netlist_graph_engine.py   Reads Verilog, builds the circuit graph and gate features
├── circuit_checks.py         Rule-based wiring checks
├── analysis_service.py       Combines parsing, checks, insights; caches results
├── gnn_engine.py             Small built-in GNN and grouping of gates into blocks
├── gnn_re_inference.py       Loads the stored GraphSAINT and our model's predictions
├── design_insights.py        Bill of materials, logic depth, fan-out, area estimate
├── fault_injector.py         Creates broken versions of circuits for testing
├── assistant.py              Chat assistant logic and tools
├── llm_client.py             Connection to the local Ollama / Qwen model
├── grounding.py              Blocks answers that mention gates or nets that don't exist
├── circuit_store.py          Finds benchmark circuits and stores uploads safely
├── static/                   Dashboard styles and scripts
├── demo_faults/              Small correct and broken demo circuits
├── tests/                    Automatic tests
├── verification/             Screenshots and browser checks of the dashboard
├── GNN_RE_Interactive_Pipeline.ipynb   Step-by-step notebook: netlist → graph → GNN
├── PROJECT_GUIDE.md          Longer explanation of the design
└── GNN-RE/                   Original GNN-RE code and dataset (Alrahis et al.)
    ├── Netlist_to_graph/     Parser and the Interconnected-Modules graph dataset
    ├── GraphSAINT/           GNN training code and its stored predictions
    └── runs/novel/           Our improved model, its experiments and RESULTS.md
```

---

## Limitations

- It is a **reverse-engineering aid**, not a sign-off or formal-verification tool.
- Timing is measured in **gate levels**, not nanoseconds. Area and power are estimates unless a characterised cell library is provided.
- Functional labels are **predictions with confidence**, not proof. Wiring checks are the reliable part.
- The classifier knows 5 classes only. Circuits with other functions get the closest of the five.

---

## Credits

- **GNN-RE:** L. Alrahis, A. Sengupta, J. Knechtel, S. Patnaik, H. Saleh, B. Mohammad, M. Al-Qutayri and O. Sinanoglu, *"GNN-RE: Graph Neural Networks for Reverse Engineering of Gate-Level Netlists"*, IEEE TCAD. Code and dataset: [DfX-NYUAD/GNN-RE](https://github.com/DfX-NYUAD/GNN-RE).
- **GraphSAINT:** graph-sampling GNN training, [GraphSAINT/GraphSAINT](https://github.com/GraphSAINT/GraphSAINT).
- **Qwen 2.5** via [Ollama](https://ollama.com) for the local assistant.
