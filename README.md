# OCaml-GradDSL: Statically-Verified Deep Learning & Autograd Compiler

An educational, zero-dependency Deep Learning framework written in pure OCaml. This project bridges two domains where OCaml excels: **Compiler/DSL static verification** and **functional/imperative scientific computing**.

---

## 🎯 Project Objectives & Learning Roadmap

### Phase 1: Reverse-Mode Automatic Differentiation (`lib/engine.ml`) ✅ [Implemented]
* **Objective:** Build a scalar computation graph capable of tracking mathematical operations and computing exact analytical derivatives via the chain rule.
* **OCaml Concepts Applied:**
  * **Mutually Recursive Inductive Types:** `type op = ... and node = ...` to represent directed acyclic graphs (DAGs).
  * **Imperative State:** Mutable references (`float ref`) for gradient accumulation and unique node ID generation.
  * **Custom Infix Operators:** `( +. )`, `( -. )`, `( *. )`, `( ** )` for natural mathematical syntax.
  * **Graph Traversal & Recursion:** Depth-first topological sorting to handle shared variables (e.g., residual connections $y = f(x) + x$) without double-counting paths.

### Phase 2: 1D Tensor & Vector Operations (`lib/tensor1d.ml`) ✅ [Implemented]
* **Objective:** Lift scalar `Engine.node` operations into vector and matrix primitives needed for neural layers.
* **Implemented:**
  1. `dot : Engine.node list -> Engine.node list -> Engine.node` — dot product via `List.map2` and `List.fold_left`.
  2. `add_vec : Engine.node list -> Engine.node list -> Engine.node list` — element-wise addition for residual skip connections.
  3. `mat_vec_mul : Engine.node list list -> Engine.node list -> Engine.node list` — matrix-vector multiplication.

### Phase 3: Neural Architecture DSL (`lib/dsl_ast.ml`) ✅ [Implemented]
* **Objective:** Define an expressive Abstract Syntax Tree (AST) for declaring neural networks, including skip connections.
* **Implemented:**
  1. The `layer_spec` inductive type (`Input`, `Linear`, `Activation`, `Residual`, `Sequential`).
  2. The custom pipeline operator `( >> )` that flattens chained layers into a clean `Sequential` list.

### Phase 4: Static Shape Verifier & Inspector (`lib/verifier.ml`) ✅ [Implemented]
* **Objective:** Catch dimensionality bugs *before* allocating weights or starting training.
* **Implemented:**
  1. Custom exceptions `Shape_Mismatch` and `Invalid_Residual_Block`.
  2. A recursive verifier that tracks the current dimension `dim` through the `layer_spec` AST.
  3. A check that `Residual(sub_layers)` outputs the exact same dimension it receives.
  4. An ASCII summary table with each layer's input/output shape and trainable parameter count.

### Phase 5: Graph Compiler (`lib/compiler.ml`) ✅ [Implemented]
* **Objective:** Translate a verified `Dsl_ast.layer_spec` into an executable neural network populated with randomly initialized `Engine.param` weights.
* **Implemented:**
  1. The `compiled_layer` type (`Dense` weight matrices + bias vectors, `Act` activations, `Skip` residual blocks).
  2. `compile : Dsl_ast.layer_spec -> compiled_layer list`.
  3. `forward : compiled_layer list -> Engine.node list -> Engine.node list`, built on `Tensor1d`.
  4. `parameters : compiled_layer list -> Engine.node list` for the optimizer.

### Phase 6: Imperative Optimizer & Training Loop (`lib/optim.ml`) ✅ [Implemented]
* **Objective:** Train the compiled network on a non-linear dataset (XOR) using imperative loops.
* **Implemented:**
  1. `mse_loss` (sum of squared errors).
  2. `sgd_step` that iterates over every `Engine.param` and mutates `p.value` using `!(p.grad)`.
  3. `train_net_demo` / `train_xor`: an imperative `for` loop that runs `forward -> loss -> Engine.backward -> sgd_step`.

### Extra: Functional Neural Network Library (`lib/nn.ml`) ✅ [Implemented]
* **Objective:** Build a small functional MLP library on top of `Engine` (neurons, layers, MLPs) as a separate path from the DSL compiler.
* **Implemented:** `neuron` / `layer` / `mlp` records, constructors, forward passes, parameter flattening, and pretty-printers. `Optim.train_step7_demo` trains it on a 4-coordinate dataset as a Micrograd-style exercise.

---

## 🔗 The Full Pipeline

`bin/main.ml` runs all phases end-to-end:

```
Dsl_ast.layer_spec
      │
      ▼
Verifier.verify_and_summarize   (static shapes + parameter table)
      │
      ▼
Compiler.compile                (Engine.param weight matrices)
      │
      ▼
Optim.train_xor                 (forward -> loss -> backward -> SGD)
```

Example architecture:

```ocaml
let xor_architecture =
  Input 2
  >> Linear (2, 8)
  >> Activation Relu_act
  >> Residual [ Linear (8, 8); Activation Tanh_act ]
  >> Linear (8, 1)
  >> Activation Sigmoid_act
```

---

## 🚀 How to Build & Run

Ensure you have `opam` and `dune` installed, then run from the project root:

```bash
dune build
dune exec ocaml_graddsl
```

If `dune` is not on your `PATH`, run it through opam:

```bash
opam exec -- dune build
opam exec -- dune exec ocaml_graddsl
```

The executable prints:

1. Autograd checks on a single neuron and a shared-node residual path.
2. A miniature gradient-descent loop.
3. The functional NN/MLP library.
4. The 4-coordinate SGD training demo.
5. The full DSL pipeline: shape verification, compilation, and XOR training.
6. A deliberately invalid residual block being rejected by the verifier.

## 🤖 The JSON CLI (bridge to the web demo)

`bin/cli.ml` is a second executable that runs only the DSL pipeline and prints structured JSON. It is what the hosted Gradio demo calls.

```bash
opam exec -- dune build
./_build/default/bin/cli.exe --architecture xor-residual --epochs 2000 --lr 0.05 --seed 7
```

Options:

| Flag | Meaning | Default |
|---|---|---|
| `--architecture NAME` | `xor-mlp`, `xor-deep`, `xor-residual`, `invalid-residual` | `xor-residual` |
| `--epochs N` | training epochs | `2000` |
| `--lr F` | initial learning rate | `0.05` |
| `--seed N` | weight initialization seed | `7` |

The JSON contains the verified shape table, total parameter count, predictions, correctness, and ~50 loss samples for drawing a curve. An invalid architecture returns `{"verified": false, "error": "..."}` instead of crashing.

## 🌐 Try it in the browser — free Static Space

The primary demo runs **entirely in the browser**: `bin/js_api.ml` is compiled with `js_of_ocaml`, so the same OCaml verifier, compiler and trainer run as JavaScript. No server, no backend, no paid plan.

### Build and open it locally

```bash
opam install js_of_ocaml   # once
scripts/build-static.sh
# open site/index.html in a browser
```

The script copies the generated JavaScript to `site/diffcaml.js`. Open `index.html` directly — there is nothing to start.

### Deploy to Hugging Face for free

1. Create a new Space with the **Static** SDK (free for everyone).
2. Copy the contents of `site/` into the Space repository: `index.html`, `style.css`, `app.js`, `worker.js`, `diffcaml.js`.
3. Copy `site/README.md` as the Space's `README.md` (it contains `sdk: static`).
4. Update the placeholder GitHub URL in `index.html`, `site/README.md`, and `app.js` comment if needed.
5. Push — the demo is served at the URL shown on the Space page (usually `https://<you>-<space>.static.hf.space/index.html`).

`app.js` sends `"xor-residual|2000|0.05|7"` to `worker.js`, which calls `window.runDiffCaml(...)` inside a Web Worker and returns the same JSON as the CLI. Training runs off the main thread, so the page stays responsive even for 2000 epochs.

Browser-hosting files:

- `bin/js_api.ml` — exports the OCaml pipeline to JavaScript
- `site/index.html`, `site/style.css`, `site/app.js` — the UI
- `site/worker.js` — runs training off the main thread so the page never freezes
- `site/README.md` — Static Space metadata
- `scripts/build-static.sh` — builds `site/diffcaml.js`

## 🐳 Optional: Gradio + Docker (requires Hugging Face PRO)

Hugging Face now requires a paid plan (PRO) to create **Gradio or Docker** Spaces; free accounts can create Static Spaces and up to two Gradio Spaces on ZeroGPU. These files are kept as an optional path if you already have PRO:

- `app.py` — Gradio UI that calls the compiled binary through `subprocess`
- `requirements.txt`, `Dockerfile`, `.dockerignore`, `hf-space/README.md`

To try that UI locally:

```bash
pip install -r requirements.txt
DIFFCAML_CLI=$PWD/_build/default/bin/cli.exe python app.py
# open http://localhost:7860
```

For a paid Docker Space, create the Space with the Docker SDK and use `hf-space/README.md` as its README (`sdk: docker`, `app_port: 7860`).
