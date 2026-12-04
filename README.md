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

## 🌐 Try it in the browser (Hugging Face Space)

`app.py` is a Gradio UI that calls the compiled OCaml binary through `subprocess` and renders its JSON. The OCaml code does all the real work.

### Run the UI locally

```bash
pip install -r requirements.txt
DIFFCAML_CLI=$PWD/_build/default/bin/cli.exe python app.py
```

Then open `http://localhost:7860`.

### Deploy to Hugging Face Spaces

1. Create a new **Docker** Space.
2. Push this repository to the Space (the `.dockerignore` keeps local `_build` artifacts out).
3. Replace the Space's `README.md` with `hf-space/README.md` so the Space metadata is correct (`sdk: docker`, `app_port: 7860`).
4. Update the source/blog URL in that README.

The `Dockerfile` builds the CLI in an opam image, then copies the native binary into a small Python + Gradio image. The runtime image needs no OCaml toolchain — only the executable.

Files added for hosting:

- `bin/cli.ml` — machine-friendly OCaml entry point
- `app.py` — Gradio interface
- `requirements.txt` — Python dependencies
- `Dockerfile` — two-stage build
- `.dockerignore`
- `hf-space/README.md` — Space metadata
