# My Journey with OCaml — Part 3: Building DiffCaml

*Part 3 of 3. Previous: [Part 2 — Learning to Work With It](my-journey-with-ocaml-part-2-learning-to-work-with-it.md). Full post: [My Journey with OCaml](my-journey-with-ocaml.md).*

**DiffCaml** (also called OCaml-GradDSL) is the project that came out of my OCaml journey: a zero-dependency deep learning framework in pure OCaml. It is educational, not a competitor to PyTorch. Its point is to put two things I find fascinating in the same place: **compiler-style static verification** and **numerical computing**.

## The pipeline

```
A network declared as a DSL
        │
        ▼
Verifier  →  catches shape errors before any weights exist
        │
        ▼
Compiler  →  materializes Engine.param weight matrices
        │
        ▼
Trainer   →  forward → loss → backward → SGD
```

The network being trained is small enough to show in full:

```mermaid
flowchart LR
    I["Input<br/>2 neurons"] --> L1["Linear 2→8 + ReLU<br/>24 params"]
    L1 --> A["Residual input<br/>8 dims"]
    A --> L2["Linear 8→8 + Tanh<br/>72 params"]
    L2 --> SUM(["+ add"])
    A -.->|skip| SUM
    SUM --> L3["Linear 8→1 + Sigmoid<br/>9 params"]
    L3 --> O["Output<br/>1 neuron"]
```

## Declaring a network

A network is a `layer_spec`:

```ocaml
type layer_spec =
  | Input of int
  | Linear of int * int
  | Activation of act_kind
  | Residual of layer_spec list
  | Sequential of layer_spec list
```

with a custom pipeline operator `>>` that flattens chains:

```ocaml
let xor_architecture =
  Input 2
  >> Linear (2, 8)
  >> Activation Relu_act
  >> Residual [ Linear (8, 8); Activation Tanh_act ]
  >> Linear (8, 1)
  >> Activation Sigmoid_act
```

Because `>>` produces a flat `Sequential` list, the verifier only has a handful of cases to consider.

## The part I am proudest of

The verifier walks the AST carrying the current dimension. A residual block must return exactly the dimension it received:

```ocaml
| Residual sub ->
    let out_dim = walk_list dim sub in
    if out_dim <> dim then
      raise (Invalid_Residual_Block "...must preserve its input")
```

This catches a whole category of bug — "this residual block quietly changed my tensor shape" — **before a single weight is allocated or a single epoch is trained**. That is the advantage of treating a neural network as a language instead of a pile of function calls.

## Lowering to weights

The compiler produces three kinds of layer:

```ocaml
type compiled_layer =
  | Dense of { w : Engine.node list list; b : Engine.node list }
  | Act of act_kind
  | Skip of compiled_layer list
```

Its forward pass is short enough to read in one sitting:

```ocaml
| Dense { w; b } ->
    List.map2 (fun row bias -> Engine.add (Tensor1d.dot row x) bias) w b
| Act k -> activate k x
| Skip sub ->
    let out = List.fold_left (fun curr l -> forward_layer l curr) x sub in
    Tensor1d.add_vec x out
```

`Skip` is the residual connection: original input plus transformed input. It only exists because the verifier already promised the shapes match. A `parameters` function flattens every weight and bias so the optimizer can update them.

## Training

The training loop is deliberately imperative, which contrasts nicely with the functional parts of the library:

```ocaml
for epoch = 1 to epochs do
  let ypreds = forward_all () in
  let loss = mse_loss ypreds ytargets in
  zero_grad params;
  Engine.backward loss;
  sgd_step params current_lr
done;
```

## The evidence

When I run the whole program:

- the autograd demos print the expected derivatives (`dL/dw = 3.0`, `dy/da = 5.0`);
- the shape table reports **105 trainable parameters** for the residual architecture;
- XOR training drops from loss `1.20387` to `0.00186`, with all four predictions correct;
- deliberately invalid architectures produce `Invalid_Residual_Block` and `Shape_Mismatch` instead of a crash mid-training.

Every number is a small piece of evidence that I understood what I wrote.

## Lessons learned

- Explicit types are documentation that cannot go stale.
- A tiny end-to-end slice beats a broad tutorial.
- Model the domain with variants and let pattern matching enumerate the work.
- Make invalid states unrepresentable instead of checking for them everywhere.
- Mutability is a tool, not a default; keep it local and visible.
- Compiler errors are the cheapest code review you will ever get.
- Write down the expected answer before you print the actual one.
- Static verification pays off exactly where debugging hurts most.
- Zero dependencies force understanding of every layer.
- Confidence comes from evidence, not from a feeling of progress.

OCaml went from "a language designed to make me prove I knew what I was doing" to "the tool that proved I knew what I was doing." That is the journey.
