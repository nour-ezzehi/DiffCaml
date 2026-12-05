# My Journey with OCaml: From "Why does this compile?" to a Tiny Verified Deep Learning Compiler

## First impressions: a language that refuses to guess

My first encounter with OCaml felt like being handed a map with no labels. I was used to languages that quietly fill in the blanks for me — converting an integer to a float, letting a variable change type, guessing what I meant from context. OCaml does none of that. The first time I tried to add two floats, I wrote `+` and the compiler immediately told me I meant `+.`. My first reaction was: *oh, come on.* A few minutes later it clicked — the compiler had caught a real mistake before the program ever ran.

That was the theme of the whole journey. OCaml is not difficult because it is complicated; it is difficult because it is **explicit**. It makes you say what you mean: is this a `float` or an `int`? Is this value allowed to change? Can this list be empty? Is this network layer valid? At first I experienced that as friction. By the end of this project I experienced it as a design tool.

A few things genuinely threw me off at the beginning:

- `let rec` — recursion is not just a style choice, it is a declaration.
- `( +. )`, `( *. )` — float operators are separate from integer operators.
- `ref` and `<-` — mutation exists, but you have to ask for it by name.
- `type op = ... and node = ...` — two types that define each other, which I had never needed before.
- `dune` and `opam` — a build system and package manager that are much stricter than "just run the script".

I remember thinking: *how do people write anything in this?* The answer turned out to be: you write smaller things, and you let the compiler help you.

## The approach: borrow a familiar problem

The mistake I almost made was sitting down to "learn OCaml" in the abstract. That lasted about half an hour. What actually worked was giving myself a concrete problem with **known answers**, so that every time I got lost I could check a number instead of guessing.

I chose to reimplement the core of Andrej Karpathy's *micrograd*: a tiny scalar autograd engine. That problem is ideal for a first OCaml project because it is small, mathematical, and full of assertions you can verify by hand. If I build `L = ReLU(w * x + b)` with `w = 2`, `x = 3`, `b = -1`, then the forward value must be `5.0`, `dL/dw` must be `3.0`, and `dL/db` must be `1.0`. When those numbers appeared on screen, I knew my understanding of the code was correct — not just that it compiled.

From there I made a rule: **never move to the next phase until the current one prints its expected numbers.** I wrote those expectations directly into the demo code as comments:

```ocaml
Printf.printf "  dL/dw         (Expected 3.0) : %.4f\n" !(w.grad);
```

That one habit did more for my confidence than any tutorial.

## Build vertical slices, not stacks of theory

Instead of reading about modules, variants, and folds in isolation, I wrote a roadmap in the project README and turned each item into a small, runnable slice:

1. Scalar autograd engine
2. Vector operations over the engine
3. A neural-network DSL (an AST)
4. A static shape verifier
5. A compiler from AST to trainable weights
6. An imperative training loop

Each phase produced something I could run. Phase 1 could differentiate. Phase 2 could multiply a matrix by a vector. Phase 3 let me *describe* a network. Phase 4 could reject a broken description. Phase 5 turned the description into real parameters. Phase 6 trained it. This is, in miniature, the way I now approach any unfamiliar language: find the smallest complete end-to-end path, get it working, then widen it.

## Let the types do the design work

The turning point in my understanding was the autograd node:

```ocaml
type op =
  | Const
  | Param
  | Add of node * node
  | Sub of node * node
  | Mul of node * node
  | Pow of node * float
  | Relu of node
  | Tanh of node
  | Sigmoid of node

and node = {
  id : int;
  mutable value : float;
  grad : float ref;
  op : op;
}
```

I had never needed a type that refers to itself before. Once I understood that `op` describes *how a value was produced* and `node` describes *the value itself*, everything else followed naturally. Differentiation became pattern matching:

```ocaml
| Mul (a, b) ->
    a.grad := !(a.grad) +. (g *. b.value);
    b.grad := !(b.grad) +. (g *. a.value)
```

No class hierarchy, no `switch` over string tags, no null checks. The shape of the data told me exactly which cases I had to handle, and the compiler warned me if I missed one.

The trickiest part was shared nodes. In `y = (a * a) + a`, the same `a` feeds two branches, so a naive traversal would visit it twice or count its gradient once. The fix was to track visits by unique node ID during a depth-first sort:

```ocaml
let rec dfs (n : node) =
  if not (List.mem n.id !visited) then begin
    visited := n.id :: !visited;
    List.iter dfs (parents n);
    order := n :: !order
  end
```

Each node appears exactly once in the order, while gradients still accumulate through every path that reaches it. The check `dy/da = 2a + 1 = 5.0` at `a = 2` told me I had got it right.

This is also where I learned to be deliberate about mutability. `mutable value` exists because an optimizer must update weights in place. `grad : float ref` exists because gradients from several paths must accumulate. Those two mutable fields are the *only* places I allowed mutation in the engine; everything else is functional. OCaml made that boundary visible in the type, which is something I had never experienced in a language where every object is mutable by default.

The custom operators came almost as a reward:

```ocaml
module Ops = struct
  let ( +. ) = add
  let ( -. ) = sub
  let ( *. ) = mul
  let ( ** ) = pow
end
```

Suddenly I could write `(w *. x) +. b` and read real mathematics in my code.

## Learning to read the compiler

A big part of "getting good" was changing how I reacted to errors. Early on, an error felt like a wall. Later it felt like a question.

Two moments I remember clearly:

- `Unbound value forward_layer` inside my compiler — I had written `let forward_layer` where the residual case needed to call itself. The compiler was telling me: *this function is recursive, say so.* Adding `rec` fixed it.
- `Unbound record field value` in the training loop — OCaml could not infer that my function returned `Engine.node list`. Adding `(n : Engine.node) -> n.value` fixed it.

Neither error was mysterious once I read it literally. I started to see compiler messages as a very patient reviewer who never gets tired and never misses a case. The trick was to stop fighting the language and start answering its questions.

I also stopped translating from Python. My early code looked like Python written in OCaml: long functions, mutable accumulators, `if` chains. As I got more comfortable, the code became more OCaml-shaped: variants instead of flags, `List.map2` / `List.fold_left` / `List.concat_map` instead of loops over indices, pattern matching instead of conditionals, and small functions that compose.

## Talking about the project: DiffCaml

The project that came out of this is **DiffCaml** (also called OCaml-GradDSL): a zero-dependency deep learning framework in pure OCaml. Its goal is not to compete with PyTorch. It is educational — a place where two things I find fascinating meet: **compiler-style static verification** and **numerical computing**.

The XOR network I use in the demo is tiny — 2 inputs, 8 ReLU neurons, 8 Tanh neurons inside a residual block, and 1 sigmoid output — so it is small enough to draw completely:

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

The full pipeline looks like this:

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

The DSL is deliberately small. A network is a `layer_spec`:

```ocaml
type layer_spec =
  | Input of int
  | Linear of int * int
  | Activation of act_kind
  | Residual of layer_spec list
  | Sequential of layer_spec list
```

and chains are built with a custom pipeline operator:

```ocaml
let xor_architecture =
  Input 2
  >> Linear (2, 8)
  >> Activation Relu_act
  >> Residual [ Linear (8, 8); Activation Tanh_act ]
  >> Linear (8, 1)
  >> Activation Sigmoid_act
```

The `>>` operator flattens those chains into a `Sequential` list, so the verifier only has to handle a handful of cases. The verifier walks the AST while carrying the current dimension:

```ocaml
| Residual sub ->
    let out_dim = walk_list dim sub in
    if out_dim <> dim then
      raise (Invalid_Residual_Block "...must preserve its input")
```

That is the part of the project I am proudest of. It catches a whole category of bug — "this residual block quietly changed my tensor shape" — **before a single weight is allocated or a single epoch is trained**. This is the advantage of treating a neural network as a language instead of a pile of function calls.

The compiler lowers the verified AST into three kinds of compiled layer:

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

The `Skip` case is the residual connection: the output is the original input plus the transformed input. It only exists because the verifier already promised the dimensions match.

The training loop is stubbornly imperative, which is a nice contrast with the functional parts of the library:

```ocaml
for epoch = 1 to epochs do
  let ypreds = forward_all () in
  let loss = mse_loss ypreds ytargets in
  zero_grad params;
  Engine.backward loss;
  sgd_step params current_lr
done;
```

When I run the whole program, the autograd tests print the expected derivatives, the shape table reports **105 trainable parameters** for the residual architecture, and XOR training drops from a loss of `1.20` to `0.0019` with all four predictions correct. The verifier also rejects bad architectures with a clear `Shape_Mismatch` or `Invalid_Residual_Block` message. Every one of those numbers is a small piece of evidence that I understood what I wrote.

## So how did I actually get "good" at it?

I am not sure "good" is the right word — I am still learning — but I went from being intimidated to being productive. Here is what made the difference:

1. **I worked on a problem with checkable answers.** Derivatives and losses do not care how confident you feel; they are either right or wrong.
2. **I kept a written roadmap.** Checking a phase off in the README gave me momentum and made the next step obvious when I came back the next day.
3. **I used the smallest possible abstraction.** A network became a variant type. A shape error became an exception. A weight became an `Engine.param`. I did not reach for a framework to hide the details.
4. **I let the compiler review my code.** I stopped treating type errors as setbacks and started treating them as design feedback.
5. **I kept mutability local.** `float ref` and `mutable value` are powerful precisely because they are rare and visible.
6. **I resisted adding dependencies.** With no libraries to lean on, I had to understand every layer I used, from `List.fold_left` to backpropagation.
7. **I printed the numbers I expected.** Before each demo ran, I wrote down what the answer should be. That made debugging a comparison, not a search.

## Advice to anyone starting with OCaml (or any hard language)

- Do not start by reading the manual cover to cover. Start by making one tiny thing compile and print the right answer.
- Pick a domain you already understand, so the language is the only new variable.
- Write the types first. If the types make sense, the functions usually write themselves.
- Read error messages literally. They are usually asking a very specific question.
- Make invalid states impossible in your data model instead of checking for them everywhere.
- Keep a project journal or checklist. "Difficult" languages reward patience more than intensity.
- Aim for *one more working program*, not mastery. Mastery is a side effect.

## Lessons learned

- **Explicit types are documentation that cannot go stale.** `Engine.node list list` says more than a variable called `weights` ever could.
- **A tiny end-to-end slice beats a broad tutorial.** Getting one derivative right taught me more than chapters of theory.
- **Model the domain with variants, then let pattern matching enumerate the work.** The compiler becomes a checklist.
- **Make invalid states unrepresentable.** A residual block that changes shape should not exist as a value in the first place.
- **Mutability is a tool, not a default.** `float ref` and `mutable value` matter because they are the exceptions.
- **Compiler errors are the cheapest code review you will ever get.** Read them literally and answer the question they ask.
- **Write down the expected answer before you print the actual one.** Debugging becomes comparison instead of guesswork.
- **Static verification pays off exactly where debugging hurts most.** Shape bugs caught before allocation cost seconds; shape bugs caught during training cost hours.
- **Zero dependencies force understanding.** When there is no library to hide behind, every layer is yours to learn.
- **Confidence comes from evidence.** A screen full of correct numbers is a better teacher than a feeling of progress.

## Closing

When I started, OCaml felt like a language designed to make me prove I knew what I was doing. After building this project, I realise that is exactly why I wanted to learn it. It caught my integer/float mistakes, my missing `rec`, my wrong tensor dimensions, and my accidental shape changes — all before the program had a chance to fail quietly in production.

DiffCaml is small. It is educational. It is not going to train a large model. But it is the first project I built where the compiler, the types, and the mathematics all agreed with each other — and where I could point to a number on the screen and know, without a doubt, that I understood how it got there. That is the moment I stopped feeling like a beginner.
