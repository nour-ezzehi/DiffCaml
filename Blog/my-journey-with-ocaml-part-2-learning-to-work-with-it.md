# My Journey with OCaml — Part 2: Learning to Work With It

*Part 2 of 3. Previous: [Part 1 — First Impressions](my-journey-with-ocaml-part-1-first-impressions.md). Next: [Part 3 — DiffCaml](my-journey-with-ocaml-part-3-building-diffcaml.md).*

The turning point in my understanding was a single type definition:

```ocaml
type op =
  | Const | Param
  | Add of node * node
  | Sub of node * node
  | Mul of node * node
  | Pow of node * float
  | Relu of node | Tanh of node | Sigmoid of node

and node = {
  id : int;
  mutable value : float;
  grad : float ref;
  op : op;
}
```

I had never needed a type that refers to itself before. Once I understood that `op` describes *how a value was produced* and `node` describes *the value itself*, everything else followed. Differentiation became pattern matching:

```ocaml
| Mul (a, b) ->
    a.grad := !(a.grad) +. (g *. b.value);
    b.grad := !(b.grad) +. (g *. a.value)
```

No class hierarchy, no string tags, no null checks. The shape of the data told me which cases I had to handle, and the compiler warned me if I missed one.

## The shared-node problem

The hardest correctness detail was that one node can feed two branches: `y = (a * a) + a`. A naive traversal would either visit `a` twice or count its gradient once. I fixed it by tracking visits by unique ID during a depth-first sort:

```ocaml
let rec dfs (n : node) =
  if not (List.mem n.id !visited) then begin
    visited := n.id :: !visited;
    List.iter dfs (parents n);
    order := n :: !order
  end
```

Each node appears exactly once in the order; gradients still accumulate through every path that reaches it. The check `dy/da = 2a + 1 = 5.0` at `a = 2` confirmed it.

## Learning to read the compiler

Early on, errors felt like walls. Later they felt like questions. Two I remember clearly:

- `Unbound value forward_layer` inside my compiler — the residual case called the function recursively, so the definition needed `rec`.
- `Unbound record field value` in the training loop — OCaml could not infer that a function returned `Engine.node list`, so I annotated the lambda: `(n : Engine.node) -> n.value`.

Neither was mysterious once I read it literally. I started treating compiler messages as a very patient reviewer who never gets tired and never misses a case.

## Writing OCaml-shaped code

My first code looked like Python written in OCaml: long functions, mutable accumulators, `if` chains, loops over indices. As I got more comfortable, it changed shape:

- variants instead of flags and string enums;
- `List.map2`, `List.fold_left`, `List.concat_map` instead of index loops;
- pattern matching instead of conditional cascades;
- small functions that compose instead of one big procedure;
- mutation only where it is genuinely needed.

That last point matters. `mutable value` exists because an optimizer must update weights in place. `grad : float ref` exists because gradients from several paths must accumulate. Those two fields are the *only* mutation in the engine. OCaml made that boundary visible in the type, which is something I had never experienced in a language where everything is mutable by default.

## Vertical slices and a written roadmap

Instead of reading about modules and folds in isolation, I turned the project README into a checklist: autograd → vectors → DSL → verifier → compiler → trainer. Each phase produced something runnable. Each phase had to print the right numbers before I moved on.

That external checklist mattered more than I expected. It gave me a next step when I came back the next day, and checking a box gave me the momentum to keep going.

By the end of this phase I had not become an expert. I had become someone who could look at a compiler error, answer it, and keep building. That is the real meaning of "getting good" in a difficult language.
