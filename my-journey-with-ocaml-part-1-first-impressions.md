# My Journey with OCaml — Part 1: Why It Felt Impossible

*Part 1 of 3. Next: [Part 2 — Learning to Work With It](my-journey-with-ocaml-part-2-learning-to-work-with-it.md). Full post: [My Journey with OCaml](my-journey-with-ocaml.md).*

My first encounter with OCaml felt like being handed a map with no labels. I was used to languages that quietly fill in the blanks: converting an integer to a float, letting a variable change type, guessing what I meant from context. OCaml does none of that.

The first time I tried to add two floats, I wrote `+` and the compiler told me I meant `+.`. My first reaction was *oh, come on.* A few minutes later it clicked: the compiler had caught a real mistake before the program ever ran.

That became the theme of the whole journey. OCaml is not difficult because it is complicated; it is difficult because it is **explicit**. It makes you say what you mean:

- Is this a `float` or an `int`? (`+.` versus `+`)
- Is this value allowed to change? (`mutable`, `ref`, `<-`)
- Is this list empty? (pattern matching forces the answer)
- Can this function call itself? (`let rec` must be declared)
- How does this type refer to itself? (`type op = ... and node = ...`)

Then there was the tooling: `dune` to build, `opam` to manage the switch, `.ml` files, and a toplevel where you end expressions with `;;`. I remember thinking: *how do people write anything in this?*

## The mistake I nearly made

I almost sat down to "learn OCaml" in the abstract. That lasted about half an hour. What actually worked was giving myself a concrete problem with **known answers**, so that whenever I got lost I could check a number instead of guessing.

I chose to reimplement the core of micrograd: a tiny scalar autograd engine. It is a perfect first OCaml project because it is small, mathematical, and full of assertions you can verify by hand. Build `L = ReLU(w * x + b)` with `w = 2`, `x = 3`, `b = -1`, and the forward value must be `5.0`, `dL/dw` must be `3.0`, `dL/db` must be `1.0`.

When those numbers first appeared on screen, I knew my understanding of the code was correct — not merely that it compiled. That is a feeling I had never got from just "finishing a tutorial."

## The first rule I made

**Never move to the next phase until the current one prints its expected numbers.** I wrote the expectations directly into the demo code:

```ocaml
Printf.printf "  dL/dw  (Expected 3.0) : %.4f\n" !(w.grad);
```

That one habit did more for my confidence than any language feature I learned in the first week. It turned debugging into a comparison: expected versus actual. No vague sense of "something is wrong somewhere."

Looking back, the difficulty was never the language itself. It was the absence of a feedback loop. Once I had numbers I could trust, OCaml stopped being intimidating and started being useful. The language did not get easier — I just got a way to check whether I was right.
