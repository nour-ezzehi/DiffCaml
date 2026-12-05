# My Journey with OCaml (Short Version)

I came to OCaml expecting a difficult, academic language and found something better: a language that makes every design decision explicit. My first `+` instead of `+.` taught me the rule of the whole journey — the compiler is not fighting me, it is asking a very specific question.

Instead of "learning OCaml," I gave myself a problem with checkable answers: reimplementing a tiny autograd engine. With `L = ReLU(w*x + b)`, I knew the answer was `5.0` and `dL/dw = 3.0`. When those numbers appeared, I knew I understood the code, not just the syntax. From there I built in vertical slices: scalar autograd, vector operations, a neural-network DSL, a static shape verifier, a compiler, and an SGD training loop.

**DiffCaml** is the result: a zero-dependency deep learning compiler in pure OCaml. A network is declared as `Input 2 >> Linear (2, 8) >> Activation Relu_act >> Residual [...] >> Linear (8, 1) >> Activation Sigmoid_act`. The verifier tracks dimensions before any weights are allocated and raises `Shape_Mismatch` or `Invalid_Residual_Block` on bad designs. The compiler lowers the verified AST into `Engine.param` matrices, and the training loop learns XOR — loss `1.20 → 0.0019`, all four predictions correct.

What changed was not that OCaml got easier; it was that I started writing OCaml-shaped code: variants instead of flags, pattern matching instead of conditionals, folds instead of index loops, and mutation only in the two places that need it. My biggest lesson: a hard language is often just an honest one, and the fastest way to get comfortable is to build something small that you can prove works.

*Full post: `my-journey-with-ocaml.md`*
