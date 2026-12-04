open Graddsl_lib
open Engine.Ops

(* ========================================================================== *)
(* Test 1: Single Neuron Forward & Backward Pass                              *)
(* Equation: L = ReLU(w * x + b)                                              *)
(* ========================================================================== *)
let test_single_neuron () =
  Printf.printf "=== 1. Testing Autograd on Single Neuron: L = ReLU(w * x + b) ===\n";
  let w = Engine.param 2.0 in
  let x = Engine.const 3.0 in
  let b = Engine.param (-1.0) in

  (* Forward expression built via custom operators *)
  let pre_act = (w *. x) +. b in
  let loss = Engine.relu pre_act in

  (* Run reverse-mode autodiff *)
  Engine.backward loss;

  Printf.printf "  Forward Value (Expected 5.0) : %.4f\n" loss.value;
  Printf.printf "  dL/dw         (Expected 3.0) : %.4f\n" !(w.grad);
  Printf.printf "  dL/db         (Expected 1.0) : %.4f\n\n" !(b.grad)

(* ========================================================================== *)
(* Test 2: Shared Node / Residual Connection (DAG Topological Sort Check)     *)
(* Equation: y = (a * a) + a  at a = 2.0                                      *)
(* Analytical derivative: dy/da = 2a + 1 = 2(2.0) + 1 = 5.0                   *)
(* ========================================================================== *)
let test_residual_dag () =
  Printf.printf "=== 2. Testing Shared Node (Residual Path): y = (a * a) + a ===\n";
  let a = Engine.param 2.0 in
  let branch = a *. a in
  let y = branch +. a in (* 'a' feeds into two branches! *)

  Engine.backward y;

  Printf.printf "  Forward Value (Expected 6.0) : %.4f\n" y.value;
  Printf.printf "  dy/da         (Expected 5.0) : %.4f\n\n" !(a.grad)

(* ========================================================================== *)
(* Test 3: Mini Imperative Gradient Descent Demo Using Pure Engine            *)
(* Goal: Minimize L = (w * 3.0 - 12.0)^2  (Optimal w should converge to 4.0)  *)
(* ========================================================================== *)
let test_mini_optimization () =
  Printf.printf "=== 3. Testing Imperative Gradient Descent Loop (Target w = 4.0) ===\n";
  let w = Engine.param 0.5 in
  let x = Engine.const 3.0 in
  let target = Engine.const 12.0 in
  let lr = 0.02 in

  for epoch = 1 to 15 do
    let pred = w *. x in
    let diff = pred -. target in
    let loss = diff ** 2.0 in

    Engine.backward loss;

    (* Imperative weight update: w := w - lr * dL/dw *)
    w.value <- Float.sub w.value (Float.mul lr !(w.grad));

    if epoch = 1 || epoch = 5 || epoch = 10 || epoch = 15 then
      Printf.printf "  Epoch %2d | Loss: %8.4f | w: %.4f | grad: %8.4f\n"
        epoch loss.value w.value !(w.grad)
  done;
  Printf.printf "\n"

(* ========================================================================== *)
(* Step 6: Testing Functional nn Library (Neuron, Layer, MLP)                 *)
(* ========================================================================== *)
let test_nn_library () =
  Printf.printf "=== 4. Testing Functional nn Library (Neuron, Layer, MLP) ===\n";
  Random.init 123;
  (* 1. Single Neuron test *)
  let n = Nn.create_neuron 3 ~nonlin:true in
  let x = [Engine.const 2.0; Engine.const 1.0; Engine.const (-1.0)] in
  let n_out = Nn.forward_neuron n x in
  Printf.printf "  %s -> Output: %.4f | Params count: %d\n"
    (Nn.string_of_neuron n) n_out.value (List.length (Nn.parameters_neuron n));

  (* 2. Single Layer test *)
  let l = Nn.create_layer 3 4 ~nonlin:true in
  let l_out = Nn.forward_layer l x in
  Printf.printf "  %s -> Outputs count: %d | Params count: %d\n"
    (Nn.string_of_layer l) (List.length l_out) (List.length (Nn.parameters_layer l));

  (* 3. Multi-Layer Perceptron (MLP) test *)
  let m = Nn.create_mlp 3 [4; 4; 1] in
  let m_out = Nn.forward_mlp_single m x in
  Printf.printf "  MLP(3, [4, 4, 1]) -> Single output: %.4f | Total params: %d\n\n"
    m_out.value (List.length (Nn.parameters_mlp m))

(* ========================================================================== *)
(* Step 7: 100-Epoch SGD Training Loop on 4-Coordinate Dataset                *)
(* ========================================================================== *)
let test_training_loop () =
  Printf.printf "=== 5. Step 7: Training Loop (4-Coordinate Dataset, 100 Epochs) ===\n";
  Optim.train_step7_demo ~epochs:100 ~lr:0.05 ~seed:42 ()

(* ========================================================================== *)
(* Step 8: Full DSL Pipeline: Verify -> Compile -> Train XOR                  *)
(* ========================================================================== *)
let test_dsl_pipeline () =
  Printf.printf "=== 6. DSL Pipeline: Static Verification -> Compilation -> XOR Training ===\n";
  let open Dsl_ast in
  let xor_architecture =
    Input 2
    >> Linear (2, 8)
    >> Activation Relu_act
    >> Residual [ Linear (8, 8); Activation Tanh_act ]
    >> Linear (8, 1)
    >> Activation Sigmoid_act
  in

  (* Phase 4: catch shape bugs before allocating any weights *)
  Verifier.verify_and_summarize xor_architecture;

  (* Phase 5: materialize weights in the verified shape *)
  Random.init 7;
  let net = Compiler.compile xor_architecture in

  (* Phase 6: train the compiled network on XOR *)
  Optim.train_xor ~epochs:2000 ~lr:0.05 net ();

  (* The verifier also rejects bad architectures at compile time *)
  Printf.printf "=== 7. Static Verifier: Rejecting Invalid Architectures ===\n";
  (try
     let bad = Input 2 >> Linear (2, 3) >> Residual [ Linear (3, 4) ] in
     Verifier.verify_and_summarize bad
   with Verifier.Invalid_Residual_Block msg ->
     Printf.printf "  Caught Invalid_Residual_Block: %s\n" msg);
  (try
     let bad = Input 2 >> Linear (3, 4) in
     Verifier.verify_and_summarize bad
   with Verifier.Shape_Mismatch msg ->
     Printf.printf "  Caught Shape_Mismatch: %s\n\n" msg)

(* ========================================================================== *)
(* Main Pipeline Execution                                                    *)
(* ========================================================================== *)
let () =
  Printf.printf "╔══════════════════════════════════════════════════════════════╗\n";
  Printf.printf "║        OCaml-GradDSL: Deep Learning & Autograd Engine        ║\n";
  Printf.printf "╚══════════════════════════════════════════════════════════════╝\n\n";

  test_single_neuron ();
  test_residual_dag ();
  test_mini_optimization ();
  test_nn_library ();
  test_training_loop ();
  test_dsl_pipeline ();

  Printf.printf "All demos completed successfully.\n"
