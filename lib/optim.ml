(* ========================================================================== *)
(* MODULE: Optim (Loss Functions, Optimizers & Step 7 Training Loop)          *)
(* ========================================================================== *)

(* ========================================================================== *)
(* Loss Functions                                                             *)
(* ========================================================================== *)

(* Sum of squared differences: L = sum (y_pred - y_target)^2 *)
let mse_loss (ypred : Engine.node list) (ytarget : Engine.node list) : Engine.node =
  if List.length ypred <> List.length ytarget then
    invalid_arg "mse_loss: ypred and ytarget must have identical lengths";
  let open Engine.Ops in
  let diff_sqs =
    List.map2 (fun pred target ->
      let diff = pred -. target in
      diff ** 2.0
    ) ypred ytarget
  in
  match diff_sqs with
  | [] -> Engine.const 0.0
  | hd :: tl -> List.fold_left ( +. ) hd tl

(* Max-margin (Hinge) loss: L = sum max(0.0, 1.0 - y_target * y_pred) *)
let max_margin_loss (ypred : Engine.node list) (ytarget : Engine.node list) : Engine.node =
  if List.length ypred <> List.length ytarget then
    invalid_arg "max_margin_loss: ypred and ytarget must have identical lengths";
  let open Engine.Ops in
  let margin_terms =
    List.map2 (fun pred target ->
      let one = Engine.const 1.0 in
      let margin = one -. (target *. pred) in
      Engine.relu margin
    ) ypred ytarget
  in
  match margin_terms with
  | [] -> Engine.const 0.0
  | hd :: tl -> List.fold_left ( +. ) hd tl

(* ========================================================================== *)
(* Optimization Primitives                                                    *)
(* ========================================================================== *)

(* Zero all gradients on parameter nodes *)
let zero_grad (params : Engine.node list) : unit =
  List.iter (fun (p : Engine.node) -> p.grad := 0.0) params

(* Stochastic Gradient Descent (SGD) parameter update step: p := p - lr * grad *)
let sgd_step (params : Engine.node list) (lr : float) : unit =
  List.iter (fun (p : Engine.node) ->
    p.value <- Float.sub p.value (Float.mul lr !(p.grad))
  ) params

(* ========================================================================== *)
(* Compiled DSL Network Training (XOR)                                        *)
(* ========================================================================== *)

(* XOR dataset: 2 inputs in {0,1}, labels also in {0,1} *)
let xor_xs = [
  [0.0; 0.0];
  [0.0; 1.0];
  [1.0; 0.0];
  [1.0; 1.0];
]

let xor_ys = [0.0; 1.0; 1.0; 0.0]

(* Structured result, also used by the JSON CLI for the hosted demo *)
type train_result = {
  epochs : int;
  lr : float;
  initial_predictions : float list;
  final_predictions : float list;
  loss_history : (int * float) list;
}

(* Generic training loop for a compiled network:                        *)
(* forward -> loss -> Engine.backward -> sgd_step, repeated for epochs. *)
let train_net ?(epochs : int = 2000) ?(lr : float = 0.05)
    (net : Compiler.compiled_layer list)
    (xs : float list list) (ys : float list) : train_result =
  if List.length xs <> List.length ys then
    invalid_arg "train_net: xs and ys must have identical lengths";

  let params = Compiler.parameters net in
  let dataset = List.map2 (fun x y -> (List.map Engine.const x, y)) xs ys in

  (* Forward pass on every sample, returning the single output node *)
  let forward_all () =
    List.map (fun (x_nodes, _) ->
      match Compiler.forward net x_nodes with
      | [out] -> out
      | _ -> failwith "train_net: network must produce exactly one output"
    ) dataset
  in

  let initial_preds = List.map (fun (n : Engine.node) -> n.value) (forward_all ()) in
  let history = ref [] in
  let sample_every = max 1 (epochs / 50) in

  for epoch = 1 to epochs do
    (* 1. Forward Pass *)
    let ypreds = forward_all () in
    let ytargets = List.map (fun (_, y) -> Engine.const y) dataset in
    let loss = mse_loss ypreds ytargets in

    (* 2. Zero Grad *)
    zero_grad params;

    (* 3. Backward Pass *)
    Engine.backward loss;

    (* 4. Update Weights *)
    let current_lr =
      lr *. (1.0 -. 0.5 *. (float_of_int (epoch - 1) /. float_of_int epochs))
    in
    sgd_step params current_lr;

    (* Keep ~50 points so the hosted UI can draw a loss curve *)
    if epoch = 1 || epoch mod sample_every = 0 || epoch = epochs then
      history := (epoch, loss.value) :: !history
  done;

  let final_preds = List.map (fun (n : Engine.node) -> n.value) (forward_all ()) in
  {
    epochs;
    lr;
    initial_predictions = initial_preds;
    final_predictions = final_preds;
    loss_history = List.rev !history;
  }

let print_train_result (result : train_result) (ys : float list) : unit =
  Printf.printf "--- Pre-Training Predictions ---\n";
  List.iter2 (fun target pred ->
    Printf.printf "  Target: %5.1f | Initial Prediction: %7.4f\n" target pred
  ) ys result.initial_predictions;
  Printf.printf "\n--- Starting SGD Training Loop (%d Epochs) ---\n" result.epochs;

  List.iter (fun (epoch, loss) ->
    if epoch = 1 || epoch = result.epochs / 2 || epoch = result.epochs then begin
      let current_lr =
        result.lr *.
        (1.0 -. 0.5 *. (float_of_int (epoch - 1) /. float_of_int result.epochs))
      in
      Printf.printf "  Epoch %4d / %4d | Loss: %8.5f | lr: %.4f\n"
        epoch result.epochs loss current_lr
    end
  ) result.loss_history;

  Printf.printf "\n--- Post-Training Results (After %d Epochs) ---\n" result.epochs;
  List.iter2 (fun target pred ->
    let predicted = if pred > 0.5 then 1.0 else 0.0 in
    let status = if predicted = target then "[CORRECT]" else "[INCORRECT]" in
    Printf.printf "  Target: %5.1f | Final Prediction: %7.4f  %s\n"
      target pred status
  ) ys result.final_predictions;
  Printf.printf "==================================================================\n\n"

let train_net_demo ?(epochs : int = 2000) ?(lr : float = 0.05)
    (net : Compiler.compiled_layer list)
    (xs : float list list) (ys : float list) () : unit =
  print_train_result (train_net ~epochs ~lr net xs ys) ys

(* Convenience wrapper: train a compiled network on XOR *)
let train_xor ?(epochs : int = 2000) ?(lr : float = 0.05)
    (net : Compiler.compiled_layer list) () : unit =
  train_net_demo ~epochs ~lr net xor_xs xor_ys ()

(* ========================================================================== *)
(* Step 7: Classic Micrograd 4-Coordinate Training Demo                       *)
(* ========================================================================== *)

(* Dataset: 4 coordinates in R^3 and their binary targets (+1.0 / -1.0) *)
let default_xs = [
  [ 2.0;  3.0; -1.0];
  [ 3.0; -1.0;  0.5];
  [ 0.5;  1.0;  1.0];
  [ 1.0;  1.0; -1.0];
]

let default_ys = [1.0; -1.0; -1.0; 1.0]

let train_step7_demo ?(epochs : int = 100) ?(lr : float = 0.05) ?(seed : int = 42) () : unit =
  Random.init seed;
  Printf.printf "==================================================================\n";
  Printf.printf "Step 6 & 7: Functional NN Architecture & SGD Training Loop in OCaml\n";
  Printf.printf "==================================================================\n";

  (* Instantiate the Functional MLP (3 inputs -> Layer(4) -> Layer(4) -> Layer(1)) *)
  let model = Nn.create_mlp 3 [4; 4; 1] ~output_nonlin:true in
  let params = Nn.parameters_mlp model in
  Printf.printf "Model architecture:\n%s\n" (Nn.string_of_mlp model);
  Printf.printf "Total trainable parameters: %d\n\n" (List.length params);

  (* Convert input floats to Engine.const nodes and targets to Engine.const nodes *)
  let dataset =
    List.map2 (fun x y ->
      (List.map Engine.const x, Engine.const y)
    ) default_xs default_ys
  in
  let target_nodes = List.map snd dataset in

  (* Evaluation helper *)
  let evaluate () =
    List.map (fun (x_nodes, _) -> (Nn.forward_mlp_single model x_nodes).value) dataset
  in

  let initial_preds = evaluate () in
  Printf.printf "--- Pre-Training Predictions ---\n";
  List.iter2 (fun target pred ->
    Printf.printf "  Target: %5.1f | Initial Prediction: %7.4f\n" target pred
  ) default_ys initial_preds;
  Printf.printf "\n--- Starting SGD Training Loop (%d Epochs) ---\n" epochs;

  for epoch = 1 to epochs do
    (* 1. Forward Pass: Push data through MLP and calculate Loss *)
    let ypreds = List.map (fun (x_nodes, _) -> Nn.forward_mlp_single model x_nodes) dataset in
    let loss = mse_loss ypreds target_nodes in

    (* 2. Zero Grad: Reset all gradients to zero *)
    zero_grad params;

    (* 3. Backward Pass: Backpropagate dL/d(parameters) *)
    Engine.backward loss;

    (* 4. Update Weights: Imperatively update parameters using p.value -= lr * p.grad *)
    let current_lr = lr *. (1.0 -. 0.5 *. (float_of_int (epoch - 1) /. float_of_int epochs)) in
    sgd_step params current_lr;

    (* Log progress at key milestones *)
    if epoch = 1 || epoch = 10 || epoch = 25 || epoch = 50 || epoch = 75 || epoch = 100 then
      Printf.printf "  Epoch %3d / %3d | Loss: %8.5f | lr: %.4f\n"
        epoch epochs loss.value current_lr
  done;

  let final_preds = evaluate () in
  Printf.printf "\n--- Post-Training Results (After %d Epochs) ---\n" epochs;
  List.iter2 (fun target pred ->
    let status = if (target > 0.0 && pred > 0.0) || (target < 0.0 && pred < 0.0)
                 then "[CORRECT]" else "[INCORRECT]" in
    Printf.printf "  Target: %5.1f | Final Prediction: %7.4f  %s\n" target pred status
  ) default_ys final_preds;
  Printf.printf "==================================================================\n\n"
