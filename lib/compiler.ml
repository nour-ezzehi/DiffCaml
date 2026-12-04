(* ========================================================================== *)
(* MODULE: Compiler (Lower a verified AST into Engine.node matrices)          *)
(* ========================================================================== *)

open Dsl_ast

(* A compiled layer holds real Engine nodes, so gradients can flow back      *)
(* into the same weights the optimizer mutates.                              *)
type compiled_layer =
  | Dense of { w : Engine.node list list; b : Engine.node list }
  | Act of act_kind
  | Skip of compiled_layer list  (* residual: output = input + sublayers(input) *)

let random_weight () : float =
  Random.float 2.0 -. 1.0

(* Linear(nin, nout) -> nout rows of nin weights, plus one bias per row *)
let rec compile (spec : layer_spec) : compiled_layer list =
  match spec with
  | Input _ -> []
  | Linear (nin, nout) ->
      let w = List.init nout (fun _ ->
        List.init nin (fun _ -> Engine.param (random_weight ()))
      ) in
      let b = List.init nout (fun _ -> Engine.param 0.0) in
      [ Dense { w; b } ]
  | Activation k -> [ Act k ]
  | Residual sub -> [ Skip (List.concat_map compile sub) ]
  | Sequential layers -> List.concat_map compile layers

let activate (k : act_kind) (x : Engine.node list) : Engine.node list =
  match k with
  | Relu_act -> List.map Engine.relu x
  | Tanh_act -> List.map Engine.tanh_node x
  | Sigmoid_act -> List.map Engine.sigmoid x

let rec forward_layer (l : compiled_layer) (x : Engine.node list) : Engine.node list =
  match l with
  | Dense { w; b } ->
      List.map2 (fun row bias -> Engine.add (Tensor1d.dot row x) bias) w b
  | Act k -> activate k x
  | Skip sub ->
      let out = List.fold_left (fun curr l -> forward_layer l curr) x sub in
      Tensor1d.add_vec x out  (* residual skip connection *)

let forward (net : compiled_layer list) (x : Engine.node list) : Engine.node list =
  List.fold_left (fun curr l -> forward_layer l curr) x net

(* Flatten every weight and bias node so the optimizer can update them *)
let rec parameters_layer (l : compiled_layer) : Engine.node list =
  match l with
  | Dense { w; b } -> List.concat w @ b
  | Act _ -> []
  | Skip sub -> List.concat_map parameters_layer sub

let parameters (net : compiled_layer list) : Engine.node list =
  List.concat_map parameters_layer net
