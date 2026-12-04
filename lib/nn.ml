(* ========================================================================== *)
(* MODULE: Nn (Pure Functional Neural Network Library on top of Engine)       *)
(* ========================================================================== *)

(* ========================================================================== *)
(* Pure Data Records (State separated from Logic)                             *)
(* ========================================================================== *)

type neuron = {
  w : Engine.node list;
  b : Engine.node;
  nonlin : bool;
}

type layer = {
  neurons : neuron list;
}

type mlp = {
  layers : layer list;
}

(* ========================================================================== *)
(* Functional Constructors (Initialization Functions)                         *)
(* ========================================================================== *)

let random_weight () : float =
  Random.float 2.0 -. 1.0

let create_neuron ?(nonlin = true) (nin : int) : neuron =
  let w = List.init nin (fun _ -> Engine.param (random_weight ())) in
  let b = Engine.param 0.0 in
  { w; b; nonlin }

let create_layer ?(nonlin = true) (nin : int) (nout : int) : layer =
  let neurons = List.init nout (fun _ -> create_neuron ~nonlin nin) in
  { neurons }

let create_mlp ?(output_nonlin = true) (nin : int) (nouts : int list) : mlp =
  let sz = nin :: nouts in
  let total_layers = List.length nouts in
  let layers =
    List.init total_layers (fun i ->
      let l_in = List.nth sz i in
      let l_out = List.nth sz (i + 1) in
      let is_last = (i = total_layers - 1) in
      let nonlin = if is_last then output_nonlin else true in
      create_layer ~nonlin l_in l_out
    )
  in
  { layers }

(* ========================================================================== *)
(* Pure Forward Passes                                                        *)
(* ========================================================================== *)

let forward_neuron (n : neuron) (x : Engine.node list) : Engine.node =
  if List.length x <> List.length n.w then
    invalid_arg (Printf.sprintf "forward_neuron: expected %d inputs, got %d"
                   (List.length n.w) (List.length x));
  let open Engine.Ops in
  let products = List.map2 ( *. ) n.w x in
  let act = List.fold_left ( +. ) n.b products in
  if n.nonlin then Engine.tanh_node act else act

let forward_layer (l : layer) (x : Engine.node list) : Engine.node list =
  List.map (fun n -> forward_neuron n x) l.neurons

let forward_mlp (m : mlp) (x : Engine.node list) : Engine.node list =
  List.fold_left (fun curr_x l -> forward_layer l curr_x) x m.layers

let forward_mlp_single (m : mlp) (x : Engine.node list) : Engine.node =
  match forward_mlp m x with
  | [out] -> out
  | [] -> failwith "forward_mlp_single: MLP produced no output"
  | _ -> failwith "forward_mlp_single: output dimension is greater than 1; use forward_mlp"

(* ========================================================================== *)
(* Parameter Extraction (Flat lists via List.concat_map)                      *)
(* ========================================================================== *)

let parameters_neuron (n : neuron) : Engine.node list =
  n.w @ [n.b]

let parameters_layer (l : layer) : Engine.node list =
  List.concat_map parameters_neuron l.neurons

let parameters_mlp (m : mlp) : Engine.node list =
  List.concat_map parameters_layer m.layers

(* ========================================================================== *)
(* Pretty-Printing Helpers                                                    *)
(* ========================================================================== *)

let string_of_neuron (n : neuron) : string =
  Printf.sprintf "Neuron(inputs=%d, nonlin=%b)" (List.length n.w) n.nonlin

let string_of_layer (l : layer) : string =
  Printf.sprintf "Layer(nin=%d, nout=%d)"
    (match l.neurons with [] -> 0 | n :: _ -> List.length n.w)
    (List.length l.neurons)

let string_of_mlp (m : mlp) : string =
  let layer_descs = List.map string_of_layer m.layers in
  Printf.sprintf "MLP([\n  %s\n])" (String.concat ",\n  " layer_descs)
