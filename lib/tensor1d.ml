(* ========================================================================== *)
(* MODULE: Tensor1d (1D Vector & Matrix operations over Engine.node)          *)
(* ========================================================================== *)

let dot (v1 : Engine.node list) (v2 : Engine.node list) : Engine.node =
  if List.length v1 <> List.length v2 then
    invalid_arg (Printf.sprintf "Tensor1d.dot: vector dimension mismatch (%d vs %d)"
                   (List.length v1) (List.length v2));
  let open Engine.Ops in
  let prods = List.map2 ( *. ) v1 v2 in
  match prods with
  | [] -> Engine.const 0.0
  | hd :: tl -> List.fold_left ( +. ) hd tl

let add_vec (v1 : Engine.node list) (v2 : Engine.node list) : Engine.node list =
  if List.length v1 <> List.length v2 then
    invalid_arg "Tensor1d.add_vec: vector dimension mismatch";
  let open Engine.Ops in
  List.map2 ( +. ) v1 v2

let mat_vec_mul (m : Engine.node list list) (v : Engine.node list) : Engine.node list =
  List.map (fun row -> dot row v) m
