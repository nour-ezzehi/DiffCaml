(* ========================================================================== *)
(* MODULE: Verifier (Static Shape Checker & ASCII Table Summary)              *)
(* ========================================================================== *)

exception Shape_Mismatch of string
exception Invalid_Residual_Block of string

(* One row of the ASCII summary table *)
type row = {
  name : string;
  in_dim : int;
  out_dim : int;
  params : int;
}

(* The full result of a successful verification *)
type summary = {
  rows : row list;
  final_dim : int;
  total_params : int;
}

let name_of_spec (l : Dsl_ast.layer_spec) : string =
  match l with
  | Dsl_ast.Input n -> Printf.sprintf "Input(%d)" n
  | Dsl_ast.Linear (i, o) -> Printf.sprintf "Linear(%d->%d)" i o
  | Dsl_ast.Activation Dsl_ast.Relu_act -> "Activation(ReLU)"
  | Dsl_ast.Activation Dsl_ast.Tanh_act -> "Activation(Tanh)"
  | Dsl_ast.Activation Dsl_ast.Sigmoid_act -> "Activation(Sigmoid)"
  | Dsl_ast.Residual _ -> "Residual"
  | Dsl_ast.Sequential _ -> "Sequential"

(* Walks the AST while tracking the current dimension.                 *)
(* Raises before any weights are allocated if the shapes are bad.       *)
let verify (spec : Dsl_ast.layer_spec) : summary =
  let rows = ref [] in
  let total_params = ref 0 in

  let add_row name in_dim out_dim params =
    rows := { name; in_dim; out_dim; params } :: !rows;
    total_params := !total_params + params
  in

  let rec walk (dim : int) (l : Dsl_ast.layer_spec) : int =
    match l with
    | Dsl_ast.Input n ->
        if n <= 0 then
          raise (Shape_Mismatch "Input: dimension must be positive");
        add_row (name_of_spec l) dim n 0;
        n
    | Dsl_ast.Linear (i, o) ->
        if i <> dim then
          raise (Shape_Mismatch
                   (Printf.sprintf "Linear(%d->%d): expected input dim %d, got %d"
                      i o dim i));
        let params = (i * o) + o in
        add_row (name_of_spec l) dim o params;
        o
    | Dsl_ast.Activation _ ->
        add_row (name_of_spec l) dim dim 0;
        dim
    | Dsl_ast.Residual sub ->
        let out_dim = walk_list dim sub in
        if out_dim <> dim then
          raise (Invalid_Residual_Block
                   (Printf.sprintf
                      "Residual block changes dimension (%d -> %d); it must preserve its input"
                      dim out_dim));
        add_row (Printf.sprintf "Residual[%d layers]" (List.length sub)) dim out_dim 0;
        dim
    | Dsl_ast.Sequential layers ->
        walk_list dim layers

  and walk_list dim layers =
    List.fold_left walk dim layers
  in

  let final_dim = walk 0 spec in
  { rows = List.rev !rows; final_dim; total_params = !total_params }

let print_summary (s : summary) : unit =
  Printf.printf "\n=== Static Shape Verification: PASSED ===\n";
  Printf.printf "+--------------------------+----------+----------+--------+\n";
  Printf.printf "| %-24s | %8s | %8s | %6s |\n" "Layer" "In" "Out" "Params";
  Printf.printf "+--------------------------+----------+----------+--------+\n";
  List.iter (fun r ->
    Printf.printf "| %-24s | %8d | %8d | %6d |\n"
      r.name r.in_dim r.out_dim r.params
  ) s.rows;
  Printf.printf "+--------------------------+----------+----------+--------+\n";
  Printf.printf "  Final output dimension     : %d\n" s.final_dim;
  Printf.printf "  Total trainable parameters : %d\n\n" s.total_params

let verify_and_summarize (spec : Dsl_ast.layer_spec) : unit =
  print_summary (verify spec)
