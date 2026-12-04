(* ========================================================================== *)
(* MODULE: Dsl_ast (Neural Architecture DSL & Pipeline Operator)              *)
(* ========================================================================== *)

type act_kind = Relu_act | Tanh_act | Sigmoid_act

type layer_spec =
  | Input of int
  | Linear of int * int
  | Activation of act_kind
  | Residual of layer_spec list
  | Sequential of layer_spec list

let ( >> ) (l1 : layer_spec) (l2 : layer_spec) : layer_spec =
  match l1, l2 with
  | Sequential s1, Sequential s2 -> Sequential (s1 @ s2)
  | Sequential s1, _ -> Sequential (s1 @ [l2])
  | _, Sequential s2 -> Sequential (l1 :: s2)
  | _, _ -> Sequential [l1; l2]
