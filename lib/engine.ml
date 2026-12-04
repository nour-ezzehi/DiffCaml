(* ========================================================================== *)
(* MODULE: Engine (Scalar Reverse-Mode Automatic Differentiation)             *)
(* ========================================================================== *)

type op =
  | Const
  | Param
  | Add of node * node
  | Sub of node * node
  | Mul of node * node
  | Pow of node * float
  | Relu of node
  | Tanh of node
  | Sigmoid of node

and node = {
  id : int;
  mutable value : float; (* Mutable so optimizers can update weights in-place *)
  grad : float ref;      (* Mutable reference for accumulating dL/d(node)     *)
  op : op;
}

(* Global counter for unique node IDs (used in topological sort) *)
let next_id = ref 0
let fresh_id () =
  let id = !next_id in
  incr next_id;
  id

(* Constructors for leaf nodes *)
let const (v : float) : node =
  { id = fresh_id (); value = v; grad = ref 0.0; op = Const }

let param (v : float) : node =
  { id = fresh_id (); value = v; grad = ref 0.0; op = Param }

(* ========================================================================== *)
(* Forward Mathematical Operations & Custom Operators                         *)
(* ========================================================================== *)

let add (a : node) (b : node) : node =
  { id = fresh_id (); value = a.value +. b.value; grad = ref 0.0; op = Add (a, b) }

let sub (a : node) (b : node) : node =
  { id = fresh_id (); value = a.value -. b.value; grad = ref 0.0; op = Sub (a, b) }

let mul (a : node) (b : node) : node =
  { id = fresh_id (); value = a.value *. b.value; grad = ref 0.0; op = Mul (a, b) }

let pow (a : node) (n : float) : node =
  { id = fresh_id (); value = a.value ** n; grad = ref 0.0; op = Pow (a, n) }

let relu (a : node) : node =
  let v = if a.value > 0.0 then a.value else 0.0 in
  { id = fresh_id (); value = v; grad = ref 0.0; op = Relu a }

let tanh_node (a : node) : node =
  { id = fresh_id (); value = tanh a.value; grad = ref 0.0; op = Tanh a }

let sigmoid (a : node) : node =
  let v = 1.0 /. (1.0 +. exp (-. a.value)) in
  { id = fresh_id (); value = v; grad = ref 0.0; op = Sigmoid a }

(* Custom Infix Operators inside a submodule for clean opening *)
module Ops = struct
  let ( +. ) = add
  let ( -. ) = sub
  let ( *. ) = mul
  let ( ** ) = pow
end

(* ========================================================================== *)
(* Topological Sort & Backward Pass (Chain Rule)                              *)
(* ========================================================================== *)

(* Helper to extract parent nodes of any operation *)
let parents (n : node) : node list =
  match n.op with
  | Const | Param -> []
  | Add (a, b) | Sub (a, b) | Mul (a, b) -> [a; b]
  | Pow (a, _) | Relu a | Tanh a | Sigmoid a -> [a]

(* Builds a topological ordering of the computation graph from root to leaves *)
let topo_sort (root : node) : node list =
  let visited = ref [] in
  let order = ref [] in
  let rec dfs (n : node) =
    if not (List.mem n.id !visited) then begin
      visited := n.id :: !visited;
      List.iter dfs (parents n);
      order := n :: !order
    end
  in
  dfs root;
  !order (* Returns list with root at the head and leaves at the tail *)

(* Propagates gradients from a single node to its immediate parents *)
let propagate_step (n : node) : unit =
  let g = !(n.grad) in
  match n.op with
  | Const | Param -> ()
  | Add (a, b) ->
      a.grad := !(a.grad) +. g;
      b.grad := !(b.grad) +. g
  | Sub (a, b) ->
      a.grad := !(a.grad) +. g;
      b.grad := !(b.grad) -. g
  | Mul (a, b) ->
      a.grad := !(a.grad) +. (g *. b.value);
      b.grad := !(b.grad) +. (g *. a.value)
  | Pow (a, k) ->
      let local_deriv = k *. (a.value ** (k -. 1.0)) in
      a.grad := !(a.grad) +. (g *. local_deriv)
  | Relu a ->
      let local_deriv = if a.value > 0.0 then 1.0 else 0.0 in
      a.grad := !(a.grad) +. (g *. local_deriv)
  | Tanh a ->
      (* d/dx tanh(x) = 1 - tanh^2(x) *)
      let local_deriv = 1.0 -. (n.value *. n.value) in
      a.grad := !(a.grad) +. (g *. local_deriv)
  | Sigmoid a ->
      (* d/dx sig(x) = sig(x) * (1 - sig(x)) *)
      let local_deriv = n.value *. (1.0 -. n.value) in
      a.grad := !(a.grad) +. (g *. local_deriv)

(* Resets all gradients in the graph to 0.0 *)
let zero_grad (root : node) : unit =
  let sorted = topo_sort root in
  List.iter (fun n -> n.grad := 0.0) sorted

(* Executes full reverse-mode automatic differentiation *)
let backward (root : node) : unit =
  let sorted = topo_sort root in
  List.iter (fun n -> n.grad := 0.0) sorted;
  root.grad := 1.0; (* Base case: dL/dL = 1.0 *)
  List.iter propagate_step sorted
