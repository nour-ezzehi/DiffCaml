(* ========================================================================== *)
(* MODULE: Api (Shared JSON runner for CLI and browser builds)                 *)
(* ========================================================================== *)

type config = {
  epochs : int;
  lr : float;
  architecture : string;
  seed : int;
}

let default_config = {
  epochs = 2000;
  lr = 0.05;
  architecture = "xor-residual";
  seed = 7;
}

let architecture (name : string) : Dsl_ast.layer_spec =
  let open Dsl_ast in
  match name with
  | "xor-mlp" ->
      Input 2 >> Linear (2, 4) >> Activation Tanh_act
      >> Linear (4, 1) >> Activation Sigmoid_act
  | "xor-deep" ->
      Input 2 >> Linear (2, 8) >> Activation Relu_act
      >> Linear (8, 8) >> Activation Tanh_act
      >> Linear (8, 1) >> Activation Sigmoid_act
  | "xor-residual" ->
      Input 2 >> Linear (2, 8) >> Activation Relu_act
      >> Residual [ Linear (8, 8); Activation Tanh_act ]
      >> Linear (8, 1) >> Activation Sigmoid_act
  | "invalid-residual" ->
      Input 2 >> Linear (2, 3) >> Residual [ Linear (3, 4) ] >> Linear (4, 1)
  | name -> invalid_arg (Printf.sprintf "unknown architecture: %s" name)

(* Minimal JSON encoding, no dependency needed *)
let json_string (s : string) : string =
  let b = Buffer.create (String.length s + 2) in
  Buffer.add_char b '"';
  String.iter (fun c ->
    match c with
    | '"' -> Buffer.add_string b "\\\""
    | '\\' -> Buffer.add_string b "\\\\"
    | '\n' -> Buffer.add_string b "\\n"
    | '\r' -> Buffer.add_string b "\\r"
    | '\t' -> Buffer.add_string b "\\t"
    | c when Char.code c < 32 -> Printf.bprintf b "\\u%04x" (Char.code c)
    | c -> Buffer.add_char b c
  ) s;
  Buffer.add_char b '"';
  Buffer.contents b

let json_float (f : float) : string =
  Printf.sprintf "%.6g" f

let json_floats (xs : float list) : string =
  "[" ^ String.concat "," (List.map json_float xs) ^ "]"

let json_history (h : (int * float) list) : string =
  "[" ^ String.concat ","
    (List.map (fun (epoch, loss) ->
       Printf.sprintf "[%d,%s]" epoch (json_float loss)
     ) h)
  ^ "]"

let json_row (r : Verifier.row) : string =
  Printf.sprintf "{\"layer\":%s,\"in\":%d,\"out\":%d,\"params\":%d}"
    (json_string r.name) r.in_dim r.out_dim r.params

let json_table (rows : Verifier.row list) : string =
  "[" ^ String.concat "," (List.map json_row rows) ^ "]"

let json_of_fields (fields : string list) : string =
  "{" ^ String.concat ",\n  " fields ^ "}"

let error_json (msg : string) : string =
  json_of_fields [
    "\"verified\":false";
    Printf.sprintf "\"error\":%s" (json_string msg);
  ]

(* Runs the full verify -> compile -> train pipeline and returns JSON *)
let run (cfg : config) : string =
  try
    if cfg.epochs <= 0 then failwith "epochs must be positive";
    if cfg.lr <= 0.0 then failwith "lr must be positive";

    let spec = architecture cfg.architecture in
    let summary = Verifier.verify spec in
    Random.init cfg.seed;
    let net = Compiler.compile spec in
    let result =
      Optim.train_net ~epochs:cfg.epochs ~lr:cfg.lr
        net Optim.xor_xs Optim.xor_ys
    in

    let targets = Optim.xor_ys in
    let correct =
      List.map2 (fun target pred ->
        let predicted = if pred > 0.5 then 1.0 else 0.0 in
        if predicted = target then 1 else 0
      ) targets result.final_predictions
      |> List.fold_left ( + ) 0
    in

    json_of_fields [
      Printf.sprintf "\"architecture\":%s" (json_string cfg.architecture);
      Printf.sprintf "\"epochs\":%d" cfg.epochs;
      Printf.sprintf "\"lr\":%s" (json_float cfg.lr);
      Printf.sprintf "\"seed\":%d" cfg.seed;
      "\"verified\":true";
      "\"error\":null";
      Printf.sprintf "\"final_dim\":%d" summary.final_dim;
      Printf.sprintf "\"total_params\":%d" summary.total_params;
      Printf.sprintf "\"table\":%s" (json_table summary.rows);
      Printf.sprintf "\"targets\":%s" (json_floats targets);
      Printf.sprintf "\"initial_predictions\":%s"
        (json_floats result.initial_predictions);
      Printf.sprintf "\"final_predictions\":%s"
        (json_floats result.final_predictions);
      Printf.sprintf "\"correct\":%d" correct;
      Printf.sprintf "\"loss_history\":%s" (json_history result.loss_history);
    ]
  with
  | Verifier.Shape_Mismatch msg ->
      error_json ("Shape_Mismatch: " ^ msg)
  | Verifier.Invalid_Residual_Block msg ->
      error_json ("Invalid_Residual_Block: " ^ msg)
  | exn ->
      error_json (Printexc.to_string exn)

(* Simple string interface for the browser build: "arch|epochs|lr|seed" *)
let run_from_string (s : string) : string =
  try
    match String.split_on_char '|' s with
    | [architecture; epochs; lr; seed] ->
        run {
          architecture;
          epochs = int_of_string epochs;
          lr = float_of_string lr;
          seed = int_of_string seed;
        }
    | _ -> error_json "expected architecture|epochs|lr|seed"
  with exn ->
    error_json (Printexc.to_string exn)
