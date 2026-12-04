(* ========================================================================== *)
(* CLI: prints the shared JSON result for the hosted demos                    *)
(* ========================================================================== *)

open Graddsl_lib
open Api

let usage () =
  Printf.printf
    "Usage: ocaml_graddsl_cli [--architecture NAME] [--epochs N] [--lr F] [--seed N]\n";
  Printf.printf
    "Architectures: xor-mlp, xor-deep, xor-residual, invalid-residual\n"

let rec parse config args =
  match args with
  | [] -> config
  | "--architecture" :: name :: tl -> parse { config with architecture = name } tl
  | "--epochs" :: n :: tl -> parse { config with epochs = int_of_string n } tl
  | "--lr" :: f :: tl -> parse { config with lr = float_of_string f } tl
  | "--seed" :: s :: tl -> parse { config with seed = int_of_string s } tl
  | "--json" :: tl -> parse config tl
  | "--help" :: _ -> usage (); exit 0
  | arg :: _ -> failwith (Printf.sprintf "unknown argument: %s" arg)

let () =
  let args = List.tl (Array.to_list Sys.argv) in
  match parse Api.default_config args with
  | config -> print_endline (Api.run config)
  | exception exn -> print_endline (Api.error_json (Printexc.to_string exn))
