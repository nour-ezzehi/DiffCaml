(* ========================================================================== *)
(* Browser build: exposes the OCaml pipeline as window.runDiffCaml()           *)
(* ========================================================================== *)

open Graddsl_lib
open Js_of_ocaml

let () =
  Js.export "runDiffCaml"
    (fun (input : Js.js_string Js.t) ->
      Js.string (Api.run_from_string (Js.to_string input)))
