"""Gradio front-end for the DiffCaml OCaml CLI.

The OCaml code does all the real work; this file only calls the compiled
binary and renders its JSON output.
"""

import json
import os
import subprocess

import gradio as gr

# In the Docker image the binary lives at /app/cli.exe.
# Locally you can override it, e.g. DIFFCAML_CLI=/abs/path/to/cli.exe python app.py
CLI = os.environ.get("DIFFCAML_CLI", "/app/cli.exe")

ARCHITECTURES = ["xor-residual", "xor-mlp", "xor-deep", "invalid-residual"]


def run(architecture, epochs, learning_rate, seed):
    command = [
        CLI,
        "--architecture", str(architecture),
        "--epochs", str(int(epochs)),
        "--lr", f"{float(learning_rate):.6g}",
        "--seed", str(int(seed)),
    ]

    try:
        process = subprocess.run(
            command, capture_output=True, text=True, timeout=120
        )
    except subprocess.TimeoutExpired:
        return [], [], "The run timed out. Try fewer epochs.", ""

    if process.returncode != 0:
        return [], [], f"CLI error: {process.stderr.strip()}", ""

    try:
        data = json.loads(process.stdout)
    except json.JSONDecodeError:
        return [], [], "Could not parse the CLI output.", process.stdout[:1000]

    if not data.get("verified"):
        return [], [], f"Verification failed: {data.get('error', 'unknown error')}", ""

    table = [
        [row["layer"], row["in"], row["out"], row["params"]]
        for row in data["table"]
    ]
    history = [[epoch, round(loss, 6)] for epoch, loss in data["loss_history"]]

    final_loss = data["loss_history"][-1][1] if data["loss_history"] else 0.0
    summary = (
        f"Status: verified | Output dim: {data['final_dim']} | "
        f"Trainable params: {data['total_params']}\n"
        f"Correct: {data['correct']}/4 | Final loss: {final_loss:.5f}"
    )

    lines = []
    for target, initial, final in zip(
        data["targets"], data["initial_predictions"], data["final_predictions"]
    ):
        predicted = 1.0 if final > 0.5 else 0.0
        status = "CORRECT" if predicted == target else "INCORRECT"
        lines.append(
            f"target {target:.0f} | initial {initial:.4f} | "
            f"final {final:.4f}  [{status}]"
        )

    return table, history, summary, "\n".join(lines)


with gr.Blocks(title="DiffCaml Playground") as demo:
    gr.Markdown(
        "# DiffCaml Playground\n"
        "Declare a neural network, watch the static shape verifier check it, "
        "then watch an OCaml training loop learn XOR.\n\n"
        "The computation is the real compiled OCaml binary from the project — "
        "Gradio is only a window into it. Try `invalid-residual` to see the "
        "verifier reject a shape bug before any weights are allocated."
    )

    with gr.Row():
        architecture = gr.Dropdown(
            choices=ARCHITECTURES,
            value="xor-residual",
            label="Architecture",
        )
        epochs = gr.Slider(
            minimum=100, maximum=5000, value=2000, step=100, label="Epochs"
        )
        learning_rate = gr.Slider(
            minimum=0.001, maximum=0.2, value=0.05, step=0.001,
            label="Learning rate",
        )
        seed = gr.Number(value=7, precision=0, label="Random seed")

    run_button = gr.Button("Verify, compile & train", variant="primary")

    with gr.Row():
        with gr.Column():
            gr.Markdown("### Static shape verification")
            table_out = gr.Dataframe(
                headers=["Layer", "In", "Out", "Params"],
                label="Layer shapes",
                interactive=False,
            )
        with gr.Column():
            gr.Markdown("### Training loss")
            history_out = gr.Dataframe(
                headers=["Epoch", "Loss"],
                label="Loss curve data",
                interactive=False,
            )

    summary_out = gr.Textbox(label="Summary", lines=2, interactive=False)
    predictions_out = gr.Textbox(label="Predictions", lines=6, interactive=False)

    gr.Examples(
        examples=[
            ["xor-residual", 2000, 0.05, 7],
            ["xor-mlp", 1500, 0.08, 3],
            ["xor-deep", 2500, 0.04, 11],
        ],
        inputs=[architecture, epochs, learning_rate, seed],
        label="Example configurations (fill the inputs, then press Run)",
    )

    run_button.click(
        fn=run,
        inputs=[architecture, epochs, learning_rate, seed],
        outputs=[table_out, history_out, summary_out, predictions_out],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
