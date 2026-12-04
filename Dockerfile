# ---------- Build stage: compile the OCaml CLI ----------
FROM ocaml/opam:debian-12 AS builder

USER opam
WORKDIR /app

RUN opam install -y dune
COPY --chown=opam:opam . .
RUN opam exec -- dune build --profile release
RUN mkdir -p /out && cp _build/default/bin/cli.exe /out/cli.exe

# ---------- Runtime stage: Python + Gradio + the native binary ----------
FROM python:3.11-slim-bookworm

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY --from=builder /out/cli.exe /app/cli.exe
RUN chmod +x /app/cli.exe

EXPOSE 7860
CMD ["python", "app.py"]
