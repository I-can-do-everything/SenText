# The demo web app. Build: docker build -t sentext .   Run: docker run -p 8000:8000 sentext
FROM python:3.13-slim

# uv, at the same version the lock file was made with.
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
# Exactly what the lock file says, with hashes checked. No training
# packages: the image needs numpy, jinja2, the web server and onnxruntime (to
# run an encoder if one is in the package), not PyTorch.
RUN uv sync --locked --no-dev --extra web --extra encoder --no-editable

# Run as an ordinary user, so a bug in the app is not a bug with root.
RUN useradd --create-home app
USER app

ENV PATH="/app/.venv/bin:$PATH" PORT=8000
EXPOSE 8000
# Hosts such as Render tell the app which port to use through PORT.
CMD ["sh", "-c", "sentext serve --host 0.0.0.0 --port ${PORT}"]
