## Starting out w Python on Windows

1. Have `uv` installed
2. Install Python via `Python install manager`
2.5: Init uv project:
> uv init langchain_proj #(will create a new folder so create at parrent dir)
3. Create venv:
> uv venv
4. Launch venv:
> .venv\Scripts\activate
5. Install a package:
> uv add langchain --system-certs