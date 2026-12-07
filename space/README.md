---
title: GGUF-Forge Planner & MCP Server
emoji: 🛠️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.30.0
app_file: app.py
pinned: false
license: mit
tags:
  - mcp-server-track
  - gguf
  - llama.cpp
  - quantization
  - mcp
---

# GGUF-Forge Interactive Planner & MCP Server

Plan GGUF quantization memory footprints, pick the best `llama.cpp` quant for your GPU/Apple Silicon memory, and audit Hugging Face GGUF repositories for Model Tree compliance.

This Space also exposes a native **Model Context Protocol (MCP)** server (`mcp_server=True`) so Claude Desktop, Claude Code, and other MCP clients can call its tools directly.

- **Source Code**: [haolungg/gguf-forge](https://github.com/haolungg/gguf-forge)
