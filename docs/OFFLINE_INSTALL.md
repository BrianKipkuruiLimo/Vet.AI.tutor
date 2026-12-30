# Installing Vet AI Tutor on a laptop

Vet AI Tutor runs entirely on your own laptop. You need the internet **once**,
to install it; after that it works with no connection.

> **Study aid only, not veterinary advice.** Answers can be incomplete or
> wrong. Check every answer against the cited source and a qualified
> veterinarian before acting on it.

## What you need

| | Minimum | Better |
|---|---|---|
| System | Windows 10 or 11 (64-bit), or a 64-bit Linux | |
| Memory (RAM) | 8 GB | 16 GB |
| Free disk space | 5 GB | 8 GB |
| Processor | Any 64-bit CPU from about 2016 on; no graphics card needed | 4 or more cores |
| Internet | Only during installation (about 2 GB download) | |

On a 2-core laptop the first words of an answer appear after about 10–15
seconds, and a full answer takes 15–40 seconds. Repeated questions are instant.

## Windows

1. Download `VetAITutor-<version>-windows.zip` from the project's **Releases**
   page on GitHub.
2. Right-click the zip, choose **Extract All…**, and extract it to a folder you
   will keep, for example `Documents\VetAITutor`. Don't run it from inside the
   zip.
3. Open the extracted folder and double-click **`install.bat`**.
   - If Windows shows *"Windows protected your PC"*, click **More info →
     Run anyway**. The script only installs the tutor's own parts.
   - The installer downloads, in order: **uv** (it sets up Python for this app
     only), the **Python packages**, **Ollama** (the program that runs the AI
     models), and the two **AI models** (about 1.7 GB).
   - When the Ollama setup window opens, click **Install** and wait for it to
     finish; the installer then continues by itself.
   - When it says **Installed**, press any key to close the window. A
     **Vet AI Tutor** shortcut is now on your desktop.
4. Start the tutor by double-clicking the **Vet AI Tutor** shortcut (or
   `run.bat`). A black window opens and, after a few seconds, your browser shows
   the tutor at `http://localhost:8000`.
5. Keep the black window open while you use the tutor. Close it to stop.

## Linux

1. Download `VetAITutor-<version>-linux.zip` from the **Releases** page and
   unzip it into a folder you will keep:
   ```bash
   unzip VetAITutor-*-linux.zip -d ~/
   cd ~/VetAITutor-*-linux
   ```
2. Install (needs `curl`; Ollama's installer asks for your password once):
   ```bash
   bash install.sh
   ```
3. Start the tutor (works offline):
   ```bash
   bash run.sh
   ```
   Your browser opens `http://localhost:8000`. Press **Ctrl+C** in the terminal
   to stop.

## Accounts (optional)

A personal laptop needs no account: the tutor opens straight to the chat. To
share one computer between several students, create an administrator once:

| Windows (in the tutor folder, PowerShell) | Linux |
|---|---|
| `.venv\Scripts\python.exe scripts\create_admin.py` | `.venv/bin/python scripts/create_admin.py` |

Once an administrator exists, everyone must sign in. New users register in the
app, and the administrator approves them under **Pending accounts**. See the
README section *Accounts on an offline PC* for details.

## Troubleshooting

| Problem | What to do |
|---|---|
| *"The tutor is not installed yet"* | Run `install.bat` / `bash install.sh` first, and let it finish. |
| The installer stopped with an error | Check the internet connection and run the installer again. It skips the parts already done. |
| *"Port 8000 is used by another program"* | Create a file named `.env` in the tutor folder containing the line `VET_API_PORT=8001`, then start again. |
| The browser doesn't open | Open `http://localhost:8000` yourself once the window says the server is running. |
| Answers are very slow | Close other programs. On very slow PCs use the fast model: run `ollama pull qwen2.5:0.5b` once (with internet), then add `VET_LLM_MODEL=qwen2.5:0.5b` to `.env`. It answers about 3x faster but less reliably. |
| *"Ollama is installed but not running"* | Windows: start **Ollama** from the Start menu. Linux: run `ollama serve` in another terminal. |

**Privacy:** questions, answers and accounts stay on the laptop. Ollama may
check online for its own updates when a connection is available; the tutor
sends it questions only over the laptop's internal connection (`127.0.0.1`).

**Uninstall:** delete the tutor folder and the desktop shortcut. To remove the
AI models too, run `ollama rm qwen3:1.7b` and `ollama rm nomic-embed-text`, then
uninstall Ollama (Windows: *Settings → Apps*).

---

## For the maintainer: building and publishing a release

1. Make sure the knowledge index (`data/chroma_db`) is the one you want to ship,
   the tests pass (`pytest`), and the API is **stopped**.
2. Once only, create the patch-signing key pair. Back up the private key it
   prints (it stays in `~/.config/vet-ai-tutor/`, never in the repo or a
   release); commit the public key `data/patch_signing_public.pem`:
   ```bash
   python scripts/generate_signing_key.py
   ```
3. Raise `version` in `pyproject.toml` for each new release.
4. Build both zips and their checksums:
   ```bash
   python scripts/build_release.py
   ```
   Output in `dist/`: `VetAITutor-<version>-windows.zip`,
   `VetAITutor-<version>-linux.zip` and `SHA256SUMS.txt`. The builder ships the
   app's default settings (no `.env`), the models from those defaults, and
   refuses to include private keys or per-install secrets.
5. On GitHub: **Releases → Draft a new release**, create tag `v<version>` on
   `main`, attach the three files from `dist/`, and publish. Each file may be up
   to 2 GB.
6. Test the download on a clean Windows laptop and a Linux machine: install,
   disconnect the network, start, and ask a question.

`scripts/build_offline_bundle.py` remains for fully offline USB installs on
Linux, with the models and the Ollama installer inside the zip.
