# Running Deep Research Agent with Docker

Docker runs the app in a fixed environment: Python 3.13 on Debian with exactly the packages in
`requirements.lock`. Nothing is installed into your own Python, so the Python version on your
computer no longer matters.

The commands below are written for **Windows PowerShell**. They are the same on macOS and Linux,
except where noted.

## What was and was not tested

| Tested                                                                                                                                                                                                                        | Not tested                                                                                                                  |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| The image builds from this `Dockerfile` as a **single image** (`deep-research-agent:1.0.0`) containing Python 3.13, all pinned dependencies, the app, configuration, and source. Observed size is roughly **900 MB to 1 GB**. | The optional semantic image (`INSTALL_SEMANTIC=1`) beyond its successful build; live mode with real API keys inside Docker. |
| **Docker Desktop on Windows 10.** The container runs in Docker on Windows 10, and the app is reachable at http://localhost:8501.                                                                                              | Port publishing edge cases beyond the documented 8501/8600 examples.                                                        |
| Inside a real container (non-root user, own process namespace, the three folders mounted): all 87 tests pass, a mock book is produced through the browser, an API key saved in the UI is stored encrypted.                    |                                                                                                                             |
| Stopping the container in the middle of a run, starting a new one on the same data, pressing **Resume**: the run finished.                                                                                                    |                                                                                                                             |
| `docker compose up -d --build` itself on Windows 10, including named volumes, restart policy, health check, and `docker compose ps` / `docker compose logs`.                                                                  |                                                                                                                             |
| The optional semantic image (`INSTALL_SEMANTIC=1`) builds, and hybrid retrieval ran with Chroma and stand-in embeddings.                                                                                                      | Ollama from inside the container (`host.docker.internal`) against a real Ollama server.                                     |

## 1. Install Docker Desktop (once)

1. Download Docker Desktop for Windows from https://www.docker.com/products/docker-desktop/ and install it.
   Keep the default **WSL 2** option. Restart Windows if the installer asks.
2. Start **Docker Desktop** from the Start menu and wait until it reports that the engine is running.
3. Open a **new** PowerShell window and check:

```powershell
docker --version
docker compose version
```

Both must print a version. Compose 2.24 or newer is needed (any recent Docker Desktop has it).

## 2. Open the project folder

Your path contains spaces, so keep the quotes:

```powershell
cd "deep-research-agent"
dir Dockerfile, docker-compose.yml
```

`dir` must list both files. If it does not, you are in the wrong folder.

You do not need the Python virtual environment for Docker. If one is active, type `deactivate`.

## 3. Build and start

```powershell
docker compose up -d --build
```

The first build downloads Python and about 115 packages. Expect several minutes and about 1 GB of disk.
Later starts take seconds.

Check that it is running:

```powershell
docker compose ps
docker compose logs --tail 20
```

`docker compose ps` should show `deep-research-agent` as `running`, and after about a minute `(healthy)`.
The log should contain `You can now view your Streamlit app in your browser`.

## 4. Open the app

Open **http://localhost:8501** in your browser.

Ignore the `Network URL` and `External URL` lines in the log. They are addresses inside the container.

First try, no keys needed:

1. **New research** → type a topic → Mode **Mock demo (no APIs)** → **Start research**.
2. The Run monitor opens. A synthetic book of about 60 pages is ready in about 10 seconds.
3. Open **Library and outputs** to read it and download it.

Mock output is placeholder text. It shows that everything works; it is not research.

## 5. Add API keys for real research

**Option A, in the browser (simplest).** Open **LLM settings**, paste an NVIDIA NIM API key, save, press
**Test**. Do the same for Tavily under **Search providers**. Keys are stored encrypted in the data volume.

**Option B, a `.env` file.**

```powershell
Copy-Item .env.example .env
notepad .env
```

Fill in `NVIDIA_API_KEYS=` and `TAVILY_API_KEYS=` (comma-separate several keys, no quotes, no spaces),
save, then apply:

```powershell
docker compose up -d
```

`.env` is passed to the container when it starts. It is never copied into the image.
In Docker, `DRA_DATA_DIR` and `OLLAMA_BASE_URL` in `.env` are ignored; `docker-compose.yml` sets them.

Live mode was originally exercised with Gemini and Tavily on Windows 10; the shipped build (v1.1.0) is NVIDIA NIM + Tavily only. Inside Docker, start with a small page target.

## 6. Everyday commands

Run these in the project folder.

| What                                               | Command                          |
| -------------------------------------------------- | -------------------------------- |
| Start                                              | `docker compose up -d`           |
| Stop (data is kept)                                | `docker compose down`            |
| Restart                                            | `docker compose restart`         |
| Follow the log (Ctrl+C to leave)                   | `docker compose logs -f`         |
| Status                                             | `docker compose ps`              |
| Rebuild after changing code or `requirements.lock` | `docker compose up -d --build`   |
| Run the test suite inside the container            | `docker compose exec app pytest` |
| Open a shell inside the container                  | `docker compose exec app bash`   |

The container starts again by itself when Docker Desktop starts, unless you stopped it with `docker compose down`.

**Stopping during a run is safe.** The run is stopped where it is; finished batches are saved. After the
next start, the app shows the run as _paused_. Press **Resume** and it continues without repeating finished
work. It does not resume by itself.

## 7. Where your data is

Docker keeps three named volumes. They survive `docker compose down`, rebuilds and restarts.

| Volume                           | Inside the container | Contents                                                              |
| -------------------------------- | -------------------- | --------------------------------------------------------------------- |
| `deep-research-agent_dra-data`   | `/data`              | Database, every run (books, sources, checkpoints), encrypted API keys |
| `deep-research-agent_dra-config` | `/config`            | The key that decrypts the saved API keys                              |
| `deep-research-agent_dra-logs`   | `/logs`              | `app.log`, `worker.log`                                               |

Getting files out:

- **In the browser:** _Library and outputs_ has download buttons for the book (Markdown and PDF), the sources,
  single files and a ZIP of the whole run.
- **Copy every run to a Windows folder:**

```powershell
docker cp deep-research-agent:/data/runs .\runs-export
```

- **Back up everything** (database, runs, encrypted keys and their key):

```powershell
docker cp deep-research-agent:/data .\backup-data
docker cp deep-research-agent:/config .\backup-config
```

Keep `backup-config` private. Together with `backup-data` it can decrypt your saved API keys.

The data is in Docker volumes rather than a Windows folder on purpose: the app uses SQLite, which is
unreliable on folders shared between Windows and a Linux container.

**Delete everything** (all runs, books and saved keys; this cannot be undone):

```powershell
docker compose down -v
```

If the `dra-config` volume is lost while `dra-data` is kept, saved API keys can no longer be decrypted.
Enter them again in the UI. Runs and books are not affected.

## 8. Optional: local semantic retrieval (Ollama)

Off by default; the app then uses lexical search (SQLite FTS5), which is the tested path.
This option has not been tested against a real Ollama server.

1. Install Ollama on Windows and pull the embedding model named on the **Embedding and retrieval** page.
2. In `docker-compose.yml` change `INSTALL_SEMANTIC: "0"` to `"1"`, then `docker compose up -d --build`.
3. Enable it on the **Embedding and retrieval** page, save, and press **Check Ollama connection**.

The container reaches Ollama on your computer at `http://host.docker.internal:11434`. On Linux, Ollama
must also listen on all interfaces (`OLLAMA_HOST=0.0.0.0`).

## 9. Troubleshooting

| Symptom                                                                                      | Fix                                                                                                                                                                  |
| -------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `docker : The term 'docker' is not recognized`                                               | Docker Desktop is not installed, or PowerShell was opened before installing. Open a new PowerShell window.                                                           |
| `error during connect ... dockerDesktopLinuxEngine` or `Cannot connect to the Docker daemon` | Docker Desktop is not running. Start it and wait for the engine.                                                                                                     |
| `WSL 2 installation is incomplete` or a virtualization error                                 | Run `wsl --install` in an administrator PowerShell and restart. Virtualization must be enabled in the BIOS.                                                          |
| `no configuration file provided: not found`                                                  | You are not in the project folder. Repeat step 2.                                                                                                                    |
| `ports are not available` or `port is already allocated`                                     | Something else uses 8501. In `docker-compose.yml` change `"127.0.0.1:8501:8501"` to `"127.0.0.1:8600:8501"`, run `docker compose up -d`, open http://localhost:8600. |
| `env file ... .env not found` or an error about `required` under `env_file`                  | Old Compose version. Update Docker Desktop, or create an empty file: `New-Item .env -ItemType File`.                                                                 |
| Build fails while downloading packages                                                       | Network problem. Run the build command again; finished steps are reused. Behind a company proxy, set it under Docker Desktop → Settings → Resources → Proxies.       |
| The page does not load                                                                       | `docker compose ps` and `docker compose logs --tail 50`. Wait for `(healthy)`.                                                                                       |
| A run still shows _paused_ after a restart                                                   | Expected. Press **Resume**.                                                                                                                                          |
| Out of memory during a long run                                                              | Docker Desktop → Settings → Resources: give it at least 4 GB. Or lower the limits on the **Performance and storage** page.                                           |

## Without Compose

```powershell
docker build -t deep-research-agent .
docker run -d --name deep-research-agent --init -p 127.0.0.1:8501:8501 `
  -v dra-data:/data -v dra-config:/config -v dra-logs:/logs deep-research-agent
```

Add `--env-file .env` to pass bootstrap keys. Stop and remove with `docker rm -f deep-research-agent`.
