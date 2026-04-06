# Whisper Server Client

Simple client/server transcription setup built around `faster-whisper`.

- `server.py` runs a FastAPI transcription server
- `client.py` uploads audio or video files to the server
- single-file mode can use diarization
- directory mode processes files one by one with diarization disabled
- the client shows upload progress with `tqdm`
- the client prints streamed transcript lines from the server
- the client saves both `.txt` and `.srt` outputs

## Features

- Supports audio files: `.mp3`, `.wav`, `.flac`, `.aac`, `.ogg`, `.m4a`
- Supports video files: `.mp4`, `.mkv`, `.avi`, `.mov`, `.flv`, `.wmv`, `.webm`, `.m4v`
- Extracts audio from video files with `ffmpeg`
- Streams transcript lines from the server as they are produced
- Generates subtitle output in SRT format
- Optional speaker diarization for single-file runs
- Combined transcript and combined SRT output for directory runs
- Optional per-file SRT output for directory runs

## Repository Layout

- `server.py`: FastAPI server using `faster-whisper`
- `client.py`: CLI client for single file or directory transcription
- `requirements_server.txt`: server dependencies
- `requirements_client.txt`: basic client dependencies
- `pyproject.toml`: `uv` config for the client
- `run.sh`: helper script for starting the server in `tmux`
- `config.template.yaml`: template for Hugging Face token config

## Requirements

- Python 3.9+
- `ffmpeg`
- For GPU server use:
  - NVIDIA GPU
  - CUDA-compatible PyTorch environment
- Optional for diarization:
  - Hugging Face token
  - accepted access terms for pyannote models

## Server Setup

Install the server dependencies in your server environment:

```bash
pip install -r requirements_server.txt
```

Create a config file if you want diarization:

```bash
cp config.template.yaml config.yaml
```

Then set:

```yaml
HF_TOKEN: "your_huggingface_token_here"
```

Before using diarization, accept access for these model pages:

- `pyannote/speaker-diarization-3.1`
- `pyannote/segmentation-3.0`

Start the server directly:

```bash
python server.py
```

The server listens on:

```text
http://0.0.0.0:8000/transcribe/
```

## Run With tmux

This repo also includes a helper script:

```bash
./run.sh start
./run.sh status
./run.sh stop
./run.sh restart
```

The helper expects a conda environment named `whisper`.

## Client Setup With uv

Install the client dependencies with `uv`:

```bash
uv sync
```

Or if you prefer pip:

```bash
pip install -r requirements_client.txt
```

## Client Usage

Single file:

```bash
uv run python client.py /path/to/file.mp3
```

Single file with diarization:

```bash
uv run python client.py /path/to/file.mp3 --diarize
```

Directory:

```bash
uv run python client.py /path/to/folder
```

Directory with one SRT per source file:

```bash
uv run python client.py /path/to/folder --dir-output-mode separate
```

Custom server URL:

```bash
uv run python client.py /path/to/file.mp3 --server http://172.20.0.6:8000/transcribe/
```

## Client Behavior

### Single-file mode

- uploads one file to the server
- can enable diarization with `--diarize`
- prints streamed transcript lines to the terminal
- saves:
  - `transcript_<original filename>.txt`
  - `transcript_<original filename>.srt`

### Directory mode

- scans the directory for supported media files
- processes files one by one
- forces `diarize=False` when sending to the server
- prints streamed transcript lines for each file
- default mode is `combined`
- `combined` saves:
  - `combined_transcript.txt`
  - `combined_transcript.srt`
- `separate` saves:
  - `<original base filename>.srt` for each input file

The combined outputs are sorted by segment start time. The combined SRT includes the source filename in each subtitle line.

## Notes On Realtime Streaming

- The client shows upload progress while sending the file
- After upload finishes, the client starts printing transcript lines streamed from the server
- The server now streams transcript segments incrementally during transcription
- If diarization is enabled, speaker labeling still requires the diarization pass first, so the first transcript lines may appear later than non-diarized runs

## Output Format

Transcript lines from the server look like:

```text
[12.34s -> 15.67s] some transcript text
```

With diarization enabled:

```text
[12.34s -> 15.67s] [SPEAKER_00] some transcript text
```

## Troubleshooting

### `tqdm` not installed

Install client dependencies:

```bash
uv sync
```

or:

```bash
pip install -r requirements_client.txt
```

### `ffmpeg` not found

Install `ffmpeg` and make sure it is available on `PATH`.

### Cannot connect to server

Check:

- the server is running
- the host and port are correct
- the client is using the correct endpoint, for example:

```text
http://172.20.0.6:8000/transcribe/
```

### Diarization does not work

Check:

- `config.yaml` exists
- `HF_TOKEN` is valid
- access has been accepted for the required pyannote models

## License

This repository includes a `LICENSE` file.
