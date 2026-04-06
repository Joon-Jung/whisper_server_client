import os
import sys
import re
import time
import threading
import warnings

# Dynamically configure LD_LIBRARY_PATH for CUDA 12+ and cuDNN 9 utilizing NVIDIA pip packages.
try:
    import nvidia.cublas.lib
    import nvidia.cudnn.lib
    import nvidia.cuda_runtime.lib
    
    cublas_path = os.path.dirname(nvidia.cublas.lib.__file__) if getattr(nvidia.cublas.lib, "__file__", None) else ""
    cudnn_path = os.path.dirname(nvidia.cudnn.lib.__file__) if getattr(nvidia.cudnn.lib, "__file__", None) else ""
    cuda_rt_path = os.path.dirname(nvidia.cuda_runtime.lib.__file__) if getattr(nvidia.cuda_runtime.lib, "__file__", None) else ""
    
    current_ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    new_paths = ":".join(filter(bool, [cublas_path, cudnn_path, cuda_rt_path]))

    
    if new_paths:
        if current_ld_path:
            os.environ["LD_LIBRARY_PATH"] = f"{new_paths}:{current_ld_path}"
        else:
            os.environ["LD_LIBRARY_PATH"] = new_paths
            
        print(f"[Setup] Dynamically injected NVIDIA packages into LD_LIBRARY_PATH.")
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    
except ImportError:
    print("[Setup] NVIDIA pip libraries not found locally. Proceeding with system libraries.")
except Exception as e:
    print(f"[Setup] Error injecting NVIDIA libraries: {e}")

import shutil
import asyncio
import yaml
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from faster_whisper import WhisperModel
import uvicorn
import torch

# Suppress noisy dependency deprecation warnings from pyannote/speechbrain startup.
warnings.filterwarnings(
    "ignore",
    message=r".*speechbrain\.pretrained.*deprecated.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r".*torchaudio\._backend\.set_audio_backend has been deprecated.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r".*torchaudio\._backend\.get_audio_backend has been deprecated.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r".*torchaudio\.backend\.common\.AudioMetaData.*moved to `torchaudio\.AudioMetaData`.*",
    category=UserWarning,
)

try:
    # Handle PyTorch 2.6+ strict serialization for Pyannote models
    from pyannote.audio.core.task import Specifications, Problem, Resolution
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion, Specifications, Problem, Resolution])
    # Optionally disable weights_only globally if possible in this version
    if hasattr(torch.serialization, "default_weights_only"):
        torch.serialization.default_weights_only = False
except:
    pass
try:
    from pyannote.audio import Pipeline
    PYANNOTE_AVAILABLE = True
except Exception as e:
    PYANNOTE_AVAILABLE = False
    print(f"[Setup] WARNING: Failed to load pyannote.audio. Diarization will be completely disabled. Details: {e}")

app = FastAPI()

# --- Configuration ---
model_size = "large-v3"
TRANSCRIBE_OPTIONS = {
    "beam_size": 5,
    "condition_on_previous_text": False,
    "vad_filter": True,
    "vad_parameters": {
        "min_silence_duration_ms": 500,
        "speech_pad_ms": 200,
    },
    "no_speech_threshold": 0.6,
    "compression_ratio_threshold": 2.0,
    "log_prob_threshold": -1.0,
    "repetition_penalty": 1.1,
    "no_repeat_ngram_size": 3,
}
NO_SPEECH_ERROR_MARKERS = (
    "empty sequence",
    "need at least one array to stack",
    "zero-size array",
    "no active speech",
    "no speech",
)
SHORT_REPEAT_MAX_DURATION_SECONDS = 1.5
SHORT_REPEAT_MAX_WORDS = 3
SHORT_REPEAT_MAX_GAP_SECONDS = 0.75
SHORT_REPEAT_CHAIN_TO_SKIP = 3
num_gpus = torch.cuda.device_count()
if num_gpus == 0:
    print("Warning: No CUDA devices found. Falling back to CPU for processing.")
    device = "cpu"
    compute_type = "int8"
    cuda_devices = ["cpu"]
else:
    device = "cuda"
    compute_type = "float16"
    cuda_devices = list(range(num_gpus))
    print(f"Found {num_gpus} CUDA device(s). Will utilize them for parallel processing.")

def load_hf_token():
    config_path = "config.yaml"
    if os.path.exists(config_path):
        try:
            with open(config_path, "r") as f:
                config = yaml.safe_load(f)
                if config and isinstance(config, dict) and "HF_TOKEN" in config:
                    token = config["HF_TOKEN"]
                    if token != "your_huggingface_token_here":
                        return token
        except Exception as e:
            print(f"Warning: Failed to read from {config_path}: {e}")
    return os.environ.get("HF_TOKEN", "")

HF_TOKEN = load_hf_token()

whisper_models = {}
diarization_pipelines = {}
device_queue = asyncio.Queue()

@app.on_event("startup")
async def startup_event():
    for worker_id in cuda_devices:
        device_str = f"cuda:{worker_id}" if device == "cuda" else "cpu"
        device_index = worker_id if device == "cuda" else 0
        
        print(f"Loading Whisper on {device_str}...")
        w_model = WhisperModel(
            model_size, 
            device="cuda" if device == "cuda" else "cpu",
            device_index=device_index,
            compute_type=compute_type
        )
        whisper_models[worker_id] = w_model
        
        if HF_TOKEN and PYANNOTE_AVAILABLE:
            try:
                from huggingface_hub import login
                login(token=HF_TOKEN)
                print(f"Loading Pyannote Diarization pipeline on {device_str}...")
                # Modern huggingface_hub handles authentication globally via login()
                pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")
                if pipeline and device == "cuda":
                    pipeline.to(torch.device(device_str))
                diarization_pipelines[worker_id] = pipeline
                print(f"Diarization pipeline loaded successfully on {device_str}.")
            except Exception as e:
                print(f"Failed to load diarization pipeline on {device_str}: {e}")
                diarization_pipelines[worker_id] = None
        else:
            diarization_pipelines[worker_id] = None
            if worker_id == cuda_devices[0]:
                if not PYANNOTE_AVAILABLE:
                    print("Pyannote not available. Diarization disabled.")
                else:
                    print("HF_TOKEN missing. Diarization disabled.")

        device_queue.put_nowait(worker_id)

def get_speaker(start, end, diarization_result):
    max_overlap = 0.0
    assigned_speaker = "SPEAKER_UNKNOWN"
    for turn, _, speaker in diarization_result.itertracks(yield_label=True):
        overlap = max(0.0, min(end, turn.end) - max(start, turn.start))
        if overlap > max_overlap:
            max_overlap = overlap
            assigned_speaker = speaker
    return assigned_speaker

def normalize_segment_text(text):
    return re.sub(r"\s+", " ", text.strip().lower())

def is_repeated_short_hallucination(segment, repeat_state):
    normalized_text = normalize_segment_text(segment.text)
    if not normalized_text:
        return True

    duration = max(0.0, segment.end - segment.start)
    word_count = len(normalized_text.split())
    gap_from_previous = (
        segment.start - repeat_state["last_end"]
        if repeat_state["last_end"] is not None
        else None
    )

    is_short_repeat_candidate = (
        duration <= SHORT_REPEAT_MAX_DURATION_SECONDS
        and word_count <= SHORT_REPEAT_MAX_WORDS
    )

    if (
        is_short_repeat_candidate
        and normalized_text == repeat_state["text"]
        and gap_from_previous is not None
        and gap_from_previous <= SHORT_REPEAT_MAX_GAP_SECONDS
    ):
        repeat_state["count"] += 1
    else:
        repeat_state["text"] = normalized_text
        repeat_state["count"] = 1

    repeat_state["last_end"] = segment.end

    return (
        is_short_repeat_candidate
        and repeat_state["count"] >= SHORT_REPEAT_CHAIN_TO_SKIP
    )

async def stream_audio_async(worker_id, file_path, diarize):
    try:
        w_model = whisper_models[worker_id]
        pipeline = diarization_pipelines[worker_id]
        
        diarization_result = None
        if diarize and pipeline:
            print(f"[Worker {worker_id}] Running diarization pipeline...")
            if device == "cuda":
                def run_dia():
                    with torch.no_grad():
                        with torch.autocast("cuda", dtype=torch.float16):
                            res = pipeline(file_path)
                            # Ensure all CUDA kernels for diarization are completed on this worker ID
                            torch.cuda.synchronize(torch.device(f"cuda:{worker_id}"))
                            return res
                diarization_result = await asyncio.to_thread(run_dia)
            else:
                diarization_result = await asyncio.to_thread(pipeline, file_path)

        loop = asyncio.get_running_loop()
        line_queue = asyncio.Queue()
        stop_event = threading.Event()

        def enqueue_message(kind, payload=None):
            loop.call_soon_threadsafe(line_queue.put_nowait, (kind, payload))

        def produce_segments():
            repeat_state = {"text": None, "count": 0, "last_end": None}
            skipped_repetitions = 0

            try:
                for i in range(3):
                    try:
                        if device == "cuda":
                            torch.cuda.empty_cache()

                        segments, info = w_model.transcribe(file_path, **TRANSCRIBE_OPTIONS)

                        for segment in segments:
                            if stop_event.is_set():
                                enqueue_message("done")
                                return

                            if is_repeated_short_hallucination(segment, repeat_state):
                                skipped_repetitions += 1
                                continue

                            if diarization_result:
                                speaker = get_speaker(segment.start, segment.end, diarization_result)
                                line = f"[{segment.start:.2f}s -> {segment.end:.2f}s] [{speaker}] {segment.text}\n"
                            else:
                                line = f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}\n"

                            enqueue_message("line", line)

                        if skipped_repetitions:
                            print(f"[Worker {worker_id}] Suppressed {skipped_repetitions} repeated short segments.")
                        enqueue_message("done")
                        return

                    except Exception as e:
                        error_message = str(e).lower()
                        if any(marker in error_message for marker in NO_SPEECH_ERROR_MARKERS):
                            print(f"[Worker {worker_id}] No speech detected after VAD for '{os.path.basename(file_path)}'.")
                            enqueue_message("done")
                            return

                        if "CUDA" in str(e) and i < 2:
                            print(f"[Worker {worker_id}] CUDA error during transcription (attempt {i+1}): {e}. Retrying...")
                            if device == "cuda":
                                torch.cuda.synchronize(torch.device(f"cuda:{worker_id}"))
                                torch.cuda.empty_cache()
                            time.sleep(0.5)
                            continue

                        enqueue_message("error", e)
                        enqueue_message("done")
                        return

                enqueue_message("error", RuntimeError("Transcription failed after multiple attempts."))
                enqueue_message("done")
            except Exception as e:
                enqueue_message("error", e)
                enqueue_message("done")

        producer_task = asyncio.create_task(asyncio.to_thread(produce_segments))

        while True:
            kind, payload = await line_queue.get()
            if kind == "line":
                yield payload
            elif kind == "error":
                raise payload
            elif kind == "done":
                break

        await producer_task
        print(f"[Worker {worker_id}] Finished streaming audio.")

    finally:
        stop_event = locals().get("stop_event")
        producer_task = locals().get("producer_task")
        if stop_event is not None:
            stop_event.set()
        if producer_task is not None:
            try:
                await producer_task
            except Exception:
                pass
        # Ensures safe thread pooling cleanup and file deletion even if client drops connection
        await device_queue.put(worker_id)
        if os.path.exists(file_path):
            try: os.remove(file_path)
            except: pass

@app.post("/transcribe/")
async def transcribe(file: UploadFile = File(...), diarize: bool = Form(True)):
    worker_id = await device_queue.get()
    
    temp_audio_file = f"temp_server_worker{worker_id}_{file.filename}"
    with open(temp_audio_file, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    print(f"[Worker {worker_id}] Accepting '{file.filename}' (diarize={diarize})...")
            
    # Return a Server-Sent Events HTTP streaming response allowing real-time chunks
    return StreamingResponse(
        stream_audio_async(worker_id, temp_audio_file, diarize), 
        media_type='text/plain'
    )

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
