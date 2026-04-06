import os
import subprocess
import argparse
import requests
import re
import sys
from tqdm import tqdm

class TqdmFileReader:
    def __init__(self, file_obj, desc):
        self.file_obj = file_obj
        total_size = os.fstat(file_obj.fileno()).st_size
        self.progress = tqdm(
            total=total_size,
            desc=desc,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
        )

    def read(self, size=-1):
        chunk = self.file_obj.read(size)
        if chunk:
            self.progress.update(len(chunk))
        return chunk

    def close(self):
        self.progress.close()
        return self.file_obj.close()

    def __getattr__(self, name):
        return getattr(self.file_obj, name)

def parse_transcript_segments(transcript_text, filename=None):
    segments = []
    for line in transcript_text.strip().split('\n'):
        if not line:
            continue

        match = re.match(r'^\[(\d+\.\d+)s -> (\d+\.\d+)s\](.*)', line)
        if not match:
            continue

        segment = {
            'start': float(match.group(1)),
            'end': float(match.group(2)),
            'text': match.group(3).strip(),
        }
        if filename is not None:
            segment['filename'] = filename
        segments.append(segment)

    return segments

def format_srt_timestamp(seconds):
    total_milliseconds = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(total_milliseconds, 3600000)
    minutes, remainder = divmod(remainder, 60000)
    secs, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{milliseconds:03}"

def build_srt(segments, include_filename=False):
    srt_blocks = []

    for index, segment in enumerate(segments, start=1):
        text = segment['text']
        if include_filename:
            text = f"{{{segment['filename']}}} {text}"

        srt_blocks.append(
            f"{index}\n"
            f"{format_srt_timestamp(segment['start'])} --> {format_srt_timestamp(segment['end'])}\n"
            f"{text}"
        )

    return "\n\n".join(srt_blocks)

def build_srt_from_transcript_text(transcript_text, filename=None, include_filename=False):
    return build_srt(
        parse_transcript_segments(transcript_text, filename=filename),
        include_filename=include_filename,
    )

def collect_segments(results_list):
    all_segments = []

    for res in results_list:
        if not res or not isinstance(res, dict):
            continue

        filename_no_ext = os.path.splitext(res['filename'])[0]
        all_segments.extend(parse_transcript_segments(res['text'], filename=filename_no_ext))

    all_segments.sort(key=lambda x: (x['start'], x.get('filename', '')))
    return all_segments

def extract_audio(input_file, output_file):
    print(f"Extracting audio from {input_file} to {output_file}...", flush=True)
    command = ["ffmpeg", "-y", "-i", input_file, "-vn", "-acodec", "libmp3lame", "-q:a", "2", output_file]
    try:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError as e:
        print(f"Error extracting audio from {input_file}: {e}", flush=True)
        raise

def process_file(file_path, server_url, diarize):
    ext = os.path.splitext(file_path)[1].lower()
    video_extensions = {'.mp4', '.mkv', '.avi', '.mov', '.flv', '.wmv', '.webm', '.m4v'}
    audio_extensions = {'.mp3', '.wav', '.flac', '.aac', '.ogg', '.m4a'}
    
    if ext not in video_extensions and ext not in audio_extensions:
        return None
        
    file_to_send = file_path
    temp_audio_file = None

    if ext in video_extensions:
        base_name = os.path.basename(file_path)
        # Temp files stay in the working directory to avoid cluttering input folders
        temp_audio_file = f"temp_extracted_{base_name}.mp3"
        try:
            extract_audio(file_path, temp_audio_file)
            file_to_send = temp_audio_file
        except Exception as e:
            return f"Error extracting {file_path}: {e}"

    print(f"Sending '{os.path.basename(file_to_send)}' to server (diarize={diarize})...", flush=True)
    
    transcript_text = ""
    original_basename = os.path.basename(file_path)
    
    try:
        with open(file_to_send, 'rb') as f:
            wrapped_file = TqdmFileReader(f, desc=f"Uploading {original_basename}")
            try:
                files = {'file': (os.path.basename(file_to_send), wrapped_file)}
                data = {'diarize': True if diarize else False}
                
                with requests.post(server_url, files=files, data=data, stream=True) as response:
                    wrapped_file.progress.close()
                    if response.status_code == 200:
                        print(f"Streaming transcript for '{original_basename}'...", flush=True)
                        for line in response.iter_lines(decode_unicode=True, chunk_size=1):
                            if line:
                                print(f"[{original_basename}] {line}", flush=True)
                                transcript_text += line + "\n"
                        return {"filename": original_basename, "text": transcript_text}
                    else:
                        return f"Error {response.status_code}: {response.text}"
            finally:
                wrapped_file.progress.close()
            
    except requests.exceptions.ConnectionError:
        return f"Error: Could not connect to server at {server_url}"
    finally:
        if temp_audio_file and os.path.exists(temp_audio_file):
            try:
                os.remove(temp_audio_file)
            except Exception:
                pass

def combine_transcripts(results_list):
    """
    Combines segments using local timestamps and sorts them by start time.
    Format: [start val -> end val] {file name} {text_content}
    """
    all_segments = collect_segments(results_list)
    
    formatted_lines = [
        f"[{s['start']:.2f}s -> {s['end']:.2f}s] [{s['filename']}] {s['text']}" 
        for s in all_segments
    ]
    
    return "\n".join(formatted_lines)

def save_text_file(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

def save_single_file_outputs(input_path, transcript_text):
    output_dir = os.path.dirname(input_path)
    output_filename = os.path.join(output_dir, f"transcript_{os.path.basename(input_path)}.txt")
    output_srt_filename = os.path.join(output_dir, f"transcript_{os.path.basename(input_path)}.srt")
    srt_text = build_srt_from_transcript_text(transcript_text)

    save_text_file(output_filename, transcript_text)
    save_text_file(output_srt_filename, srt_text)

    print(f"\nSuccess! Transcript saved to: {output_filename}", flush=True)
    print(f"Success! SRT saved to: {output_srt_filename}", flush=True)

def save_separate_srt_output(input_path, transcript_text):
    output_dir = os.path.dirname(input_path)
    input_basename = os.path.splitext(os.path.basename(input_path))[0]
    output_srt_filename = os.path.join(output_dir, f"{input_basename}.srt")
    srt_text = build_srt_from_transcript_text(transcript_text)

    save_text_file(output_srt_filename, srt_text)
    print(f"Done! SRT saved to: {output_srt_filename}", flush=True)

def main():
    parser = argparse.ArgumentParser(description="Whisper Parallel Batch Client")
    parser.add_argument("input", help="Path to a single file OR an entire directory")
    parser.add_argument("--server", default="http://172.20.0.6:8000/transcribe/", help="Server URL")
    parser.add_argument("--diarize", action="store_true", help="Enable diarization")
    parser.add_argument(
        "--dir-output-mode",
        choices=["combined", "separate"],
        default="combined",
        help="Directory input output mode: combined transcript files or one SRT per input file",
    )
    args = parser.parse_args()

    input_path = os.path.abspath(args.input)
    if not os.path.exists(input_path):
        print(f"Error: '{input_path}' not found.", flush=True)
        sys.exit(1)

    if os.path.isdir(input_path):
        print(f"Directory detected: '{input_path}'", flush=True)
        
        all_files = [os.path.join(input_path, f) for f in os.listdir(input_path)]
        valid_files = [f for f in all_files if os.path.isfile(f)]
        valid_files.sort()
        
        extensions = {'.mp4', '.mkv', '.avi', '.mov', '.flv', '.wmv', '.webm', '.m4v', '.mp3', '.wav', '.flac', '.aac', '.ogg', '.m4a'}
        target_files = [f for f in valid_files if os.path.splitext(f)[1].lower() in extensions]
        
        if not target_files:
            print("No valid media files found in directory.", flush=True)
            return

        results = [None] * len(target_files) if args.dir_output_mode == "combined" else None

        for idx, file_path in enumerate(target_files):
            try:
                res = process_file(file_path, args.server, False)
                if isinstance(res, dict):
                    print(f"[*] Finished streaming '{os.path.basename(file_path)}'", flush=True)
                    if args.dir_output_mode == "separate":
                        save_separate_srt_output(file_path, res["text"])
                    else:
                        results[idx] = res
                else:
                    print(f"[!] Failed '{os.path.basename(file_path)}': {res}", flush=True)
            except Exception as e:
                print(f"[!] Server exception for '{os.path.basename(file_path)}': {e}", flush=True)

        if args.dir_output_mode == "combined":
            print("\nCombining and sorting results...", flush=True)
            combined_segments = collect_segments(results)
            final_transcript = combine_transcripts(results)
            final_srt = build_srt(combined_segments, include_filename=True)
            
            # Save to the input directory
            combined_output_file = os.path.join(input_path, "combined_transcript.txt")
            combined_srt_file = os.path.join(input_path, "combined_transcript.srt")
            save_text_file(combined_output_file, final_transcript)
            save_text_file(combined_srt_file, final_srt)
            print(f"Done! Combined transcript saved to: {combined_output_file}", flush=True)
            print(f"Done! Combined SRT saved to: {combined_srt_file}", flush=True)
        
    else:
        # Handle single file processing
        res = process_file(input_path, args.server, args.diarize)
        if isinstance(res, dict):
            save_single_file_outputs(input_path, res["text"])
        else:
            print(res, flush=True)

if __name__ == "__main__":
    main()
