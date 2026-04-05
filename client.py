import os
import subprocess
import argparse
import requests
import concurrent.futures
import re
import sys

def extract_audio(input_file, output_file):
    print(f"Extracting audio from {input_file} to {output_file}...")
    command = ["ffmpeg", "-y", "-i", input_file, "-vn", "-acodec", "libmp3lame", "-q:a", "2", output_file]
    try:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError as e:
        print(f"Error extracting audio from {input_file}: {e}")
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

    print(f"Sending '{os.path.basename(file_to_send)}' to server (diarize={diarize})...")
    
    transcript_text = ""
    original_basename = os.path.basename(file_path)
    
    try:
        with open(file_to_send, 'rb') as f:
            files = {'file': (os.path.basename(file_to_send), f)}
            data = {'diarize': True if diarize else False}
            
            with requests.post(server_url, files=files, data=data, stream=True) as response:
                if response.status_code == 200:
                    for line in response.iter_lines():
                        if line:
                            decoded_line = line.decode('utf-8')
                            print(f"[{original_basename}] {decoded_line}")
                            transcript_text += decoded_line + "\n"
                    return {"filename": original_basename, "text": transcript_text}
                else:
                    return f"Error {response.status_code}: {response.text}"
            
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
    all_segments = []
    
    for res in results_list:
        if not res or not isinstance(res, dict):
            continue
            
        filename_no_ext = os.path.splitext(res['filename'])[0]
        lines = res['text'].strip().split('\n')
        
        for line in lines:
            m = re.match(r'^\[(\d+\.\d+)s -> (\d+\.\d+)s\](.*)', line)
            if m:
                start_val = float(m.group(1))
                end_val = float(m.group(2))
                text_content = m.group(3).strip()
                
                all_segments.append({
                    'start': start_val,
                    'end': end_val,
                    'filename': filename_no_ext,
                    'text': text_content
                })
    
    # Sort segments by start value ascending
    all_segments.sort(key=lambda x: (x['start'], x['filename']))
    
    formatted_lines = [
        f"[{s['start']:.2f}s -> {s['end']:.2f}s] {{{s['filename']}}} {s['text']}" 
        for s in all_segments
    ]
    
    return "\n".join(formatted_lines)

def main():
    parser = argparse.ArgumentParser(description="Whisper Parallel Batch Client")
    parser.add_argument("input", help="Path to a single file OR an entire directory")
    parser.add_argument("--server", default="http://172.20.0.6:8000/transcribe/", help="Server URL")
    parser.add_argument("--diarize", action="store_true", help="Enable diarization")
    args = parser.parse_args()

    input_path = os.path.abspath(args.input)
    if not os.path.exists(input_path):
        print(f"Error: '{input_path}' not found.")
        sys.exit(1)

    if os.path.isdir(input_path):
        print(f"Directory detected: '{input_path}'")
        
        all_files = [os.path.join(input_path, f) for f in os.listdir(input_path)]
        valid_files = [f for f in all_files if os.path.isfile(f)]
        valid_files.sort()
        
        extensions = {'.mp4', '.mkv', '.avi', '.mov', '.flv', '.wmv', '.webm', '.m4v', '.mp3', '.wav', '.flac', '.aac', '.ogg', '.m4a'}
        target_files = [f for f in valid_files if os.path.splitext(f)[1].lower() in extensions]
        
        if not target_files:
            print("No valid media files found in directory.")
            return
            
        results = [None] * len(target_files)
        max_workers = 1 
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {
                executor.submit(process_file, target_files[i], args.server, False): i 
                for i in range(len(target_files))
            }
            
            for future in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[future]
                file_path = target_files[idx]
                try:
                    res = future.result()
                    if isinstance(res, dict):
                        results[idx] = res
                        print(f"[*] Finished streaming '{os.path.basename(file_path)}'")
                    else:
                        print(f"[!] Failed '{os.path.basename(file_path)}': {res}")
                except Exception as e:
                    print(f"[!] Server exception for '{os.path.basename(file_path)}': {e}")
                    
        print("\nCombining and sorting results...")
        final_transcript = combine_transcripts(results)
        
        # Save to the input directory
        combined_output_file = os.path.join(input_path, "combined_transcript.txt")
        with open(combined_output_file, "w", encoding="utf-8") as f:
            f.write(final_transcript)
        print(f"Done! Combined transcript saved to: {combined_output_file}")
        
    else:
        # Handle single file processing
        res = process_file(input_path, args.server, args.diarize)
        if isinstance(res, dict):
            # Save to the folder containing the input file
            output_dir = os.path.dirname(input_path)
            output_filename = os.path.join(output_dir, f"transcript_{os.path.basename(input_path)}.txt")
            
            with open(output_filename, "w", encoding="utf-8") as f:
                f.write(res['text'])
            print(f"\nSuccess! Transcript saved to: {output_filename}")
        else:
            print(res)

if __name__ == "__main__":
    main()