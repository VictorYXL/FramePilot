"""Export an F8/F12 --save-frames session to a silent H.264 MP4."""
import argparse
import json
from pathlib import Path
import subprocess


def export(log):
    log = log.resolve()
    frames = []
    with log.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["type"] == "frame":
                path = (log.parent / row["path"]).resolve()
                if not path.is_relative_to(log.parent) or not path.is_file():
                    raise ValueError(f"Invalid frame path: {path}")
                stamp = row["frame_qpc_ns"]
                if frames and stamp <= frames[-1][0]:
                    raise ValueError("Frame times must be strictly increasing")
                frames.append((stamp, path))
    if not frames:
        raise ValueError("No saved frames; run with --save-frames")
    playlist = ["ffconcat version 1.0"]
    for i, (stamp, path) in enumerate(frames):
        name = "file:" + str(path).replace("'", "'\\''")
        playlist.append(f"file '{name}'")
        if i + 1 < len(frames):
            playlist.append(f"duration {(frames[i+1][0]-stamp)/1e9:.9f}")
    output = log.with_suffix(".mp4")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-protocol_whitelist",
                    "file,pipe,fd", "-f", "concat", "-safe", "0", "-i", "pipe:0",
                    "-vf", "fps=12:round=near:eof_action=pass", "-an", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart", str(output)],
                   input=("\n".join(playlist)+"\n").encode("utf-8"), check=True)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    export(parser.parse_args().log)
