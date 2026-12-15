import io
import shutil
import tempfile
import unittest
import wave
from pathlib import Path

from cscience.features.benchmark.samples import decode, media_command, positions, source_samples


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required")
class MediaTest(unittest.TestCase):
    def test_sample_during_the_last_frame_of_a_short_video(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "short.mp4"
            media_command(
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=96x64:r=30000/1001",
                "-frames:v",
                "4",
                "-c:v",
                "mpeg4",
                "-threads",
                "1",
                str(source),
            )
            rows = list(source_samples(root, [source], "video", 6, 10))
            # The fifth midpoint is the last frame's start. The sixth is still within it.
            self.assertEqual([r["time_s"] for r in rows[-2:]], [0.1001, 0.122345])
            last = decode(root, rows[-2])
            self.assertNotEqual(last, decode(root, dict(rows[0], time_s=0)))
            self.assertEqual(decode(root, rows[-1]), last)
            self.assertEqual((rows[-1]["id"], rows[-1]["time_s"]), ("short.mp4#0006", 0.122345))
            with self.assertRaisesRegex(ValueError, "short.mp4#0006 at 1.0s"):
                decode(root, dict(rows[-1], time_s=1.0))

    def test_video_and_audio_intervals(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "synthetic.mkv"
            media_command(
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=red:s=64x48:r=10:d=2",
                "-f",
                "lavfi",
                "-i",
                "sine=duration=2",
                "-c:v",
                "ffv1",
                "-threads",
                "1",
                "-c:a",
                "pcm_s16le",
                str(source),
            )
            frames = list(positions(source, "video", 2, 10))
            self.assertEqual([f["time_s"] for f in frames], [0.5, 1.5])
            image = decode(root, dict(kind="video", path=source.name, **frames[0]))
            self.assertEqual((image.mode, image.size), ("RGB", (64, 48)))
            windows = list(positions(source, "audio", 2, 0.5))
            self.assertEqual(windows[1], {"time_s": 1.25, "duration_s": 0.5})
            audio = decode(root, dict(kind="audio", path=source.name, **windows[1]))
            with wave.open(io.BytesIO(audio)) as signal:
                self.assertEqual((signal.getnchannels(), signal.getframerate()), (1, 16000))
                self.assertAlmostEqual(len(signal.readframes(10000)) / 32000, 0.5, places=2)
