"""Real pretrained inference check using a fixed face crop from a local video."""
import argparse
import json
from pathlib import Path
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

from heartbeat.model import ensure_model
from heartbeat.neural import crop_face, NeuralRunner
from heartbeat.roi import bbox


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('video')
    parser.add_argument('--model', default='TSCAN.pure')
    args = parser.parse_args()
    path = Path('artifacts/neural-fixture.npz')
    if not path.exists():
        cap = cv2.VideoCapture(args.video)
        fps = cap.get(cv2.CAP_PROP_FPS)
        options = vision.FaceLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=str(ensure_model())))
        with vision.FaceLandmarker.create_from_options(options) as detector:
            ok, frame = cap.read()
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            face = detector.detect(image).face_landmarks[0]
            box = bbox(np.array([(p.x, p.y) for p in face]))
        crops = [crop_face(frame, box)]
        for _ in range(round(15 * fps)):
            ok, frame = cap.read()
            if not ok:
                break
            crops.append(crop_face(frame, box))
        cap.release()
        np.savez(path, faces=np.stack(crops), timestamps=np.arange(len(crops)) / fps)
    runner = NeuralRunner(args.model, source={'fixture': str(path)})
    runner.start()
    try:
        deadline = time.monotonic() + 180
        while not runner.ready.wait(0.1):
            if not runner.is_alive() or time.monotonic() > deadline:
                raise RuntimeError('Model failed to load')
        with np.load(path) as data:
            ts, faces = data['timestamps'], data['faces']
        from heartbeat.signal import Estimate
        runner.submit(ts, faces, np.zeros((len(ts), 4)), np.zeros((len(ts), 6)),
                      {'CHROM': Estimate(), 'POS': Estimate()}, 0, None)
        while time.monotonic() < deadline:
            event = runner.events.get() if not runner.events.empty() else None
            if event and 'error' in event:
                raise RuntimeError(event['error'])
            if event and 'results' in event:
                result = event['results']['NN']
                print(json.dumps({'model': args.model, 'bpm': result.bpm, 'native_bpm': result.native_bpm,
                                  'samples': len(result.wave), 'inference_ms': result.inference_ms,
                                  'metadata': runner.metadata}, ensure_ascii=True))
                assert len(result.wave) >= 400
                return
            time.sleep(0.1)
        raise TimeoutError('Inference timed out')
    finally:
        runner.stop()
        runner.join(10)


if __name__ == '__main__':
    main()
