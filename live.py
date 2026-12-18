"""Collect paired glove frames or recognize gestures using a local ANN."""

import argparse
import asyncio
import csv
import json
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from pathlib import Path
from uuid import uuid4

import numpy as np

from gestures import HEADER, OUTPUT, features

UUID = "f290f8c2-06e7-41de-bb1c-29289b0bd016"
PHRASES = {"open_hand": "Hi", "point": "You", "namaste": "Thank you",
           "what is the time": "What is the time?"}


class Pairer:
    def __init__(self):
        self.latest = {}

    def accept(self, side, packet, now):
        if len(packet) != 17 or packet[:1] != side.encode():
            return
        values = list(struct.unpack_from("<8h", packet, 1))
        self.latest[side] = (now, values)
        if len(self.latest) < 2:
            return
        right, left = self.latest["R"], self.latest["L"]
        if abs(right[0] - left[0]) > 0.08:
            del self.latest["R" if right[0] < left[0] else "L"]
            return
        self.latest.clear()
        return right[1] + left[1]


class Recognizer:
    def __init__(self, speech):
        import tensorflow as tf

        self.model = tf.keras.models.load_model(OUTPUT / "ann.keras", compile=False)
        meta = json.loads((OUTPUT / "features.json").read_text())
        self.labels = meta["labels"]
        self.mean = np.array(meta["mean"], dtype=np.float32)
        self.scale = np.array(meta["scale"], dtype=np.float32)
        self.last = None
        self.streak = 0
        self.voice = None
        if speech:
            import pyttsx3
            self.voice = pyttsx3.init()

    def predict(self, pair):
        x = (features(pair) - self.mean) / self.scale
        probs = self.model(x, training=False).numpy()[0]
        label = self.labels[probs.argmax()] if probs.max() >= 0.8 else None
        self.streak = self.streak + 1 if label == self.last else 1
        self.last = label
        if label and self.streak == 10:
            phrase = PHRASES.get(label, label.replace("_", " "))
            print(f"{label} ({probs.max():.1%}) → {phrase}")
            if self.voice and label != "rest":
                self.voice.say(phrase)
                self.voice.runAndWait()


async def run(args):
    from bleak import BleakClient, BleakScanner

    pairer = Pairer()
    queue = asyncio.Queue(maxsize=1)

    def receive(side, packet):
        pair = pairer.accept(side, packet, time.monotonic())
        if pair is not None:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(pair)

    async with AsyncExitStack() as stack:
        recognizer = None
        if not args.record:
            # Keep initialization and speech on the same thread for native voices.
            worker = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            loop = asyncio.get_running_loop()
            recognizer = await loop.run_in_executor(worker, Recognizer, args.speak)
        for side, name in (("R", "RIGHT_HAND"), ("L", "LEFT_HAND")):
            device = await BleakScanner.find_device_by_name(name, timeout=15)
            if device is None:
                raise SystemExit(f"Cannot find {name}. Check power and advertising.")
            client = await stack.enter_async_context(BleakClient(device))
            await client.start_notify(UUID, lambda _, data, hand=side: receive(hand, data))
        print("Connected. Waiting for paired frames.")
        if args.record:
            new = not args.output.exists() or args.output.stat().st_size == 0
            if not new:
                with args.output.open(newline="") as stream:
                    if next(csv.reader(stream)) != HEADER:
                        raise SystemExit("Output has an incompatible header.")
            writer = csv.writer(stack.enter_context(args.output.open("a", newline="")))
            if new:
                writer.writerow(HEADER)
            recording = uuid4().hex
        count = 0
        while True:
            try:
                pair = await asyncio.wait_for(queue.get(), timeout=10)
            except asyncio.TimeoutError:
                raise SystemExit("No synchronized pair for 10 s. Check BLE links and MTU.")
            if recognizer:
                await loop.run_in_executor(worker, recognizer.predict, pair)
            else:
                writer.writerow([recording, *pair, args.record])
                count += 1
                if count == args.samples:
                    print(f"Saved {count} frames to {args.output}")
                    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--speak", action="store_true")
    modes.add_argument("--record", metavar="LABEL")
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--output", type=Path, default=Path("local.csv"))
    options = parser.parse_args()
    if options.samples < 1 or (options.record is not None and
                              (not options.record or not options.record[0].isalpha())):
        parser.error("Use a positive sample count and a label beginning with a letter")
    try:
        asyncio.run(run(options))
    except KeyboardInterrupt:
        pass
