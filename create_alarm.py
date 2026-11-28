import wave
import math
import struct

sample_rate = 44100
duration = 2
frequency = 1000

with wave.open("alarm.wav", "w") as sound:
    sound.setnchannels(1)
    sound.setsampwidth(2)
    sound.setframerate(sample_rate)

    for i in range(sample_rate * duration):
        value = int(
            16000 * math.sin(
                2 * math.pi * frequency * i / sample_rate
            )
        )
        sound.writeframesraw(struct.pack("<h", value))

print("Alarm sound created successfully!")