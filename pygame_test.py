
import pygame
import time

pygame.mixer.init()

print("Playing alarm sound...")

pygame.mixer.music.load("alarm.wav")
pygame.mixer.music.play()

while pygame.mixer.music.get_busy():
    time.sleep(0.1)

pygame.mixer.quit()

print("Alarm test completed!")
