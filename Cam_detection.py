from time import sleep
from pymba import Vimba
from typing import Optional
import cv2
import os
from pymba import Frame

# Folder for saving images
SAVE_DIR = "./Images/Test/rondel"
os.makedirs(SAVE_DIR, exist_ok=True)

# Image counter
img_counter = 0
running = True

PIXEL_FORMATS_CONVERSIONS = {
    'BayerRG8': cv2.COLOR_BAYER_RG2RGB,
}

def display_frame(frame: Frame, delay: Optional[int] = 1) -> None:
    global img_counter, running

    image = frame.buffer_data_numpy()

    # Convert color
    try:
        image = cv2.cvtColor(image, PIXEL_FORMATS_CONVERSIONS[frame.pixel_format])
    except KeyError:
        pass

    image = cv2.resize(image, (640, 480))

    cv2.imshow('Image', image)

    key = cv2.waitKey(delay) & 0xFF

    # Exit with "q"
    if key == ord("q"):
        running = False

    # Save image with "c"
    if key == ord("c"):
        filename = os.path.join(SAVE_DIR, f"img_{img_counter:04d}.jpg")
        cv2.imwrite(filename, image)
        print(f"Saved {filename}")
        img_counter += 1


if __name__ == '__main__':

    with Vimba() as vimba:
        camera = vimba.camera(0)
        camera.open()

        camera.arm('Continuous', display_frame)
        camera.start_frame_acquisition()

        # Keep streaming until "q" is pressed
        while running:
            sleep(0.1)

        camera.stop_frame_acquisition()
        camera.disarm()
        camera.close()

    cv2.destroyAllWindows()
