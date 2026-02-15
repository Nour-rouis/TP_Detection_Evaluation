# data transformation and augmentation functions
import cv2 
import os

data_path = "./Images/ecrou"

def augment_image(image):
    # rotate, brighteness and noise
    augmented_images = []
    
    # Rotate 
    (h, w) = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 13, 1)
    augmented_images.append(cv2.warpAffine(image, M, (w, h)))
    
    # Brightness
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v = cv2.add(v, 50)
    v = cv2.min(v, 255)
    final_hsv = cv2.merge((h, s, v))
    augmented_images.append(cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR))

    # Add Gaussian noise
    noise = cv2.randn(image.copy(), (0), (25))
    augmented_images.append(cv2.add(image, noise))
    
    return augmented_images


# path save 
data_save_path = "./Images/augmented_ecrou"
os.makedirs(data_save_path, exist_ok=True)

for filename in os.listdir(data_path):
    if filename.endswith(".jpg") : 
        img_path = os.path.join(data_path, filename)
        image = cv2.imread(img_path)
        augmented_images = augment_image(image)
        
        for i, aug_img in enumerate(augmented_images):
            save_path = os.path.join(data_save_path, f"{os.path.splitext(filename)[0]}_aug_{i}.jpg")
            cv2.imwrite(save_path, aug_img)
        print(f"Augmented and saved images for {filename}")