import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt


#load model
# model = load_model("models/final_mobilenetv2.keras")
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

model = load_model(
    "models/humanface_mobilenetv2.keras",
    custom_objects={"preprocess_input": preprocess_input}
)

#image path
img_path = "uploads/my_photo.jpg"

#load image
img = image.load_img(img_path, target_size=(96,96))
img_array = image.img_to_array(img)

print("Image Path:", img_path)
print("Image Shape:", img_array.shape)
print("Min Pixel:", img_array.min())
print("Max Pixel:", img_array.max())

#normalize
#img_array = img_array/255.0

#add batchdimension
img_array = np.expand_dims(img_array, axis = 0)

#prediction
prediction = model.predict(img_array)[0][0]
print("Raw Prediction:", prediction)

if prediction > 0.5:
    print(f"Prediction : REAL")
    print(f"Confidence : {prediction*100:.2f}%")

else:
    print(f"Prediction : FAKE")
    print(f"Confidence : {(1-prediction)*100:.2f}%")

plt.imshow(img)
plt.title(img_path)
plt.show()